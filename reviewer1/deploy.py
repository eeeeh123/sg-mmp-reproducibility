"""GGUF offline reporting and optional isolated HF-to-F16 conversion timing."""
import argparse
import csv
import hashlib
import json
import re
import random
import subprocess
import time
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8*1024**2), b""):
            digest.update(block)
        return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def convert(args):
    key = args.model
    reg = read(args.archive/f"manifests/build_commands/{key}/fp16.json")
    if sha(args.converter) != reg["converter_sha256"]:
        raise ValueError("Use the registered llama.cpp converter")
    output = args.out/f"{key}__fp16.gguf"
    cmd = [str(args.python), str(args.converter), str(args.source), "--outfile", str(output), "--outtype", "f16"]
    with (args.out/"conversion.log").open("x") as log:
        start = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter()-start
    digest = sha(output)
    result = dict(model=key, command=cmd, wall_s=elapsed, sha256=digest, matches=digest==reg["artifact_sha256"])
    (args.out/"conversion.json").write_text(json.dumps(result,indent=2))
    if not result["matches"]:
        raise ValueError("Rebuilt GGUF differs from registered artifact. Do not pool timing.")


def export(folder,name,rows):
    with (folder/(name+".csv")).open("x",newline="",encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(args):
    root = args.archive
    raw, points, comparisons = [], [], []
    draws = np.random.default_rng(2026090807).integers(10,size=(10000,10))
    sampler = random.Random(2026090807+sum(range(10)))
    paired = np.array([[sampler.choice(range(10)) for _ in range(10)] for _ in range(10000)])
    costs, effects = {}, {}
    if args.logical:
        for file, table in (("screen_cost",costs),("observed_seeds",effects)):
            with (args.logical/(file+".csv")).open(encoding="utf-8-sig") as stream:
                for x in csv.DictReader(stream):
                    if x.get("source")=="original" or (x.get("variant")=="sg_mmp" and x["comparison"]=="minus_w4"):
                        table[x["model"]] = x
    for key in ("qwen05","qwen15","smollm","gemma2"):
        phase = "formal" if key in ("qwen05","gemma2") else "value"
        model, speeds = {}, {}
        timing = args.timing/key/"conversion.json" if args.timing else None
        converted = read(timing) if timing and timing.exists() else {}
        for method in ("fp16","q4","q5","sg"):
            artifact = read(root/f"manifests/artifacts/{key}/{method}.json")
            quality = read(root/f"quality/summaries/{key}__{method}.json")
            if quality["n"]!=1319 or quality["artifact_sha256"]!=artifact["artifact_sha256"]:
                raise ValueError("Quality mismatch")
            if method=="fp16" and converted and converted["sha256"]!=artifact["artifact_sha256"]:
                raise ValueError("Conversion mismatch")
            log = (root/f"manifests/build_logs/{key}__{method}.log").read_text(errors="replace")
            times = re.findall(r"llama_quantize:\s+total time\s*=\s*([\d.]+) ms",log)
            rows = []
            for i in range(10):
                b = read(root/f"benchmarks/blocks/service/{phase}/{key}/{method}/block_{i:03}.json")
                if not b["complete"] or b["process_block"]!=i or b["artifact_sha256"]!=artifact["artifact_sha256"]:
                    raise ValueError("Block mismatch")
                res = b["resources"]
                rates = [g["aggregate_tokens_per_second"] for g in b["groups"] if g["concurrency"]==4]
                if len(rates)!=5:
                    raise ValueError("Incomplete repetitions")
                row = {k:res[k] for k in ("startup_seconds","loaded_gpu_memory_mib","loaded_model_gpu_delta_mib",
                                         "peak_gpu_memory_mib","peak_gpu_delta_mib")}
                row["c4_tps"] = np.median(rates)
                rows.append(row)
                raw.append(dict(model=key,method=method,block=i,within_block_tps=rates,**row))
            speeds[method] = v = np.array([x["c4_tps"] for x in rows])
            model[method] = dict(model=key,method=method,accuracy=quality["flexible_accuracy"],
                GiB=artifact["artifact_bytes"]/2**30,shared_fp16_conversion_s=converted.get("wall_s"),
                quantize_log_s=float(times[0])/1000 if len(times)==1 else None,
                quantize_log_records=len(times),blocks=10,expanded_after_inspection=phase=="value",
                **{k:np.median([x[k] for x in rows]) for k in rows[0]},
                c4_sd=v.std(ddof=1),c4_median95=np.percentile(np.median(v[draws],axis=1),[2.5,97.5]).tolist())
        def metrics(x):
            return np.array([x["accuracy"],-x["GiB"],-x["peak_gpu_memory_mib"],x["c4_tps"]])
        for method,x in model.items():
            x["dominated_by"] = [m for m,y in model.items() if np.all(metrics(y)>=metrics(x))
                                 and np.any(metrics(y)>metrics(x))]
            points.append(x)
            if method!="sg":
                ratios = np.log(speeds["sg"]/speeds[method])
                comparisons.append(dict(model=key,reference=method,sg_accuracy_pp=model["sg"]["accuracy"]-x["accuracy"],
                    logical_sg_w4_pp=effects.get(key,{}).get("pp"),
                    original_probe_wall_s=costs.get(key,{}).get("eval_wall_seconds"),
                    saved_GiB=x["GiB"]-model["sg"]["GiB"],
                    saved_peak_MiB=x["peak_gpu_memory_mib"]-model["sg"]["peak_gpu_memory_mib"],
                    c4_gain_percent=100*np.expm1(ratios.mean()),
                    paired95=np.percentile(100*np.expm1(ratios[paired].mean(axis=1)),[2.5,97.5]).tolist()))
    export(args.out,"blocks",raw)
    export(args.out,"pareto",points)
    export(args.out,"sg_comparison",comparisons)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["report","convert"])
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",choices=["qwen05","qwen15","smollm","gemma2"])
    for name in ("source","python","converter","timing","logical"):
        parser.add_argument("--"+name,type=Path)
    args = parser.parse_args()
    if args.stage=="convert" and not all([args.model,args.source,args.python,args.converter]):
        parser.error("convert requires --model --source --python --converter")
    args.out.mkdir(parents=True,exist_ok=False)
    (convert if args.stage=="convert" else report)(args)
