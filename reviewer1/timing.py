"""Measure GGUF load API and HF conversion separately. Never launches a server or evaluates samples."""
import argparse
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import tempfile
import time

from checks import p, read
from deploy import export, sha
from evidence import require
from phase2 import pin
from preflight import verify_file


def capture(*cmd):
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()


def build_probe(repo, output):
    libs = repo/"build/bin"
    src = Path(__file__).with_name("load_probe.cpp").resolve()
    exe = output/"load_probe"
    cmd = ["g++", "-O2", "-std=c++17", str(src), "-I"+str(repo/"include"),
           "-I"+str(repo/"ggml/include"), "-L"+str(libs), "-Wl,-rpath,"+str(libs),
           "-lllama", "-lggml", "-lggml-base", "-o", str(exe)]
    subprocess.run(cmd, check=True)
    deps = capture("ldd", str(exe))
    require("not found" not in deps and str(libs/"libllama") in deps, "Wrong shared library")
    libraries = {x.name: sha(x) for x in sorted(libs.glob("lib*.so")) if x.name.startswith(("libllama", "libggml"))}
    return exe, dict(build=cmd, compiler=capture("g++", "--version"), source=sha(src),
                     libraries=libraries, binary=sha(exe))


def load_measure(cmd, log):
    with log.open("x") as stream:
        subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    values = re.findall(r"^MODEL_LOAD_SECONDS=([\d.]+)$", text, re.M)
    offload = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", text)
    require(len(values) == 1 and offload and all(a == b and int(a) > 0 for a,b in offload),
            f"Could not verify timer and GPU layer placement, inspect {log}")
    return float(values[0])


def conversion(cmd, target, log, expected):
    require(not target.exists(), "Refusing to overwrite a GGUF")
    with log.open("x") as stream:
        start = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT)
        seconds = time.perf_counter()-start
    require(sha(target) == expected, "Conversion SHA256 differs. Timing rejected.")
    return seconds


def summarize(rows):
    times = [x["seconds"] for x in rows]
    require(len(times) >= 2 and all(math.isfinite(x) and x > 0 for x in times), "Invalid times")
    return dict(n=len(times), median_s=statistics.median(times), mean_s=statistics.mean(times),
                sd_s=statistics.stdev(times), min_s=min(times), max_s=max(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Deployment archive with manifests")
    parser.add_argument("out", type=Path, help="New measurement directory")
    parser.add_argument("--models", nargs="+", choices=list(p.MODEL_SPECS), default=list(p.MODEL_SPECS))
    parser.add_argument("--stage", choices=["convert","load","both"], default="both")
    parser.add_argument("--repo", type=Path, help="Registered llama.cpp checkout")
    parser.add_argument("--python", type=Path, help="Conversion venv interpreter")
    parser.add_argument("--artifacts", type=Path, help="Optional replacement for original GGUF root")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--execute", action="store_true")
    a = parser.parse_args()
    require(a.repeats >= 2 and len(set(a.models)) == len(a.models), "Use distinct models and at least two repeats")
    if not a.execute:
        print("Preview only", a)
        return
    a.out.mkdir(parents=True, exist_ok=False)
    env = dict(platform=platform.platform(), cpu=capture("lscpu"), gpu=capture("nvidia-smi",
        "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv"),
        device=os.getenv("CUDA_VISIBLE_DEVICES"), repeats=a.repeats,
        cache="warm-intended after file hash reads plus one excluded warmup; OS cache not flushed or guaranteed",
        filesystem=capture("df","-T",str(a.out)))
    pin(a.out/"environment.json", env)
    summaries = []
    for key in a.models:
        manifests = a.archive/"manifests"
        reg = read(manifests/f"build_commands/{key}/fp16.json")
        require(reg["model_key"] == key and reg["method"] == "fp16", "Wrong conversion registration")
        repo = (a.repo or Path(reg["command"][1]).parent).resolve()
        commit = capture("git", "-C", str(repo), "rev-parse", "HEAD")
        require(commit == reg["llama_cpp_commit"], "Unexpected llama.cpp revision")
        folder = a.out/key
        folder.mkdir()
        tasks = []
        if a.stage != "load":
            python = a.python or Path(reg["command"][0])
            script = repo/"convert_hf_to_gguf.py"
            require(sha(script) == reg["converter_sha256"], "Wrong converter")
            source = p.MODEL_SPECS[key]["path"]
            for row in reg["source_model"]["weight_file_records"]:
                verify_file(source/row["name"], row)
            pin(folder/"converter.json", dict(commit=commit, converter=sha(script),
                python=capture(str(python),"--version"), packages=capture(str(python),"-m","pip","list","--format=freeze")))
            tasks.append(("convert", [str(python),str(script),str(source)], reg["artifact_sha256"]))
        if a.stage != "convert":
            exe, info = build_probe(repo, folder)
            pin(folder/"probe.json", dict(info, commit=commit, load_mode="none", lazy_mode="off", gpu_layers="all"))
            for method in ("fp16","q4","q5","sg"):
                art = read(manifests/f"artifacts/{key}/{method}.json")
                path = Path(art["artifact"])
                if a.artifacts:
                    path = a.artifacts/key/path.name
                require(art["model_key"] == key and art["method"] == method and sha(path) == art["artifact_sha256"],
                        f"Wrong artifact: {path}")
                tasks.append((method, [str(exe),str(path)], art["artifact_sha256"]))
        for name, command, expected in tasks:
            rows = []
            for i in range(a.repeats+1):
                log = folder/f"{name}_{i}.log"
                cmd = command.copy()
                if name == "convert":
                    with tempfile.TemporaryDirectory(dir=folder) as tmp:
                        target = Path(tmp)/f"{key}__fp16.gguf"
                        cmd += ["--outfile", str(target), "--outtype", "f16"]
                        seconds = conversion(cmd, target, log, expected)
                else:
                    seconds = load_measure(cmd, log)
                record = dict(model=key, operation=name, repeat=i, warmup=i==0,
                              seconds=seconds, command=cmd, artifact_sha256=expected, log_sha256=sha(log))
                pin(folder/f"{name}_{i}.json", record)
                if i:
                    rows.append(record)
                print(key, name, i, seconds, flush=True)
            summary = summarize(rows)
            summaries.append(dict(model=key, stage="conversion" if name=="convert" else "load",
                                  method="fp16" if name=="convert" else name, **summary))
            if name == "convert":
                pin(folder/"conversion.json", dict(model=key, sha256=expected, matches=True, wall_s=summary["median_s"]))
    export(a.out, "timing", summaries)


if __name__ == "__main__":
    main()
