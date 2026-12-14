"""Read-only checks for v4 evidence and local inputs. No model construction."""
import argparse
import hashlib
from pathlib import Path
from checks import allocation, matches, p, read
import report


def verify_file(path, record):
    if path.stat().st_size!=record["bytes"]:
        raise ValueError(f"Size mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024**2),b""):
            digest.update(block)
    if digest.hexdigest()!=record["sha256"]:
        raise ValueError(f"Digest mismatch: {path}")


def inputs(key, lock):
    spec = p.MODEL_SPECS[key]
    for row in lock["model_snapshots"][key]["weight_file_records"]:
        verify_file(spec["path"]/row["name"],row)
    for name in ("config.json","tokenizer_config.json"):
        read(spec["path"]/name)
    manifest = read(p.OUT/"dataset_snapshot_manifest.json")
    if manifest["snapshot_sha256"]!=lock["dataset_snapshot"]["manifest_sha256"]:
        raise ValueError("Snapshot mismatch")
    for source in manifest["core"].values():
        for row in source["cache_files"]:
            verify_file(Path(row["path"]),row)


def verify(local=False):
    lock = report.lock = read(p.OUT/"protocol_lock.json")
    report.reference = sorted(report.records(p.RESULTS_DIR/"samples/qwen05__fp16__gsm8k1319.jsonl"),
                              key=lambda x:x["doc_id"])
    manifest = read(p.RESULTS_DIR/"format_control/gsm8k_mcq_manifest.json")
    if (manifest["dataset_snapshot"]!=lock["dataset_snapshot"] or len(manifest["items"])!=1319
            or len(manifest["demos"])!=5 or manifest["choice_seed"]!=20260831):
        raise ValueError("Unexpected MCQ manifest")
    summary = read(p.OUT/"analysis_full.json")
    for key in p.MODEL_SPECS:
        sel = read(p.OUT/"selections"/(key+".json"))
        if (sel["model_snapshot"]!=lock["model_snapshots"][key] or sel["dataset_snapshot"]!=lock["dataset_snapshot"]
                or sel["test_data_used"] is not False or sel["model_key"]!=key):
            raise ValueError(f"Selection mismatch: {key}")
        if local:
            inputs(key,lock)
        for split in lock["screen_splits"]:
            i = split["split_id"]
            rows = report.records(p.SCREEN_DIR/key/f"split_{i}.jsonl")
            if len(rows)!=len(sel["ranking"])+1 or p.json_sha256(rows)!=sel["screen_file_sha256"][str(i)]:
                raise ValueError(f"Screen mismatch: {key}/{i}")
        methods = ["fp16"]
        for seed in p.CALIB_SEEDS:
            for variant in ("sg_mmp","gptq_w4","gptq_w5","gptq_w6"):
                methods.append(p.method_id(variant,seed))
            if key in ("qwen05","qwen15"):
                methods.extend(p.method_id(v,seed) for v in ("external_tacq","external_sg_contemporary"))
        for v in ("qkv_priority_matched","hessian_diag_matched"):
            methods.append(p.method_id(v,41))
            meta = read(p.state_metadata_path(key,41,v))
            if abs(p.average_bits(sel["module_rows"],set(meta["selected_module_names"]))-sel["actual_avg_bits"])>.01:
                raise ValueError(f"Budget mismatch: {key}/{v}")
        counts = p.validate_random_allocation_manifest(sel["random_allocation_manifest"])
        for family in summary["random_same_budget_controls"]:
            if family["model_key"]==key:
                kind = family["allocation_kind"]
                name = "random" if kind=="layer" else "random_modules"
                methods.extend(p.method_id(f"{name}_{i}",41) for i in range(counts[kind]))
        for method in methods:
            report.load(key,method)
        for method in ("fp16","gptq_w4__c41","sg_mmp__c41"):
            for row,item in zip(report.load(key,method,"label"),manifest["items"]):
                if row["doc_id"]!=item["doc_id"] or row["choices"]!=item["choices"] or item["question"]!=report.reference[row["doc_id"]]["question"]:
                    raise ValueError(f"Choice mismatch: {key}/{method}")
        print(key,len(methods),"generation files, 3 MCQ files verified",flush=True)
        for v in ("fixed","uniform"):
            allocation(key,v,sel)
            print(v,"seed 41 reuse:",matches(key,v,41,sel) or "none")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--local-inputs",action="store_true",help="also verify server weights and Arrow SHA256")
    verify(cli.parse_args().local_inputs)
