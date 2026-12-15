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


def check_resume(ev):
    """Read-only check of durable probes, result prefixes, local states and receipts."""
    from checks import MODES, NEW, QUANTIZED_MCQ, STRUCT, result_file
    from evidence import require
    from state_cleanup import (BANK, SCREEN, Cleanup, check_metadata, local_files,
                               receipt_path)

    audit = Cleanup(ev, dry_run=True)
    manifest = ev.screens / "splits.json"
    if manifest.exists():
        require(read(manifest) == ev.splits, f"Screen split manifest changed: {manifest}")
    policy = ev.screens / "policy.json"
    if policy.exists():
        ev.verify_policy()
    counts = [len(ev.split_rows(i)) for i in range(len(ev.splits))]
    expected = len(ev.layers) + 1
    print(f"[resume] {ev.key} screen probes {counts}, {expected} per split", flush=True)
    total = dict(complete=0, partial=0, pending=0, deferred=0, reused=0, states=0, receipts=0)
    for i, seed in enumerate(p.CALIB_SEEDS):
        for name in NEW + STRUCT + QUANTIZED_MCQ + (("fp16",) if i == 0 else ()):
            calib = None if name == "fp16" else seed
            if name == "alternate" and not policy.exists():
                result = result_file(ev.key, p.method_id(name, seed), "free")
                require(not (ev.root / "results" / result).exists(), f"Missing policy for {result}")
                total["deferred"] += 1
                continue
            for mode in MODES if name in QUANTIZED_MCQ + ("fp16",) else ("free",):
                path, frozen, n = ev.result(name, calib, mode)
                if frozen:
                    total["reused"] += 1
                elif n == p.GSM8K_TEST_SIZE:
                    total["complete"] += 1
                elif n:
                    total["partial"] += 1
                    print(f"[resume] {path} validated through {n}/{p.GSM8K_TEST_SIZE}", flush=True)
                else:
                    total["pending"] += 1

        variants = (SCREEN + str(i), BANK) + NEW + QUANTIZED_MCQ + (STRUCT if i else ())
        for name in variants:
            state, metadata = local_files(ev.key, seed, name)
            receipt = receipt_path(ev.key, seed, name)
            if receipt.exists():
                if name.startswith(SCREEN):
                    valid = audit.screen(i)
                elif name == BANK:
                    valid = audit.bank(seed, require_complete=True)
                else:
                    valid = audit.variant(seed, name)
                require(valid, f"Missing evidence for receipt: {receipt}")
                total["receipts"] += 1
            elif state.exists():
                meta = read(metadata)
                check_metadata(ev, seed, name, meta)
                require(meta["bytes"] == state.stat().st_size, f"State size mismatch: {state}")
                if "reviewer1_sha256" in meta:
                    verify_file(state, {"bytes": meta["bytes"], "sha256": meta["reviewer1_sha256"]})
                else:
                    raise ValueError(f"Unverified state (missing build digest), preserved: {state}")
            else:
                require(not metadata.exists(), f"Missing state and receipt: {metadata}")
            total["states"] += int(state.exists())
    print(f"[resume] {ev.key} {total}", flush=True)
    return counts, total


def check_all_resumes():
    from server import Evidence, f, verify_protocol
    for key in p.MODEL_SPECS:
        lock, selection = verify_protocol(key)
        check_resume(Evidence(key, lock, selection, f.prepare_manifest()))
    print("[resume] All available checkpoints verified. No inference or cleanup performed.", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--local-inputs",action="store_true",help="also verify server weights and Arrow SHA256")
    cli.add_argument("--check-resume", action="store_true",
                     help="Verify existing Reviewer 1 outputs and show progress without modifying them")
    args = cli.parse_args()
    verify(args.local_inputs)
    if args.check_resume:
        check_all_resumes()
