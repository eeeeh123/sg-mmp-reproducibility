"""Run one explicitly requested supplement from the v4 repository root."""
import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
from checks import BASE, OUT, STRUCT, NEW, MODES, QUANTIZED_MCQ, allocation, choices_for, prefix, p
from evidence import Evidence, require
from state_cleanup import (BANK, Cleanup, check_metadata, local_files, model_lock,
                           receipt_path, register_local_state)
from experiments.revision_full import run as r, format_control as f


_provenance = r.dataset_provenance


def portable_provenance():
    snapshot = _provenance()
    return dict(snapshot, manifest=Path(snapshot["manifest"]).as_posix())


def verify_protocol(key):
    r.dataset_provenance = f.dataset_provenance = portable_provenance
    lock = r.require_protocol()
    selection = r.selection_for(key)
    if lock["execution"]["eval_batch_size_per_gpu"]!=4 or lock["execution"]["format_batch_size_per_gpu"]!=2:
        raise ValueError("Expected v4 archive batch sizes 4 and 2")
    f.MANIFEST_PATH = BASE/"format_control/gsm8k_mcq_manifest.json"
    if not f.MANIFEST_PATH.is_file():
        raise FileNotFoundError(f.MANIFEST_PATH)
    manifest = f.prepare_manifest()
    if len(manifest["items"])!=1319 or len(manifest["demos"])!=5 or manifest["choice_seed"]!=f.CHOICE_SEED:
        raise ValueError("Unexpected MCQ manifest")
    return lock, selection


def state_files(model, seed, variant):
    local, metadata = local_files(model, seed, variant)
    if local.exists() or variant in NEW:
        return local, metadata
    old = p.state_path(model, seed, variant)
    meta = p.state_metadata_path(model, seed, variant)
    if old.exists() and meta.exists():
        return old, meta
    return local, metadata


def screen(ev, cleanup):
    folder = ev.screens
    folder.mkdir(parents=True, exist_ok=True)
    previous = folder / "splits.json"
    resumed = any(folder.glob("split_*.jsonl"))
    if previous.exists():
        require(r.read_json(previous) == ev.splits, "Cannot resume with different screening examples")
    else:
        require(not resumed, "Probe rows exist without their split manifest")
        r.write_json(previous, ev.splits)

    final = folder / "policy.json"
    if final.exists():
        ev.verify_policy()
        print("Screen already complete", flush=True)
    cleanup_time = 0.0
    started = time.perf_counter()
    for i, split in enumerate(ev.splits):
        seed = split["calibration_seed"]
        variant = r.screen_state_variant(i)
        if len(ev.split_rows(i)) != len(ev.layers) + 1:
            require(not receipt_path(ev.key, seed, variant).exists(),
                    "Screen evidence missing after cleanup. Restore the recorded split.")
            # Use the actual new split seed in both the state metadata and the probe rows.
            with patch.object(r, "require_protocol", return_value=dict(ev.lock, screen_splits=ev.splits)):
                r.build_screen_bank(ev.key, i, seed, False)
                before_checksum = time.perf_counter()
                register_local_state(ev.key, seed, variant)
                local, metadata = local_files(ev.key, seed, variant)
                if local.exists():
                    check_metadata(ev, seed, variant, r.read_json(metadata))
                cleanup_time += time.perf_counter() - before_checksum
                r.screen_model(ev.key, i, p.DEFAULT_EVAL_BATCH_SIZE, p.MAX_NEW_TOKENS, False)
        if cleanup:
            before_cleanup = time.perf_counter()
            require(cleanup.screen(i), f"Screen {i} did not produce all required probes")
            cleanup_time += time.perf_counter() - before_cleanup
    if not final.exists():
        result = ev.derive_policy()
        elapsed = None if resumed else time.perf_counter() - started - cleanup_time
        r.write_json(final, dict(result, wall_s=elapsed, resumed=resumed,
                                 single_gpu_reserved_hours=None if resumed else elapsed/3600))
        ev.verify_policy()


@r.release_after_stage
def prepare(model, seed, variant, selection):
    if variant == "fp16":
        return
    require(not receipt_path(model, seed, variant).exists(), "Missing results for a cleaned state. Restore evidence first.")
    target = r.state_path(model, seed, variant)
    if not target.exists():
        require(not receipt_path(model, seed, BANK).exists(), "Cannot rebuild a cleaned bank over existing evidence")
        bank_path = r.build_bank(model, seed, False, require_output=True)
        register_local_state(model, seed, BANK)
    if variant not in NEW:
        r.materialize(model, seed, variant, False, require_output=True)
        return
    import torch
    from ptq.quant.mixed_precision import compose_precision_state
    names = allocation(model, variant, selection)
    metadata = r.state_metadata_path(model, seed, variant)
    if not target.exists():
        bank = torch.load(bank_path, map_location="cpu", weights_only=False, mmap=True)
        state = compose_precision_state(bank, lambda i,name,short: "w8" if name in names else "w4")
        actual = {name for name,x in state.items() if x.get("method")=="w8_perchannel"}
        if actual != names or not all(x["name"] in state for x in selection["module_rows"]):
            raise ValueError("Bank differs from planned policy")
        r.save_torch_atomic(state, target)
        r.write_json(metadata, dict(model_key=model, calibration_seed=seed, variant=variant,
            protocol_version=p.PROTOCOL_VERSION, model_snapshot=r.model_provenance(model),
            dataset_snapshot=r.dataset_provenance(), bytes=target.stat().st_size, state_entries=len(state),
            selected_module_names=sorted(names), selection_sha256=p.json_sha256(selection),
            parameter_weighted_average_bits=p.average_bits(selection["module_rows"], actual)))
    meta = r.require_current_state_metadata(metadata, target, model, seed, variant)
    if set(meta["selected_module_names"])!=names or meta["selection_sha256"]!=p.json_sha256(selection):
        raise ValueError("Stale policy")


def text_scores(model, tokenizer, prompt, choices):
    import torch
    prefix = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(model.device)
    scores = []
    with torch.inference_mode():
        for choice in choices:
            target = tokenizer(" "+choice, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            ids = torch.cat([prefix, target], dim=1)
            logits = model(input_ids=ids, use_cache=False).logits[0, prefix.size(1)-1:-1].float()
            scores.append(-torch.nn.functional.cross_entropy(logits, target[0]).item())
    return scores


@r.release_after_stage
def mcq(key, variant, seed, mode, path):
    manifest = f.prepare_manifest()
    direct, method = r.configure_direct_eval(key, variant, seed)
    identity = dict(direct.ROW_METADATA, mode=mode, method=method,
                    choice_seed=f.CHOICE_SEED, format_batch_size_per_gpu=p.DEFAULT_FORMAT_BATCH_SIZE,
                    manifest_sha256=p.json_sha256(manifest))
    offset = prefix(path,identity,p.DEFAULT_FORMAT_BATCH_SIZE,p.GSM8K_TEST_SIZE)
    if offset==p.GSM8K_TEST_SIZE:
        return
    model, tokenizer = direct.load_model(key, method)
    prompt = f.chat_prompt if p.MODEL_SPECS[key]["prompt_style"] == "chat" else f.raw_prompt
    demos = manifest["demos"]
    if mode == "text":
        demos = [dict(x, correct_label=x["choices"][x["correct_index"]]) for x in demos]
    batch = p.DEFAULT_FORMAT_BATCH_SIZE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as stream:
        for start in range(offset, p.GSM8K_TEST_SIZE, batch):
            items, prompts = [], []
            for x in manifest["items"][start:start+batch]:
                item = choices_for(x, mode)
                items.append(item)
                prompts.append(prompt(tokenizer, demos, item) if prompt == f.chat_prompt else prompt(demos, item))
            scores = ([text_scores(model, tokenizer, q, x["choices"]) for q, x in zip(prompts, items)]
                      if mode == "text" else f.score_choice_batch(model, tokenizer, prompts))
            for x, values in zip(items, scores):
                pred = max(range(4), key=values.__getitem__)
                row = dict(identity, doc_id=x["doc_id"], choices=x["choices"],
                           gold_label=x["correct_label"], prediction_label=f.CHOICE_LABELS[pred],
                           correct=int(pred == x["correct_index"]), scores=values)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def evaluate(ev, variant, seed, mode, cleanup):
    path, frozen, count = ev.result(variant, seed, mode)
    if count == p.GSM8K_TEST_SIZE:
        print(f"[reuse] verified {path}", flush=True)
    else:
        prepare(ev.key, seed, variant, ev.selection)
        if seed is not None:
            register_local_state(ev.key, seed, variant)
            metadata = r.state_metadata_path(ev.key, seed, variant)
            check_metadata(ev, seed, variant, r.read_json(metadata))
        if mode == "free":
            direct, method = r.configure_direct_eval(ev.key, variant, seed)
            direct.ROW_METADATA.update(ev.identity(method, mode))
            direct.evaluate(ev.key, method, p.GSM8K_TEST_SIZE, p.DEFAULT_EVAL_BATCH_SIZE, p.MAX_NEW_TOKENS)
        else:
            mcq(ev.key, variant, seed, mode, path)
        # Re-open the on-disk file even if inference reported success.
        require(ev.count(path, p.method_id(variant, seed), mode) == p.GSM8K_TEST_SIZE,
                f"Incomplete result after evaluation: {path}")
    if cleanup and seed is not None:
        if not frozen:
            cleanup.variant(seed, variant)
        cleanup.bank(seed)


def run(args):
    key = args.model
    lock, selection = verify_protocol(key)
    ev = Evidence(key, lock, selection, f.prepare_manifest())
    cleanup = None if args.keep_states else Cleanup(ev, dry_run=args.dry_run)
    r.status = lambda stage, **kw: print(stage, {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}, flush=True)
    r.state_path = lambda m, s, v: state_files(m, s, v)[0]
    r.state_metadata_path = lambda m, s, v: state_files(m, s, v)[1]
    r.SCREEN_DIR = OUT / "screens"
    r.RESULTS_DIR = OUT / "results"
    if args.stage == "cleanup":
        if args.require_complete or (ev.screens / "policy.json").exists():
            ev.verify_policy()
        if args.require_complete and args.seed in (None, 41):
            for mode in MODES:
                require(ev.result("fp16", None, mode)[2] == p.GSM8K_TEST_SIZE, f"Missing FP16 {mode}")
        for seed in (args.seed,) if args.seed else p.CALIB_SEEDS:
            cleanup.sweep(seed, require_complete=args.require_complete)
        action = "eligible" if args.dry_run else "released"
        print(f"[cleanup] {key} {action}: {cleanup.reclaimed} bytes")
    elif args.stage == "screen":
        screen(ev, cleanup)
    else:
        evaluate(ev, args.variant, args.seed, args.mode or "free", cleanup)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["screen", "generate", "mcq", "cleanup"])
    cli.add_argument("model", choices=p.MODEL_SPECS)
    cli.add_argument("--seed", type=int, choices=p.CALIB_SEEDS)
    cli.add_argument("--variant")
    cli.add_argument("--mode", choices=MODES)
    cli.add_argument("--keep-states", action="store_true", help="Retain scratch tensors after evaluation")
    cli.add_argument("--dry-run", action="store_true", help="Cleanup only: verify without deleting")
    cli.add_argument("--require-complete", action="store_true", help="Cleanup only: fail if work remains")
    args = cli.parse_args()
    if args.stage != "cleanup" and (args.dry_run or args.require_complete):
        cli.error("--dry-run and --require-complete apply to cleanup only")
    if args.stage == "cleanup" and args.keep_states:
        cli.error("Use cleanup --dry-run to preview")
    if args.stage in ("cleanup", "screen"):
        if args.variant or args.mode or (args.stage == "screen" and args.seed):
            cli.error("Unexpected variant, scoring mode or screen seed")
    elif args.stage == "generate":
        if args.variant not in NEW + STRUCT or args.seed is None or args.mode:
            cli.error("generate requires --seed and a new or structured --variant, without --mode")
    elif (args.variant not in ("fp16",) + QUANTIZED_MCQ or not args.mode
          or (args.variant == "fp16") != (args.seed is None)):
        cli.error("mcq requires --mode and --variant. Only fp16 omits --seed.")
    with model_lock(args.model):
        run(args)


if __name__ == "__main__":
    main()
