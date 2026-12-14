"""Run one explicitly requested supplement from the v4 repository root."""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
from checks import BASE, OUT, STRUCT, NEW, allocation, matches, prefix, p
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
    old = p.state_path(model, seed, variant)
    meta = p.state_metadata_path(model, seed, variant)
    if variant not in NEW and old.exists() and meta.exists():
        return old, meta
    folder = OUT / "states" / model / str(seed)
    return folder / (variant + ".pt"), folder / (variant + ".json")


def screen(model, lock, selection):
    train, _ = r.get_dataset()
    excluded = set(p.FEWSHOT_TRAIN_INDICES)
    for split in lock["screen_splits"]:
        excluded.update(split["indices"])
    pool = sorted(set(range(len(train))) - excluded)
    splits = []
    for i, original in enumerate(lock["screen_splits"]):
        seed = 20261214 + i
        ids = sorted(random.Random(seed).sample(pool, p.SCREEN_N))
        pool = sorted(set(pool) - set(ids))
        splits.append(dict(original, seed=seed, indices=ids, indices_sha256=p.json_sha256(ids)))
    folder = OUT / "screens" / model
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"policy.json").exists():
        allocation(model,"alternate",selection)
        print("Screen already complete")
        return
    previous = folder/"splits.json"
    if previous.exists() and r.read_json(previous)!=splits:
        raise ValueError("Cannot resume with different screening examples")
    resumed = any(folder.glob("split_*.jsonl"))
    r.write_json(folder / "splits.json", splits)
    layers = sorted({row["layer"] for row in selection["module_rows"]})
    all_drops, ranks = [], []
    started = time.perf_counter()
    calls = 0
    for i, split in enumerate(splits):
        r.build_screen_bank(model, i, split["calibration_seed"], False)
        with patch.object(r, "require_protocol", return_value=dict(lock, screen_splits=splits)):
            r.screen_model(model, i, p.DEFAULT_EVAL_BATCH_SIZE, p.MAX_NEW_TOKENS, False)
        rows = r.read_jsonl(r.screen_file(model, i))
        drops = {x["layer"]: x["drop_vs_fp16"] for x in rows if x["type"] == "layer"}
        if sorted(drops) != layers or len(rows) != len(layers)+1 or rows[0]["type"] != "baseline":
            raise ValueError("Incomplete screen")
        calls += len(rows)
        all_drops.append(drops)
        order = sorted(layers, key=lambda k: (-drops[k], k))
        ranks.append({k: j+1 for j, k in enumerate(order)})
    ranking = [dict(layer=k, mean_rank=statistics.mean(x[k] for x in ranks),
                    mean_drop=statistics.mean(x[k] for x in all_drops)) for k in layers]
    ranking.sort(key=lambda x: (x["mean_rank"], -x["mean_drop"], x["layer"]))
    result = p.select_layers_under_budget(ranking, selection["module_rows"])
    elapsed = None if resumed else time.perf_counter() - started
    r.write_json(folder / "policy.json", dict(result, ranking=ranking, calls=calls,
                 expected=3*(len(layers)+1), wall_s=elapsed, resumed=resumed, single_gpu_reserved_hours=None if resumed else elapsed/3600,
                 original_selection_sha256=p.json_sha256(selection), splits=splits))


def prepare(model, seed, variant, selection):
    if variant == "fp16":
        return
    target = r.state_path(model, seed, variant)
    if not target.exists():
        bank_path = r.build_bank(model, seed, False, require_output=True)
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
            dataset_snapshot=r.dataset_provenance(), bytes=target.stat().st_size,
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
                choices = list(x["choices"])
                gold = choices[x["correct_index"]]
                if mode == "rotate":
                    choices = choices[1:]+choices[:1]
                if mode == "distractors":
                    wrong = list(reversed([v for v in choices if v != gold]))
                    wrong.insert(x["correct_index"], gold)
                    choices = wrong
                item = dict(x, choices=choices, correct_index=choices.index(gold),
                            correct_label=f.CHOICE_LABELS[choices.index(gold)])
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


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["screen", "generate", "mcq"])
    cli.add_argument("model", choices=p.MODEL_SPECS)
    cli.add_argument("--seed", type=int, choices=p.CALIB_SEEDS)
    cli.add_argument("--variant")
    cli.add_argument("--mode", choices=["label", "rotate", "distractors", "text"])
    a = cli.parse_args()
    key, seed, variant = a.model, a.seed, a.variant
    lock, selection = verify_protocol(key)
    r.status = lambda stage, **kw: print(stage, kw, flush=True)
    r.state_path = lambda m, s, v: state_files(m, s, v)[0]
    r.state_metadata_path = lambda m, s, v: state_files(m, s, v)[1]
    r.SCREEN_DIR = OUT / "screens"
    r.RESULTS_DIR = OUT / "results"
    if a.stage == "screen":
        return screen(key, lock, selection)
    if (variant == "fp16") != (seed is None):
        cli.error("only fp16 omits --seed")
    if not variant:
        cli.error("--variant required")
    method = p.method_id(variant, seed)
    if a.stage == "generate":
        if variant not in NEW + STRUCT:
            cli.error("generate requires a new allocation or structured control")
        file = Path("samples") / f"{key}__{method}__gsm8k1319.jsonl"
    else:
        if variant not in ("fp16", "gptq_w4", "sg_mmp") or not a.mode:
            cli.error("mcq requires fp16, gptq_w4 or sg_mmp and --mode")
        file = Path("format_control") / f"{key}__{method}__gsm8k_mcq1319.jsonl"
        if a.mode != "label":
            file = Path(a.mode) / file
    if (BASE/file).exists():
        raise FileExistsError(f"Existing evidence, verify before reuse: {file}")
    if a.stage=="generate":
        source = matches(key,variant,seed,selection)
        if source:
            print("Same v4 policy, using archived",source)
            return
        identity = dict(protocol_version=p.PROTOCOL_VERSION,method=method,mode='free',
                        model_revision=selection["model_snapshot"]["resolved_revision"],
                        dataset_manifest_sha256=selection["dataset_snapshot"]["manifest_sha256"],
                        eval_batch_size_per_gpu=4,max_new_tokens=256,
                        reviewer_policy_sha256=p.json_sha256(sorted(allocation(key,variant,selection))
                            if variant in NEW else [variant,seed,selection["actual_avg_bits"]]))
        if prefix(r.RESULTS_DIR/file,identity,4)==1319:
            return
    prepare(key, seed, variant, selection)
    if a.stage == "generate":
        direct, method = r.configure_direct_eval(key, variant, seed)
        direct.ROW_METADATA.update(identity)
        direct.evaluate(key, method, 1319, p.DEFAULT_EVAL_BATCH_SIZE, 256)
    else:
        mcq(key, variant, seed, a.mode, r.RESULTS_DIR/file)


if __name__ == "__main__":
    main()
