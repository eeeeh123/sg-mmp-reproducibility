"""Opt-in Reviewer 1 follow-ups. No phase-one scheduling or cleanup."""
import argparse
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import math
from pathlib import Path
import random
import time
from unittest.mock import patch

from checks import LABELS, p, read
from evidence import alternate_splits, require
from state_cleanup import _write_atomic, model_lock

ROOT = p.ROOT / "reviewer1_phase2"
DEV_N = 128
DEV_SEED = 2026121701
CONTENT_SEED = 2026121702
BATCH = 2
LIMIT = 256
MODES = ("label", "text", "choice")
GATE = dict(macro_gain_pp=3, improved_models=3, max_extra_position_gap_pp=0)
INSTRUCTION = ("Solve the problem step by step. After working it out, "
               "choose exactly one of A, B, C, D.")
FINAL = "\nFinal choice: "
STOP = ("Final choice:", "Question:", "####", "<end_of_turn>", "<|im_end|>")


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def protocol(lock, manifest):
    files = [Path(__file__).resolve().with_name(n) for n in ("phase2.py", "server.py", "checks.py", "evidence.py")]
    files += [p.ROOT / "experiments" / rel for rel in (
        "revision_full/format_control.py", "revision_full/run.py",
        "revision_full/protocol.py", "fix_gsm8k_500/direct_eval.py")]
    return dict(version=1, code={f.name: digest(f) for f in files},
                lock=p.json_sha256(lock), original_mcq=p.json_sha256(manifest),
                dev_n=DEV_N, dev_seed=DEV_SEED, content_seed=CONTENT_SEED,
                batch=BATCH, max_work_tokens=LIMIT, instruction=INSTRUCTION,
                final=FINAL, stop=list(STOP), decoding="greedy, then mask to single A/B/C/D tokens",
                content="three unseen numeric train answers at near ranks 1,5,10 after exclusion; seeded shuffle",
                gate=GATE)


def dev_ids(lock, train=None, test=()):
    used = set(p.FEWSHOT_TRAIN_INDICES)
    for split in lock["screen_splits"] + alternate_splits(lock):
        used.update(split["indices"])
    eligible = sorted(set(range(lock["train_size"])) - used)
    if train is not None:
        require(len(train) == lock["train_size"], "Wrong GSM8K train length")
        normalize = lambda s: " ".join(s.split()).casefold()
        banned = {normalize(train[i]["question"]) for i in used}
        banned.update(normalize(x["question"]) for x in test)
        unique = {}
        for i in eligible:
            q = normalize(train[i]["question"])
            if q not in banned:
                unique.setdefault(q, i)
        eligible = list(unique.values())
    return random.Random(DEV_SEED).sample(eligible, DEV_N)


def number(s):
    v = Decimal(s.replace(",", ""))
    require(v.is_finite(), "Non-finite candidate")
    return v


def replace_wrong(item, pool):
    """Same target and correct slot. Exclude *all* original values, including numeric aliases."""
    pos = item["correct_index"]
    gold = number(item["choices"][pos])
    old = set(map(number, item["choices"]))
    candidates = sorted(set(pool) - old, key=lambda n: (abs(n - gold), n))
    require(len(candidates) >= 10, "Insufficient distinct alternatives")
    wrong = [pool[candidates[i]] for i in (0, 4, 9)]
    random.Random(CONTENT_SEED + item["doc_id"]).shuffle(wrong)
    wrong.insert(pos, item["choices"][pos])
    require(len(set(map(number, wrong))) == 4 and set(map(number, wrong)) & old == {gold},
            "Non-distinct replacement")
    return dict(item, choices=wrong, original_choices=item["choices"])


def design(stage, lock, manifest, train, f):
    require(len(train) == lock["train_size"], "Changed train split")
    demos = manifest["demos"]
    for i, demo in enumerate(demos):
        require(demo["question"] == train[i]["question"] and
                demo["choices"][demo["correct_index"]] == f.normalize_answer(train[i]["answer"]),
                "Changed demonstration")
    if stage == "dev":
        ids = dev_ids(lock, train, manifest.get("items", ()))
        held_out = {" ".join(train[i]["question"].split()).casefold() for i in ids}
        pool = {}
        for x in train[5:]:
            if " ".join(x["question"].split()).casefold() not in held_out:
                answer = f.normalize_answer(x["answer"])
                pool.setdefault(number(answer), answer)
        slots = list(range(4)) * (DEV_N // 4)
        random.Random(DEV_SEED + 1).shuffle(slots)
        items = []
        for i, (idx, slot) in enumerate(zip(ids, slots)):
            x = train[idx]
            gold = number(f.normalize_answer(x["answer"]))
            item = f.make_item(x["question"], x["answer"], [v for n,v in pool.items() if n != gold],
                               DEV_SEED + 10000 + idx)
            choices = item["choices"]
            choices.insert(slot, choices.pop(item["correct_index"]))
            require(len(set(map(number, choices))) == 4, "Duplicate dev values")
            items.append(dict(item, doc_id=i, train_index=idx, correct_index=slot, correct_label=LABELS[slot]))
    elif stage == "content":
        pool = {}
        for row in train[5:]:
            answer = f.normalize_answer(row["answer"])
            pool.setdefault(number(answer), answer)
        items = [replace_wrong(x, pool) for x in manifest["items"]]
    else:
        items = manifest["items"]
    require(len(items) == (DEV_N if stage=="dev" else p.GSM8K_TEST_SIZE), "Wrong item count")
    return dict(stage=stage, protocol=protocol(lock, manifest), items=items, demos=demos,
                demo_work=[x["answer"].split("####")[0].strip() for x in train[:5]])


def prompts(f, tok, key, spec, batch, mode):
    demos = spec["demos"]
    if mode == "text":
        demos = [dict(d, correct_label=d["choices"][d["correct_index"]]) for d in demos]
    if mode == "choice":
        def ask(x):
            return dict(x, question=x["question"] + "\n" + INSTRUCTION)
        demos = [dict(ask(d), correct_label=work + FINAL + d["correct_label"])
                 for d, work in zip(demos, spec["demo_work"])]
        batch = [ask(x) for x in batch]
    if p.MODEL_SPECS[key]["prompt_style"] == "chat":
        return [f.chat_prompt(tok, demos, x) for x in batch]
    return [f.raw_prompt(demos, x) for x in batch]


def constrained(model, tok, inputs):
    """Generate work freely, then greedily decode one legal token under a hard mask."""
    import torch
    ids = [tok.encode(s, add_special_tokens=False) for s in LABELS]
    require(all(len(v) == 1 and tok.decode(v).strip() == s for v, s in zip(ids, LABELS))
            and len(set(v[0] for v in ids)) == 4, "Tokenizer cannot express the four legal tokens")
    legal = [v[0] for v in ids]
    with torch.inference_mode():
        enc = tok(inputs, return_tensors="pt", padding=True, truncation=False).to(model.device)
        output = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=LIMIT,
                                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        generated = output[:, enc["input_ids"].shape[1]:]
        work = tok.batch_decode(generated, skip_special_tokens=True)
        final = []
        for prompt, raw in zip(inputs, work):
            prefix = raw
            for stop in STOP:
                prefix = prefix.split(stop, 1)[0]
            final.append(prompt + prefix.rstrip() + FINAL)
        enc = tok(final, return_tensors="pt", padding=True, truncation=False).to(model.device)
        logits = model(**enc, use_cache=False).logits[:, -1, :].float()
        scores = logits[:, legal].tolist()
        return [dict(scores=s, work=w, final_prompt=q, legal_ids=legal,
                     unconstrained_token=t, unconstrained_outside_mask=t not in legal)
                for w, q, s, t in zip(work, final, scores, logits.argmax(-1).tolist())]


def infer(model, tok, f, key, spec, batch, mode):
    import torch
    from server import text_scores
    torch.cuda.synchronize()
    start = time.perf_counter()
    inputs = prompts(f, tok, key, spec, batch, mode)
    if mode == "choice":
        outputs = constrained(model, tok, inputs)
    elif mode == "text":
        outputs = [dict(scores=text_scores(model, tok, q, x["choices"])) for q, x in zip(inputs, batch)]
    else:
        outputs = [dict(scores=s) for s in f.score_choice_batch(model, tok, inputs)]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    rows = []
    for x, q, out in zip(batch, inputs, outputs):
        pred = max(range(4), key=out["scores"].__getitem__)
        rows.append(dict(out, prompt=q, doc_id=x["doc_id"], choices=x["choices"],
                         gold_label=x["correct_label"], prediction_label=LABELS[pred],
                         correct=int(pred == x["correct_index"]), seconds=elapsed / len(batch)))
    return rows


def validate(rows, items, mode):
    require(len(rows) == len(items), "Partial batch")
    for row, x in zip(rows, items):
        s = row["scores"]
        require(len(s) == 4 and all(math.isfinite(v) for v in s), "Invalid scores")
        pred = max(range(4), key=s.__getitem__)
        require(row["doc_id"] == x["doc_id"] and row["choices"] == x["choices"]
                and row["gold_label"] == x["correct_label"] == LABELS[x["correct_index"]]
                and row["prediction_label"] == LABELS[pred] and row["correct"] == int(pred == x["correct_index"])
                and row["prompt"] and math.isfinite(row["seconds"]) and row["seconds"] >= 0, "Stale predictions")
        if mode == "choice":
            require(len(set(row["legal_ids"])) == 4 and row["final_prompt"].endswith(FINAL)
                    and row["final_prompt"].startswith(row["prompt"]) and isinstance(row["work"], str)
                    and row["unconstrained_outside_mask"] == (row["unconstrained_token"] not in row["legal_ids"]),
                    "Incomplete generation evidence")


def job(key, spec, mode, method, worker=None, partial=False):
    """One atomic file per batch. Resume skips already checked chunks, including after a gap."""
    folder = ROOT / spec["stage"] / key / method / mode
    identity = dict(model=key, method=method, mode=mode, design=p.json_sha256(spec))
    result = []
    for i in range(0, len(spec["items"]), BATCH):
        path = folder / f"{i:04d}.json"
        batch = spec["items"][i:i+BATCH]
        if not path.exists():
            if worker is None:
                if partial:
                    return None
                raise FileNotFoundError(path)
            rows = worker(batch, mode)
            validate(rows, batch, mode)
            _write_atomic(path, dict(identity=identity, rows=rows, sha256=p.json_sha256(rows)))
            if i % 32 == 0 or i + BATCH >= len(spec["items"]):
                print(key, method, mode, i + len(batch), "/", len(spec["items"]), flush=True)
        data = read(path)
        require(data["identity"] == identity and data["sha256"] == p.json_sha256(data["rows"]),
                f"Corrupt or stale batch {path}")
        validate(data["rows"], batch, mode)
        result.extend(data["rows"])
    return result


def metrics(rows):
    def accuracy(group):
        return 100 * sum(x["correct"] for x in group) / len(group)
    pos = [accuracy([x for x in rows if x["gold_label"] == s]) for s in LABELS]
    return dict(accuracy=accuracy(rows), positions=pos, gap=max(pos)-min(pos),
                predictions=dict(Counter(x["prediction_label"] for x in rows)),
                invalid_rate=sum(x["prediction_label"] not in tuple(LABELS) for x in rows)/len(rows),
                outside_mask_rate=(sum(x["unconstrained_outside_mask"] for x in rows)/len(rows)
                                   if "unconstrained_outside_mask" in rows[0] else None),
                seconds=sum(x["seconds"] for x in rows))


def decision(stats):
    def avg(values):
        return sum(values)/len(values)
    gains = [d["choice"]["accuracy"] - max(d[m]["accuracy"] for m in ("text", "label"))
             for d in stats.values()]
    gap_change = avg([d["choice"]["gap"] - d["label"]["gap"] for d in stats.values()])
    passed = (avg(gains) >= GATE["macro_gain_pp"] and sum(x > 0 for x in gains) >= GATE["improved_models"]
              and gap_change <= GATE["max_extra_position_gap_pp"]
              and not any(d["choice"]["invalid_rate"] for d in stats.values()))
    return dict(passed=passed, mean_gain=avg(gains), gap_change=gap_change, stats=stats)


def pin(path, data):
    if path.exists():
        require(read(path) == data, f"Changed frozen file: {path}")
    else:
        _write_atomic(path, data)


def gate(spec, freeze=False):
    stats, evidence = {}, {}
    for key in p.MODEL_SPECS:
        stats[key], evidence[key] = {}, {}
        for mode in MODES:
            rows = job(key, spec, mode, "fp16")
            stats[key][mode] = metrics(rows)
            evidence[key][mode] = p.json_sha256(rows)
    result = dict(decision(stats), dev_sha=p.json_sha256(spec), evidence=evidence)
    path = ROOT / "decision.json"
    if freeze:
        pin(path, result)
    require(path.exists() and read(path) == result, "Run freeze on complete FP16 development data first")
    return result


@contextmanager
def isolated_states(r, key, seed):
    """Keep scratch inputs across interrupts. No phase-one state or receipt is written."""
    tmp = ROOT / "scratch" / key / str(seed)
    require(tmp.resolve() == tmp and not tmp.is_relative_to(p.STATE_DIR), "Unsafe scratch path")

    def paths(m, s, variant):
        require((m, s) == (key, seed) and variant in ("precision_bank", "sg_mmp", "gptq_w4"),
                "Unexpected state")
        local = tmp / (variant + ".pt")
        meta = tmp / (variant + ".json")
        require(not local.is_symlink() and not meta.is_symlink(), "Linked state")
        old = p.state_path(m, s, variant)
        if old.exists() and not local.exists():
            return old, p.state_metadata_path(m, s, variant)
        return local, meta

    with patch.object(r, "state_path", lambda *a: paths(*a)[0]), \
            patch.object(r, "state_metadata_path", lambda *a: paths(*a)[1]):
        yield


def run_model(key, spec, quant):
    import preflight
    from server import r, f, verify_protocol
    from experiments.revision_full.lifecycle import sha256
    stage = spec["stage"]
    modes = MODES if stage == "dev" else ("choice",) if stage == "full" else ("label",)
    lock, selection = verify_protocol(key)
    preflight.inputs(key, lock)
    r.status = lambda event, **data: print(event, data, flush=True)
    r.RESULTS_DIR = ROOT / "runtime"

    @r.release_after_stage
    def run_one(variant, seed):
        method = p.method_id(variant, seed)
        todo = [m for m in modes if job(key, spec, m, method, partial=True) is None]
        if not todo:
            print("Verified, skipping", key, stage, method)
            return
        if seed is not None:
            require(r.MIN_AVAILABLE_RAM_GIB >= 24 and r.MAX_CONCURRENT_RAM_BUILDERS == 1,
                    "Keep the serialized 24 GiB v4 RAM gate")
            target = r.state_path(key, seed, variant)
            old = target.exists()
            if not old:
                r.build_bank(key, seed, False, require_output=True)
                r.materialize(key, seed, variant, False, require_output=True)
            meta = r.require_current_state_metadata(r.state_metadata_path(key, seed, variant),
                                                    target, key, seed, variant)
            bits = 4 if variant == "gptq_w4" else selection["actual_avg_bits"]
            require(abs(meta["parameter_weighted_average_bits"] - bits) < 1e-6 and
                    sorted(meta["selected_layers"]) == sorted(selection["selected_layers"]), "Wrong v4 policy")
            record = dict(source="borrowed" if old else "rebuilt", metadata=meta, sha256=sha256(target))
            evidence = ROOT / stage / key / method / "state.json"
            if evidence.exists():
                prior = read(evidence)
                require(prior["metadata"] == meta and prior["sha256"] == record["sha256"],
                        "State digest changed during resume")
            else:
                pin(evidence, record)
        r.configure_determinism(seed or DEV_SEED)
        direct, name = r.configure_direct_eval(key, variant, seed)
        model, tok = direct.load_model(key, name)
        require(tok.padding_side == "left", "Decoder inputs must be left padded")
        for mode in todo:
            job(key, spec, mode, method, lambda batch, m: infer(model, tok, f, key, spec, batch, m))

    require(quant is False or stage == "full", "Quantized runs are restricted to the full stage")
    with model_lock(key):
        run_one("fp16", None)
        if quant:
            for seed in p.CALIB_SEEDS:
                with isolated_states(r, key, seed):
                    if (ROOT/"scratch"/key/str(seed)/"verified.json").exists():
                        for variant in ("gptq_w4", "sg_mmp"):
                            job(key, spec, "choice", p.method_id(variant, seed))
                    for variant in ("gptq_w4", "sg_mmp"):
                        run_one(variant, seed)
                    # Both consumers must validate before reclaiming only our private tensors.
                    tmp = ROOT / "scratch" / key / str(seed)
                    files = {}
                    for variant in ("gptq_w4", "sg_mmp", "precision_bank"):
                        path = r.state_path(key, seed, variant)
                        if path.parent == tmp and path.exists():
                            r.require_current_state_metadata(r.state_metadata_path(key, seed, variant),
                                                             path, key, seed, variant)
                            files[variant] = sha256(path)
                    if files:
                        consumers = {}
                        for variant in ("gptq_w4", "sg_mmp"):
                            method = p.method_id(variant, seed)
                            prior = read(ROOT / stage / key / method / "state.json")
                            require(variant not in files or prior["sha256"] == files[variant], "State changed")
                            consumers[method] = p.json_sha256(job(key, spec, "choice", method))
                        receipt = tmp/"verified.json"
                        if receipt.exists():
                            saved = read(receipt)
                            require(saved["consumers"] == consumers and all(
                                saved["files"].get(k) == v for k, v in files.items()), "Changed scratch receipt")
                        else:
                            pin(receipt, dict(files=files, consumers=consumers))
                        for variant in files:
                            (tmp/(variant+".pt")).unlink()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["dev", "freeze", "content", "full"])
    cli.add_argument("--models", nargs="+", choices=list(p.MODEL_SPECS), default=list(p.MODEL_SPECS))
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--quant", action="store_true", help="full only, add all three W4 and SG seeds")
    args = cli.parse_args()
    if args.quant and args.stage != "full":
        cli.error("--quant only allowed on gated full runs")
    require(Path.cwd().resolve() == p.ROOT, "Run from the v4 repository root")
    if not args.execute:
        print("Preview only", vars(args), "gate", GATE)
        return
    from server import verify_protocol, r, f
    from preflight import verify_file
    lock, _ = verify_protocol(args.models[0])
    manifest = f.prepare_manifest()
    snapshot = read(p.OUT / "dataset_snapshot_manifest.json")
    for row in snapshot["core"]["openai/gsm8k/main/train"]["cache_files"]:
        verify_file(Path(row["path"]), row)
    train = r._train_rows()
    if args.stage in ("freeze", "full"):
        dev = design("dev", lock, manifest, train, f)
        require(read(ROOT/"dev.json") == dev, "Dev plan changed")
        result = gate(dev, freeze=args.stage == "freeze")
        print(result)
        if args.stage == "freeze":
            print("PASS: full experiment eligible" if result["passed"] else "STOP: no full experiment")
            return
        require(result["passed"], "Dev gate failed. Preserve negative findings and stop.")
    spec = design(args.stage, lock, manifest, train, f)
    pin(ROOT/(args.stage+".json"), spec)
    if args.quant:
        for key in p.MODEL_SPECS:
            job(key, spec, "choice", "fp16")
    for key in args.models:
        run_model(key, spec, args.quant)


if __name__ == "__main__":
    main()
