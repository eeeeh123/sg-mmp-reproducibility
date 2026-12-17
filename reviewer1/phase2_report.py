"""Offline tables only. Requires complete evidence for the requested stage."""
import argparse
import csv
from pathlib import Path
import shutil

import numpy as np

import phase2 as ph
import report
from checks import p, read
from deploy import export
from evidence import require


def paired(key, reference, candidate, meta, reference_name, candidate_name):
    details = []
    require(len(reference) == len(candidate) and len(candidate) > 0, "Unequal inputs")
    for i, (a, b) in enumerate(zip(reference, candidate)):
        require(a["doc_id"] == b["doc_id"] == i and a["gold_label"] == b["gold_label"], "Unpaired items")
        slot = ph.LABELS.index(a["gold_label"])
        require(a["choices"][slot] == b["choices"][slot], "Gold changed")
        if candidate_name == "content":
            old, new = [set(map(ph.number, r["choices"])) for r in (a, b)]
            require(len(new) == 4 and old & new == {ph.number(a["choices"][slot])}, "Bad distractors")
        else:
            require(a["choices"] == b["choices"], "Changed options")
        details.append(dict(model=key, **meta, reference=reference_name, candidate=candidate_name,
                            doc_id=i, gold=a["gold_label"], before=a["prediction_label"], after=b["prediction_label"],
                            correct_before=a["correct"], correct_after=b["correct"],
                            label_switch=int(a["prediction_label"] != b["prediction_label"])))
    return details


def transitions(rows):
    a = np.array([r["correct_before"] for r in rows])
    b = np.array([r["correct_after"] for r in rows])
    meta = {k: rows[0][k] for k in ("model", "variant", "seed", "reference", "candidate")}
    out = []
    for condition, mask in (("all", a>=0), ("correct", a==1), ("wrong", a==0)):
        if not mask.any():
            continue
        counts = {str(i)+str(j): int(((a==i) & (b==j) & mask).sum()) for i in (1,0) for j in (1,0)}
        out.append(dict(**meta, condition=condition, n=int(mask.sum()), **counts,
                        accuracy_before=100*a[mask].mean(), accuracy_after=100*b[mask].mean(),
                        label_switch_pct=100*np.array([x["label_switch"] for x in rows])[mask].mean(),
                        **report.estimate((b-a)[mask]*100)))
    return out


def summarize(stage, out):
    lock = report.lock = read(p.OUT/"protocol_lock.json")
    original = read(p.RESULTS_DIR/"format_control/gsm8k_mcq_manifest.json")
    report.reference = sorted(report.records(p.RESULTS_DIR/"samples/qwen05__fp16__gsm8k1319.jsonl"),
                              key=lambda x: x["doc_id"])
    kind = "full" if stage == "quant" else stage
    spec = read(ph.ROOT/(kind+".json"))
    require(spec["stage"] == kind and spec["protocol"] == ph.protocol(lock, original), "Protocol changed")
    if kind == "full":
        dev = read(ph.ROOT/"dev.json")
        require(dev["protocol"] == spec["protocol"] and ph.gate(dev)["passed"], "Dev gate did not pass")
        require(spec["items"] == original["items"], "Changed full-test items")
    if kind == "content":
        require(len(spec["items"]) == len(original["items"]) and
                all(x["question"] == y["question"] and x["original_choices"] == y["choices"]
                    for x,y in zip(spec["items"], original["items"])), "Content pairing changed")
    records, stats, comparisons, effects = [], [], [], []
    for key in p.MODEL_SPECS:
        def load(mode, method="fp16"):
            rows = ph.job(key, spec, mode, method)
            summary = dict(mean_legal_mass=None, top_unmasked=None, timing_scope="end to end")
            summary.update(ph.metrics(rows))
            stats.append(dict(model=key, method=method, mode="content" if kind=="content" else mode,
                              **summary))
            return rows

        def add(before, after, ref, name, variant="fp16", seed=""):
            data = paired(key, before, after, dict(variant=variant,seed=seed), ref, name)
            records.extend(data)
            comparisons.extend(transitions(data))

        if kind == "dev":
            choice = load("choice")
            for m in ("label", "text"):
                add(load(m), choice, m, "choice")
        elif kind == "content":
            add(report.load(key,"fp16","label"), load("label"), "label", "content")
        else:
            fp = load("choice")
            for mode in ("label","text"):
                add(report.load(key,"fp16",mode), fp, mode, "choice")
            if stage != "quant":
                continue
            free_fp = report.acc(report.load(key,"fp16"))
            deltas = {}
            for variant in ("gptq_w4","sg_mmp"):
                q, free = [], []
                for s in p.CALIB_SEEDS:
                    method = p.method_id(variant, s)
                    rows = load("choice", method)
                    add(fp, rows, "fp16", variant, variant, s)
                    q.append(report.acc(rows)-report.acc(fp))
                    free.append(report.acc(report.load(key,method))-free_fp)
                deltas[variant] = np.array(q)
                effects.append(dict(model=key, effect=variant+"_minus_fp16", **report.estimate(q)))
                effects.append(dict(model=key, effect=variant+"_free_drop_minus_choice_drop",
                                    **report.estimate(np.array(q)-np.array(free))))
            effects.append(dict(model=key, effect="sg_minus_w4", **report.estimate(
                deltas["sg_mmp"]-deltas["gptq_w4"])))
    for name, rows in (("items",records),("transitions",comparisons),("conditions",stats),("effects",effects)):
        if rows:
            export(out, name, rows)


def paper(base, out):
    def table(name):
        with (base/name).open(encoding="utf-8-sig",newline="") as stream:
            return list(csv.DictReader(stream))

    alloc = table("allocation/allocations.csv")
    observed = table("allocation/observed_seeds.csv")
    costs = table("allocation/screen_cost.csv")
    strategies, budget = [], []
    require(len(alloc)==96 and len(observed)==64 and len(costs)==8, "Incomplete allocation tables")
    for key in p.MODEL_SPECS:
        def row(variant, comparison):
            result, = [x for x in observed if x["model"] == key and x["variant"] == variant
                       and x["comparison"] == comparison]
            return result
        for v in ("sg_mmp","fixed","uniform","alternate","qkv_priority_matched","hessian_diag_matched"):
            rows = [x for x in alloc if x["model"]==key and x["method"].split("__")[0]==v]
            require(sorted(x["method"] for x in rows)==sorted(p.method_id(v,s) for s in p.CALIB_SEEDS),
                    "Missing or duplicate seed")
            avg = lambda col: float(np.mean([float(x[col]) for x in rows]))
            diff = row(v,"sg_minus_method")
            gain = avg("accuracy")-avg("w4")
            require(abs(gain-float(row(v,"minus_w4")["pp"]))<1e-8, "Inconsistent recovery")
            strategies.append(dict(model=key, variant=v, bits=avg("bits"), w4=avg("w4"),
                                   accuracy=avg("accuracy"), gain=gain, sg_minus_variant=diff["pp"],
                                   item95=diff["item95"], crossed95=diff["crossed95"]))
        sg = float(row("sg_mmp","minus_w4")["pp"])
        fixed = float(row("fixed","minus_w4")["pp"])
        original, = [x for x in costs if x["model"]==key and x["source"]=="original"]
        require(original["complete"]=="True" and original["actual"]==original["expected"], "Missing probes")
        budget.append(dict(model=key, evaluations=original["actual"], probe_hours=original["one_gpu_eval_hours"],
                           fixed_gain=fixed, sg_gain=sg, fixed_over_sg_pct=100*fixed/sg if sg else None,
                           sg_minus_fixed=sg-fixed, crossed95=row("fixed","sg_minus_method")["crossed95"]))
    export(out,"matched",strategies)
    export(out,"cost_gain",budget)
    for name in ("mcq/items","mcq/transitions","mcq/interaction","mcq/positions","mcq/joint_fp",
                 "gguf/pareto","gguf/sg_comparison","archive/config","archive/random","archive/tacq",
                 "allocation/screen_cost","audit/parser_effects"):
        shutil.copyfile(base/(name+".csv"), out/(name.replace("/","_")+".csv"))
    shutil.copyfile(Path(__file__).with_name("PHASE2.md"), out/"evidence.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["paper","dev","content","full","quant"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    if args.stage == "paper":
        paper(args.base,args.out)
    else:
        summarize(args.stage,args.out)
    (args.out/"COMPLETE").touch()
