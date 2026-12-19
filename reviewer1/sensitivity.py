"""Paired FP16 candidate-content sensitivity. Read frozen v2, write a separate stage."""
import argparse
from collections import Counter
from decimal import Decimal
import random
from pathlib import Path

import numpy as np
import phase2 as ph
import report
from checks import p, read, LABELS
from evidence import require
from phase2_report import paired, transitions
import csv

STAGE = "grid_v1"
SEED = 2026121901
OUT = ph.ROOT / STAGE


def grid(items, seed):
    """Balance sorted gold ranks, assigning constrained small answers first."""
    rng = random.Random(seed)
    pending = []
    for i, x in enumerate(items):
        j = x["correct_index"]
        require(x["doc_id"] == i and x["correct_label"] == LABELS[j], "Bad reference")
        old = set(map(ph.number, x["choices"]))
        gold = ph.number(x["choices"][j])
        require(len(old) == 4, "Duplicate reference")
        unit = Decimal(1).scaleb(min(0, gold.as_tuple().exponent))
        # Draw among nearby steps at the precision of the original answer.
        options = {}
        for rank in range(4):
            for k in range(1, 13):
                values = [gold + (t-rank)*unit*k for t in range(4) if t != rank]
                if (min(values) >= 0 if gold >= 0 else max(values) <= 0) and old.isdisjoint(values):
                    options.setdefault(rank, []).append(values)
        require(options, f"No replacement at {i}")
        pending.append((len(options), rng.random(), i, options))
    result = [None]*len(items)
    counts = Counter()
    for _, _, i, opts in sorted(pending):
        x = items[i]
        rank = min(opts, key=lambda r: (counts[r], rng.random()))
        counts[rank] += 1
        wrong = [format(n, "f") for n in rng.choice(opts[rank][:3])]
        rng.shuffle(wrong)
        j = x["correct_index"]
        wrong.insert(j, x["choices"][j])
        result[i] = dict(x, choices=wrong)
    return result


def diagnostics(items):
    ranks = Counter()
    credit = 0
    for x in items:
        a = list(map(ph.number, x["choices"]))
        j = x["correct_index"]
        ranks[sorted(a).index(a[j])] += 1
        d = [abs(4*t-sum(a)) for t in a]
        credit += (d[j] == min(d))/d.count(min(d))
    return dict(ranks=[ranks[i] for i in range(4)], mean_rule_pct=100*credit/len(items))


def design(dev, full):
    checks = {}
    for name, source, seed in (("dev",dev,SEED), ("full",full,SEED+1)):
        items = grid(source["items"], seed)
        diag = diagnostics(items)
        require(max(diag["ranks"])-min(diag["ranks"]) <= 1, "Unbalanced numeric ranks")
        checks[name] = dict(original=diagnostics(source["items"]), replacement=diag,
                            sha256=p.json_sha256(items), seed=seed)
    require(len(items)==1319 and len(dev["items"])==128, "Unexpected sample count")
    return dict(full, stage=STAGE, items=items, checks=checks, source=p.json_sha256(full),
                script=ph.digest(Path(__file__)), dev=p.json_sha256(dev))


def reference():
    dev, full = [read(ph.ROOT/(n+".json")) for n in ("dev","full")]
    manifest = read(p.RESULTS_DIR/"format_control/gsm8k_mcq_manifest.json")
    lock = read(p.OUT/"protocol_lock.json")
    require(full["protocol"] == dev["protocol"] == ph.protocol(lock,manifest)
            and full["stage"] == "full" and full["items"] == manifest["items"]
            and len(full["items"]) == 1319 and len(dev["items"]) == 128
            and ph.gate(dev)["passed"], "Frozen protocol mismatch")
    return full, design(dev,full)


def evaluate(key, spec, baseline):
    from server import r, f, verify_protocol
    import preflight
    with ph.model_lock(key):
        if ph.job(key,spec,"choice","fp16",partial=True) is not None:
            print("Verified, skipping",key)
            return
        lock, _ = verify_protocol(key)
        preflight.inputs(key,lock)
        r.RESULTS_DIR = OUT/"runtime"
        r.status = lambda event, **data: print(event,data,flush=True)
        r.configure_determinism(ph.DEV_SEED)
        direct, name = r.configure_direct_eval(key,"fp16",None)
        model, tok = direct.load_model(key,name)
        require(tok.padding_side=="left","Unexpected padding")
        def worker(batch,mode):
            original = [dict(x,choices=baseline[x["doc_id"]]["choices"]) for x in batch]
            require(ph.prompts(f,tok,key,spec,original,mode) ==
                    [baseline[x["doc_id"]]["prompt"] for x in batch], "Original prompt changed")
            return ph.infer(model,tok,f,key,spec,batch,mode)
        ph.job(key,spec,"choice","fp16",worker)


def summarize(full,spec):
    details, stats, flow = [], [], []
    for key in p.MODEL_SPECS:
        a,b = [ph.job(key,s,"choice","fp16") for s in (full,spec)]
        items = paired(key,a,b,dict(variant="fp16",seed=""),"choice","content")
        flow.extend(transitions(items))
        for row,x,y in zip(items,a,b):
            for col,obj in (("before",x),("after",y)):
                row[col+"_value"] = obj["choices"][LABELS.index(row[col])]
            row["value_switch"] = int(ph.number(row["before_value"]) != ph.number(row["after_value"]))
        details.extend(items)
        for metric in ("label_switch","value_switch"):
            stats.append(dict(model=key,metric=metric,**report.estimate(100*np.array([r[metric] for r in items]))))
    folder = OUT/"report"
    folder.mkdir(exist_ok=True)
    for name,rows in (("items",details),("transitions",flow),("switches",stats)):
        tmp = folder/(name+".csv.tmp")
        with tmp.open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(folder/(name+".csv"))
    ph.pin(folder/"complete.json",dict(design=p.json_sha256(spec),rows=len(details)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(p.MODEL_SPECS))
    parser.add_argument("--report",action="store_true")
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    full,spec=reference()
    print(spec["checks"],flush=True)
    if args.execute:
        ph.pin(ph.ROOT/(STAGE+".json"),spec)
        if args.model:
            evaluate(args.model,spec,ph.job(args.model,full,"choice","fp16"))
        elif args.report:
            summarize(full,spec)
        else:
            for key in p.MODEL_SPECS:
                ph.job(key,full,"choice","fp16")
