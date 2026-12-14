"""Offline reports. Run from the v4 root, without loading checkpoints."""
import argparse
import csv
import itertools
import json
import random
import re
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from checks import matches, allocation

sys.path.insert(0, str(Path.cwd()))
from experiments.revision_full import protocol as p

RUN = Path("reviewer1_runs")
SEEDS = p.CALIB_SEEDS
N = 1319
LABELS = "ABCD"
PARSERS = ("flex", "strict", "hybrid", "cue")
TABLES = defaultdict(list)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def emit(table, **row):
    TABLES[table].append(row)


def load(key, method, mode="free"):
    path = (Path("samples") / f"{key}__{method}__gsm8k1319.jsonl" if mode == "free"
            else Path("format_control") / f"{key}__{method}__gsm8k_mcq1319.jsonl")
    if mode not in ("free", "label"):
        path = Path(mode) / path
    sources = [root/path for root in (p.RESULTS_DIR, RUN/"results") if (root/path).exists()]
    if len(sources) != 1:
        raise FileNotFoundError(f"Expected exactly one input for {path}: {sources}")
    rows = sorted(records(sources[0]), key=lambda x: x["doc_id"])
    if [x["doc_id"] for x in rows] != list(range(N)):
        raise ValueError(path)
    for x in rows:
        if (x["model_revision"] != lock["model_snapshots"][key]["resolved_revision"]
                or x["dataset_manifest_sha256"] != lock["dataset_snapshot"]["manifest_sha256"]
                or x["protocol_version"] != p.PROTOCOL_VERSION or x["correct"] not in (0, 1)):
            raise ValueError(path)
        if sources[0].is_relative_to(RUN) and (x.get("method")!=method or x.get("mode")!=mode):
            raise ValueError(f"Different method or scoring rule in {path}")
        if mode == "free":
            if (x["max_new_tokens"] != 256 or x["eval_batch_size_per_gpu"] != 4 or
                    any(x[k] != reference[x["doc_id"]][k] for k in ("question","gold"))):
                raise ValueError(path)
        elif (x["format_batch_size_per_gpu"] != 2 or
              x["choices"][LABELS.index(x["gold_label"])].replace(",", "") != reference[x["doc_id"]]["gold"]
              or int(x["prediction_label"] == x["gold_label"]) != x["correct"]):
            raise ValueError(path)
    return rows


def acc(rows):
    return np.array([x["correct"] for x in rows], dtype=float)*100


def interval(values):
    return np.nanpercentile(values, [2.5, 97.5]).tolist()


def estimate(data):
    # One shared item draw across seeds, with a separate crossed sensitivity interval.
    rng = np.random.default_rng(20261214)
    a = np.atleast_2d(data)
    item, crossed = [], []
    for _ in range(100):
        draw = rng.integers(a.shape[1], size=(100, a.shape[1]))
        means = a[:, draw].mean(axis=2)
        item.extend(means.mean(axis=0))
        if len(a) > 1:
            crossed.extend(means[rng.integers(len(a), size=means.shape), np.arange(100)].mean(axis=0))
    return dict(pp=float(a.mean()), item95=interval(item), crossed95=interval(crossed) if crossed else None)


def num(value):
    try:
        return Decimal(value) if value else None
    except InvalidOperation:
        return None


def norm(x):
    return x.replace(",", "").replace("$", "").removesuffix(".") if x is not None else None


def parse(text):
    prefix = re.split(r"Question:|</s>|<\|(?:im_end|user|system)\|>", text)[0]
    matches = list(re.finditer(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", prefix))
    flex = norm(matches[-1][0]) if matches else None
    strict = re.search(r"#### (\-?[0-9\.\,]+)", prefix)
    value = norm(strict[1]) if strict else None
    cues = re.findall(r"(?i)(?:final answer|answer is|answer:)\s*(?:is|:)?\s*\$?(-?\d[\d,]*(?:\.\d+)?)", prefix)
    return dict(flex=flex, strict=value, hybrid=value or flex, cue=norm(cues[-1]) if cues else value or flex), dict(
        next_question=int("Question:" in text), multiple=int(len(matches)>1),
        missing=int(not re.search(r"\d", prefix)), malformed=int("####" in prefix and not strict),
        trailing_text=int(bool(matches and re.search("[a-zA-Z]", prefix[matches[-1].end():]))))


def audit(key, out):
    results = {}
    for method in ["fp16"]+[p.method_id(v,s) for v in ("gptq_w4","sg_mmp") for s in SEEDS]:
        rows = load(key, method)
        groups = defaultdict(list)
        with (out/f"{key}__{method}.jsonl").open("x", encoding="utf8") as file:
            for x in rows:
                pred, flags = parse(x["generation"])
                if pred["flex"] != x["prediction"] or int(pred["flex"] == norm(x["gold"])) != x["correct"]:
                    raise ValueError((key,method,x["doc_id"]))
                flags["truncated"] = int(x["truncated"])
                flags["unguarded_change"] = int(parse(x["generation"].replace("Question:", ""))[0]["flex"] != pred["flex"])
                category = ("numeric_conflict" if len({num(v) for v in pred.values()}-{None})>1
                            else "coverage_conflict" if len(set(map(num,pred.values())))>1
                            else "missing" if num(pred["flex"]) is None else "agree")
                row = dict(x, **pred, **flags, stratum=category, model=key, method=method)
                groups[category].append(row)
                print(json.dumps(row), file=file)
        all_rows = sorted(itertools.chain.from_iterable(groups.values()), key=lambda x:x["doc_id"])
        for group, pool in groups.items():
            size = min(len(pool), 10 if "conflict" in group else 4)
            for x in random.Random(f"{key}:{method}:{group}:41").sample(pool,size):
                emit("manual", **x, population=len(pool), sampled=size, human_answer="", notes="")
        for rule in PARSERS:
            scores = np.array([int(x[rule] == norm(x["gold"])) for x in all_rows])*100
            results[method,rule] = scores
            emit("coverage", model=key, method=method, rule=rule, n=N, accuracy=scores.mean(),
                 extracted=sum(num(x[rule]) is not None for x in all_rows),
                 unextracted=sum(num(x[rule]) is None for x in all_rows),
                 coverage=np.mean([num(x[rule]) is not None for x in all_rows]),
                 **{k:sum(x[k] for x in all_rows) for k in flags})
        for a,b in itertools.combinations(PARSERS,2):
            pairs = [(num(x[a]),num(x[b])) for x in all_rows if None not in (num(x[a]),num(x[b]))]
            emit("agreement", model=key, method=method, a=a,b=b, both=len(pairs),
                 agreement=np.mean([u==v for u,v in pairs]) if pairs else None)
    if key=="gemma2":
        # Original 7.42% denominator includes W5 and W6.
        files = ["fp16"]+[p.method_id(v,s) for v in ("gptq_w4","sg_mmp","gptq_w5","gptq_w6") for s in SEEDS]
        count = sum(parse(x["generation"])[0]["strict"] is not None for m in files for x in load(key,m))
        emit("gemma_strict", files=len(files), n=N*len(files), matched=count, coverage=count/(N*len(files)))
    for rule in PARSERS:
        delta = [results[p.method_id("sg_mmp",s),rule]-results[p.method_id("gptq_w4",s),rule] for s in SEEDS]
        emit("parser_effects", model=key, rule=rule, seeds=list(SEEDS),
             seed_pp=np.mean(delta,axis=1).tolist(), **estimate(delta))


def review(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    for x in rows:
        if x["human_answer"] not in ("NONE","UNCLEAR") and num(x["human_answer"]) is None:
            raise ValueError("Complete all human_answer cells with a number, NONE or UNCLEAR")
    for (model,method), group in itertools.groupby(sorted(rows,key=lambda x:(x["model"],x["method"])),
                                                  key=lambda x:(x["model"],x["method"])):
        group = list(group)
        for rule in PARSERS:
            valid = [x for x in group if x["human_answer"]!="UNCLEAR" and num(x[rule]) is not None]
            weights = [int(x["population"])/int(x["sampled"]) for x in valid]
            errors = [num(x[rule])!=num(x["human_answer"]) for x in valid]
            emit("human_errors", model=model,method=method,rule=rule,reviewed=len(group),
                 unclear=sum(x["human_answer"]=="UNCLEAR" for x in group), extracted=len(valid),
                 errors=sum(errors), weighted_error=np.average(errors,weights=weights) if valid else None)


def conditions(key, modes, seeds):
    saved = {}
    for mode in modes:
        for method in ["fp16"]+[p.method_id(v,s) for s in seeds for v in ("gptq_w4","sg_mmp")]:
            rows = load(key,method,mode)
            saved[mode,method] = acc(rows)
            if mode == "free":
                continue
            original = load(key,method,"label")
            for x,y in zip(rows,original):
                expected = list(y["choices"])
                if mode=="rotate":
                    expected = expected[1:]+expected[:1]
                if mode=="distractors":
                    pos = LABELS.index(y["gold_label"])
                    correct = expected.pop(pos)
                    expected.reverse()
                    expected.insert(pos,correct)
                if x["choices"]!=expected:
                    raise ValueError("Unexpected target choices")
            for label in LABELS:
                subset = [x for x in rows if x["gold_label"]==label]
                emit("positions",model=key,mode=mode,method=method,label=label,n=len(subset),
                     accuracy=acc(subset).mean() if subset else None)
            def choice(x):
                return x["choices"][LABELS.index(x["prediction_label"])]
            emit("switches", model=key,mode=mode,method=method,
                 answer_switch=np.mean([choice(x)!=choice(y) for x,y in zip(original,rows)]),
                 **estimate(acc(rows)-acc(original)))
        fp = saved[mode,"fp16"]
        for s in seeds:
            w4 = saved[mode,p.method_id("gptq_w4",s)]
            sg = saved[mode,p.method_id("sg_mmp",s)]
            for variant,q in (("gptq_w4",w4),("sg_mmp",sg)):
                meta = dict(model=key,mode=mode,seed=s,variant=variant)
                for i,(base,new) in enumerate(zip(fp,q)):
                    emit("items",**meta,doc_id=i,fp=int(base/100),quant=int(new/100))
                for condition, mask in [("all",fp>=0),("correct",fp==100),("wrong",fp==0)]:
                    if not mask.any():
                        continue
                    emit("transitions",**meta,condition=condition,n=int(mask.sum()),
                         fp_accuracy=fp[mask].mean(),accuracy=q[mask].mean(),
                         **{f"{a}{b}":int(((fp==a*100)&(q==b*100)&mask).sum())
                            for a,b in itertools.product((1,0),repeat=2)}, **estimate((q-fp)[mask]))
                if mode!="free":
                    free = saved["free","fp16"]
                    diff = free-saved["free",p.method_id(variant,s)]-(fp-q)
                    for a,b in itertools.product((0,100),repeat=2):
                        mask = (free==a)&(fp==b)
                        if mask.any():
                            emit("joint_fp",**meta,free_fp=a,mcq_fp=b,n=int(mask.sum()),**estimate(diff[mask]))
                    emit("interaction",**meta,**estimate(diff))
            if mode!="free":
                diff = saved["free",p.method_id("sg_mmp",s)]-saved["free",p.method_id("gptq_w4",s)]-(sg-w4)
                emit("interaction",model=key,mode=mode,seed=s,variant="recovery",**estimate(diff))
        if mode!="free" and len(seeds)>1:
            for v in ("gptq_w4","sg_mmp","recovery"):
                def effect(condition,s):
                    w = saved[condition,p.method_id("gptq_w4",s)]
                    if v=="recovery":
                        return saved[condition,p.method_id("sg_mmp",s)]-w
                    return saved[condition,"fp16"]-saved[condition,p.method_id(v,s)]
                emit("interaction",model=key,mode=mode,seed="observed_mean",variant=v,
                     **estimate([effect("free",s)-effect(mode,s) for s in seeds]))


def random_controls(key, sel, summary):
    families = summary["random_same_budget_controls"]
    if len(families)!=6:
        raise ValueError("Expected six families")
    for family in families:
        if family["model_key"]!=key:
            continue
        kind = family["allocation_kind"]
        sets = sel["random_allocation_manifest"][kind+"_sets"]
        tol = 1e-6 if kind=="layer" else .01
        values, included = [], False
        for i,placement in enumerate(sets):
            names = (set(placement) if kind=="module" else {x["name"] for x in sel["module_rows"]
                     if x["layer"] in placement or x["short"] in p.QKV_SHORT_NAMES})
            bits = p.average_bits(sel["module_rows"],names)
            if abs(bits-sel["actual_avg_bits"])>tol:
                raise ValueError("Unmatched random budget")
            method = ("random_" if kind=="layer" else "random_modules_")+str(i)+"__c41"
            value = acc(load(key,method)).mean()
            same = names==set(sel["w8_module_names"])
            included |= same
            emit("placements", model=key,kind=kind,id=i,accuracy=value,bits=bits,sg_policy=same,placement=placement)
            values.append(value)
        n = len(values)
        for row in TABLES["placements"][-n:]:
            row["rank_in_family"] = 1+sum(v>row["accuracy"] for v in values)
        sg = acc(load(key,"sg_mmp__c41")).mean()
        if n!=family["completed_random_allocations"] or abs(np.mean(values)-family["random_mean"])>1e-8:
            raise ValueError("Archive mismatch")
        if key=="smollm" and kind=="layer" and (n!=24 or not included):
            raise ValueError("Changed exhaustive family")
        threshold = .05/len(families)
        emit("random",model=key,kind=kind,n=n,tolerance=tol,sg=sg,includes_sg=included,
             rank=1+sum(v>sg for v in values),ties=sum(v==sg for v in values),
             mean=np.mean(values),sd=np.std(values,ddof=1),quantiles=np.percentile(values,[0,25,50,75,100]).tolist(),
             p=(1+sum(v>=sg for v in values))/(n+1),grid=f"k/{n+1}, k=1..{n+1}",
             minimum=1/(n+1),holm_first=threshold,attainable=1/(n+1)<=threshold,
             required_n=int(np.ceil(1/threshold))-1)


def costs(key,sel,folder,source):
    layers = len(sel["ranking"])
    rows = []
    splits = lock["screen_splits"] if source=="original" else read(folder/"splits.json")
    for i,split in enumerate(splits):
        probe = records(folder/f"split_{i}.jsonl")
        if (len(probe)!=layers+1 or sum(x["type"]=="baseline" for x in probe)!=1 or
                sorted(x["layer"] for x in probe if x["type"]=="layer")!=list(range(layers)) or
                any(x["n"]!=256 or x["split_indices_sha256"]!=split["indices_sha256"] or
                    x["calibration_seed"]!=SEEDS[i] for x in probe)):
            raise ValueError(f"Inconsistent screen {folder}/{i}")
        rows.extend(probe)
    seconds = sum(x["elapsed_s"] for x in rows)
    emit("screen_cost",model=key,source=source,actual=len(rows),expected=3*(layers+1),
         end_to_end_s=read(folder/"policy.json")["wall_s"] if source=="alternate" else None,
         complete=len(rows)==3*(layers+1),examples=sum(x["n"] for x in rows),
         eval_wall_seconds=seconds,one_gpu_eval_hours=seconds/3600)
    return seconds


def allocation_report(key,sel,full):
    original = costs(key,sel,p.SCREEN_DIR/key,"original")
    variants = ["sg_mmp","gptq_w5","gptq_w6"]
    if full:
        variants += ["fixed","uniform","alternate","qkv_priority_matched","hessian_diag_matched"]
        folder = RUN/"screens"/key
        alt = read(folder/"policy.json")
        alternate = costs(key,sel,folder,"alternate")
        for name,x in (("original",sel),("alternate",alt)):
            for rank,row in enumerate(x["ranking"],1):
                emit("ranks",model=key,source=name,rank=rank,selected=row["layer"] in x["selected_layers"],**row)
    sg = [acc(load(key,p.method_id("sg_mmp",s))) for s in SEEDS]
    for variant in variants:
        delta, contrast = [], []
        for i,s in enumerate(SEEDS):
            method = p.method_id(variant,s)
            source = matches(key,variant,s,sel)
            a = acc(load(key,source or method))
            w = acc(load(key,p.method_id("gptq_w4",s)))
            delta.append(a-w)
            contrast.append(sg[i]-a)
            bits = sel["actual_avg_bits"]
            names = sel["w8_module_names"]
            if variant in ("gptq_w5","gptq_w6"):
                bits,names = int(variant[-1]),[]
            elif source:
                names = sorted(allocation(key,variant,sel))
            elif variant!="sg_mmp":
                path = RUN/"states"/key/str(s)/(variant+".json")
                meta = read(path if path.exists() else p.state_metadata_path(key,s,variant))
                names = meta["selected_module_names"]
                bits = meta["parameter_weighted_average_bits"]
                if abs(bits-p.average_bits(sel["module_rows"],set(names)))>1e-6 or abs(bits-sel["actual_avg_bits"])>.01:
                    raise ValueError(method)
            layers = sorted({x["layer"] for x in sel["module_rows"] if x["name"] in names and x["short"] not in p.QKV_SHORT_NAMES})
            emit("allocations",model=key,method=method,source=source or method,accuracy=a.mean(),w4=w.mean(),bits=bits,
                 modules=names,non_qkv_layers=layers,screen_eval_s=original if variant=="sg_mmp" else
                 alternate if variant=="alternate" else 0,**estimate(a-w))
        emit("observed_seeds",model=key,variant=variant,comparison="minus_w4",**estimate(delta))
        emit("observed_seeds",model=key,variant=variant,comparison="sg_minus_method",**estimate(contrast))


def main():
    global lock,reference
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=["archive","audit","mcq","allocation","review"])
    cli.add_argument("out",type=Path)
    cli.add_argument("--manual",type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.stage=="review":
        review(args.manual)
    else:
        lock = read(p.OUT/"protocol_lock.json")
        reference = records(p.RESULTS_DIR/"samples/qwen05__fp16__gsm8k1319.jsonl")
        reference.sort(key=lambda x:x["doc_id"])
        for key,spec in p.MODEL_SPECS.items():
            sel = read(p.OUT/"selections"/(key+".json"))
            if args.stage=="audit":
                audit(key,args.out)
            elif args.stage=="mcq":
                conditions(key,["free","label","text","rotate","distractors"],SEEDS)
            elif args.stage=="allocation":
                allocation_report(key,sel,True)
            else:
                summary = read(p.OUT/"analysis_full.json")
                random_controls(key,sel,summary)
                conditions(key,["free","label"],[41])
                allocation_report(key,sel,False)
                config = spec["path"]/"config.json"
                tokenizer = spec["path"]/"tokenizer_config.json"
                emit("config",model=key,revision=lock["model_snapshots"][key]["resolved_revision"],
                     context=read(config).get("max_position_embeddings") if config.exists() else "unknown",
                     style=spec["prompt_style"],template=(read(tokenizer).get("chat_template") if tokenizer.exists()
                     and spec["prompt_style"]=="chat" else spec["prompt_style"]),
                     demos="GSM8K train 0..4",max_new_tokens=256,parser="flex (first Question stop, last match)",
                     gptq="W4/5/6 asymmetric group 128",w8="per output channel absmax/127",overlap="unknown")
                for x in summary["external_baselines"]:
                    if x["model_key"]==key:
                        old = x["model_level_sg_minus_tacq"]
                        paired = [acc(load(key,p.method_id("external_sg_contemporary",s))) -
                                  acc(load(key,p.method_id("external_tacq",s))) for s in SEEDS]
                        if not np.allclose(np.mean(paired,axis=1),old["seed_deltas"]):
                            raise ValueError("Contemporary pairing differs from registration")
                        emit("tacq",model=key,method=x["method_label"],**estimate(paired),
                             fixed_seed_holm_p=old["paired_item_cluster_sign_flip_p_holm_two_models"],
                             archived_nested95=old["ci95"],seed_pp=old["seed_deltas"])
    for name,rows in TABLES.items():
        with (args.out/(name+".csv")).open("x",encoding="utf-8-sig",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
            writer.writeheader()
            writer.writerows(rows)
    (args.out/"COMPLETE").touch()


if __name__=="__main__":
    main()
