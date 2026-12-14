"""Print missing jobs for one model and stage. Never launch them."""
import argparse
from checks import matches, read, prefix
from pathlib import Path


def job(path, command):
    if path.exists():
        if path.suffix==".jsonl":
            if prefix(path,{},2 if "mcq" in command else 4)==1319:
                return
        else:
            return
    print("python reviewer1/server.py "+command)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["screen","allocation","structured","mcq"])
    parser.add_argument("model",choices=["qwen05","qwen15","smollm","gemma2"])
    args = parser.parse_args()
    key = args.model
    root = Path("reviewer1_runs")
    archive = Path("experiments/revision_full/outputs/results")
    if not (archive/"samples"/f"{key}__fp16__gsm8k1319.jsonl").exists():
        parser.error("Restore full v4 archive before planning")
    selection = read(archive.parent/"selections"/(key+".json"))
    if args.stage=="screen":
        job(root/"screens"/key/"policy.json",f"screen {key}")
    for seed in (41,97,193):
        if args.stage in ("allocation","structured"):
            variants = (["fixed","uniform","alternate"] if args.stage=="allocation"
                        else ["qkv_priority_matched","hessian_diag_matched"])
            for v in variants:
                path = Path("samples")/f"{key}__{v}__c{seed}__gsm8k1319.jsonl"
                if (archive/path).exists():
                    continue
                if v=="alternate" and not (root/"screens"/key/"policy.json").exists():
                    print(f"# alternate c{seed} deferred until screen completes. Re-plan allocation.")
                    continue
                source = matches(key,v,seed,selection)
                if source:
                    print(f"# reuse {key} {v} c{seed} from {source}")
                    continue
                job(root/"results"/path,f"generate {key} --variant {v} --seed {seed}")
        if args.stage=="mcq":
            for v in (["fp16"] if seed==41 else [])+["gptq_w4","sg_mmp"]:
                method = v if v=="fp16" else f"{v}__c{seed}"
                options = "" if v=="fp16" else f" --seed {seed}"
                for mode in ("label","text","rotate","distractors"):
                    path = Path("format_control")/f"{key}__{method}__gsm8k_mcq1319.jsonl"
                    if mode!="label":
                        path = Path(mode)/path
                    if (archive/path).exists():
                        continue
                    job(root/"results"/path,f"mcq {key} --variant {v} --mode {mode}{options}")
