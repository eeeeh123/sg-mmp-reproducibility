"""Print missing jobs for one model and stage. Never launch them."""
import argparse
import shlex

import checks
from checks import MODES, NEW, QUANTIZED_MCQ, STRUCT, p, prefix, read, result_file

STAGES = ("screen", "allocation", "structured", "mcq")


def pending(key, stage, seeds=p.CALIB_SEEDS):
    """Yield argument lists, not executable shell text. Re-plan after screening."""
    root = checks.OUT
    archive = checks.BASE
    if not (archive/result_file(key, "fp16", "free")).is_file():
        raise FileNotFoundError("Restore the full v4 archive before planning")
    selection = read(archive.parent/"selections"/(key+".json"))
    policy = root/"screens"/key/"policy.json"
    if stage == "screen":
        if not policy.exists():
            yield ["screen",key]
        return
    for seed in seeds:
        if stage == "mcq":
            variants = (("fp16",) if seed == 41 else ()) + QUANTIZED_MCQ
            modes = MODES
        else:
            variants = NEW if stage == "allocation" else STRUCT
            modes = ("free",)
        for variant in variants:
            if variant == "alternate" and not policy.exists():
                print(f"# {key} alternate c{seed} deferred until screen completes. Re-plan allocation.")
                continue
            source = checks.matches(key, variant, seed, selection)
            if source:
                print(f"# reuse {key} {variant} c{seed} from {source}")
                continue
            calib = None if variant == "fp16" else seed
            method = p.method_id(variant,calib)
            for mode in modes:
                path = result_file(key,method,mode)
                frozen = (mode == "label" and calib in (None,41)) or (variant in STRUCT and seed == 41)
                if (archive/path).exists() != frozen:
                    raise ValueError(f"Unexpected or missing archived evidence: {path}")
                if frozen:
                    continue
                batch = p.DEFAULT_EVAL_BATCH_SIZE if mode == "free" else p.DEFAULT_FORMAT_BATCH_SIZE
                if prefix(root/"results"/path,{},batch,p.GSM8K_TEST_SIZE) == p.GSM8K_TEST_SIZE:
                    continue
                args = ["generate" if mode == "free" else "mcq",key,"--variant",variant]
                if mode != "free":
                    args += ["--mode",mode]
                if calib is not None:
                    args += ["--seed",str(calib)]
                yield args


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=STAGES)
    parser.add_argument("model",choices=p.MODEL_SPECS)
    args = parser.parse_args()
    for job in pending(args.model,args.stage):
        print(shlex.join(["python","reviewer1/server.py",*job]))
