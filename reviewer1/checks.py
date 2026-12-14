"""Shared allocation identity and resume guards. No inference imports."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from experiments.revision_full import protocol as p

if p.PROTOCOL_VERSION != "revision-full-v4":
    raise RuntimeError("Run from the sg-mmp-reproducibility v4 repository root")

OUT = p.ROOT / "reviewer1_runs"
BASE = p.RESULTS_DIR
NEW = ("fixed", "uniform", "alternate")
STRUCT = ("qkv_priority_matched", "hessian_diag_matched")
QUANTIZED_MCQ = ("gptq_w4", "sg_mmp")
MODES = ("label", "text", "rotate", "distractors")
LABELS = "ABCD"


def result_file(model, method, mode):
    if mode == "free":
        return Path("samples") / f"{model}__{method}__gsm8k1319.jsonl"
    if mode not in MODES:
        raise ValueError(f"Unknown scoring mode {mode}")
    path = Path("format_control") / f"{model}__{method}__gsm8k_mcq1319.jsonl"
    return path if mode == "label" else Path(mode) / path


def choices_for(item, mode):
    choices = list(item["choices"])
    index = item["correct_index"]
    if mode == "rotate":
        choices = choices[1:] + choices[:1]
        index = (index - 1) % 4
    elif mode == "distractors":
        gold = choices.pop(index)
        choices.reverse()
        choices.insert(index, gold)
    return dict(item, choices=choices, correct_index=index, correct_label=LABELS[index])


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def prefix(path, identity, batch, n=1319, *, check_row=None):
    """Accept only a complete ordered prefix with matching job provenance."""
    if not path.exists():
        return 0
    count = 0
    with path.open(encoding="utf8") as stream:
        for line in stream:
            x = json.loads(line)
            if (not line.endswith("\n") or type(x["doc_id"]) is not int or x["doc_id"] != count
                    or type(x["correct"]) is not int or x["correct"] not in (0,1)
                    or any(x.get(k)!=v for k,v in identity.items())):
                raise ValueError(f"Corrupt or incompatible record {count} in {path}")
            if identity.get("mode") in MODES:
                check_scores(x, "scores", path)
            if check_row is not None:
                check_row(x)
            count += 1
    if count>n or (count<n and count%batch):
        raise ValueError(f"Partial batch in {path}. Preserve a backup and restore the last whole batch.")
    return count


def check_scores(row, field, path):
    values = row.get(field)
    if (not isinstance(values, list) or len(values) != 4
            or not all(type(x) in (int, float) and math.isfinite(x) for x in values)
            or row.get("gold_label") not in tuple(LABELS)
            or row.get("prediction_label") != LABELS[values.index(max(values))]
            or row["correct"] != int(row["prediction_label"] == row["gold_label"])):
        raise ValueError(f"Invalid scores for item {row['doc_id']} in {path}")


def matches(model, variant, seed, selection):
    """Reuse only exact module sets, same calibration and same v4 generation."""
    if variant not in NEW:
        return None
    target = allocation(model,variant,selection)
    candidates = [("sg_mmp",selection["w8_module_names"])]
    if seed==41:
        manifest = selection["random_allocation_manifest"]
        p.validate_random_allocation_manifest(manifest)
        for i,layers in enumerate(manifest["layer_sets"]):
            names = [x["name"] for x in selection["module_rows"]
                     if x["short"] in p.QKV_SHORT_NAMES or x["layer"] in layers]
            candidates.append((f"random_{i}",names))
        candidates.extend((f"random_modules_{i}",v) for i,v in enumerate(manifest["module_sets"]))
    for name,modules in candidates:
        if set(modules)==target:
            method = p.method_id(name,seed)
            file = BASE/"samples"/f"{model}__{method}__gsm8k1319.jsonl"
            expected = dict(protocol_version=p.PROTOCOL_VERSION, max_new_tokens=256,
                            eval_batch_size_per_gpu=4, model_revision=selection["model_snapshot"]["resolved_revision"],
                            dataset_manifest_sha256=selection["dataset_snapshot"]["manifest_sha256"],
                            canonical_test_set="openai/gsm8k/main:test:all-1319")
            if prefix(file,expected,4)==1319:
                return method
    return None


def allocation(model, variant, selection, *, root=None):
    rows = selection["module_rows"]
    layers = sorted({x["layer"] for x in rows})
    n = len(selection["selected_layers"])
    if variant == "alternate":
        data = read((root or OUT) / "screens" / model / "policy.json")
        if data["original_selection_sha256"] != p.json_sha256(selection):
            raise ValueError("Stale alternate screen")
        names = set(data["w8_module_names"])
    else:
        names = {x["name"] for x in rows if x["short"] in p.QKV_SHORT_NAMES}
        # Fixed template spreads residual upgrades by role. Uniform upgrades whole layers.
        for j, role in enumerate(("o_proj", "gate_proj", "up_proj", "down_proj")):
            ids = [layers[(j*n+i) % len(layers)] if variant == "fixed"
                   else layers[(2*i+1)*len(layers)//(2*n)] for i in range(n)]
            names.update(x["name"] for x in rows if x["short"] == role and x["layer"] in ids)
    if abs(p.average_bits(rows, names)-selection["actual_avg_bits"]) > 1e-6:
        raise ValueError("Budget mismatch")
    return names
