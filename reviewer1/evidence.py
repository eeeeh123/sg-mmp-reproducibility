"""Validate Reviewer 1 outputs without loading a quantized state."""
import json
import math
import random
import statistics

import checks
from checks import MODES, NEW, STRUCT, choices_for, p, prefix, read


def require(ok, message):
    if not ok:
        raise ValueError(message)


def alternate_splits(lock):
    excluded = set(p.FEWSHOT_TRAIN_INDICES)
    original = lock["screen_splits"]
    require([x["calibration_seed"] for x in original] == list(p.CALIB_SEEDS),
            "Unexpected screen calibration seeds")
    for i, split in enumerate(original):
        require(split["split_id"] == i and split["n"] == len(split["indices"]) == p.SCREEN_N
                and split["indices_sha256"] == p.json_sha256(split["indices"]),
                f"Invalid frozen split {i}")
        excluded.update(split["indices"])
    pool = sorted(set(range(lock["train_size"])) - excluded)
    splits = []
    for i, split in enumerate(original):
        seed = 20261214 + i
        ids = sorted(random.Random(seed).sample(pool, p.SCREEN_N))
        pool = sorted(set(pool) - set(ids))
        splits.append(dict(split, seed=seed, indices=ids, indices_sha256=p.json_sha256(ids)))
    return splits


class Evidence:
    """One locked model. Missing rows mean pending work. Incompatible rows are errors."""

    def __init__(self, key, lock, selection, manifest):
        self.key = key
        self.lock = lock
        self.selection = selection
        self.manifest = manifest
        self.root = checks.OUT
        self.screens = self.root / "screens" / key
        self.splits = alternate_splits(lock)
        self.layers = sorted({x["layer"] for x in selection["module_rows"]})
        require(self.layers and selection["model_key"] == key and
                selection["model_snapshot"] == lock["model_snapshots"][key] and
                selection["dataset_snapshot"] == manifest["dataset_snapshot"] == lock["dataset_snapshot"],
                f"Inconsistent snapshots for {key}")
        self.common = dict(protocol_version=p.PROTOCOL_VERSION,
                           dataset_manifest_sha256=lock["dataset_snapshot"]["manifest_sha256"],
                           model_revision=selection["model_snapshot"]["resolved_revision"])
        self.manifest_hash = p.json_sha256(manifest)
        require(len(manifest["items"]) == p.GSM8K_TEST_SIZE, "Wrong MCQ item count")
        for i, x in enumerate(manifest["items"]):
            require(x["doc_id"] == i and len(set(x["choices"])) == len(x["choices"]) == 4
                    and 0 <= x["correct_index"] < 4 and checks.LABELS[x["correct_index"]] == x["correct_label"],
                    f"Invalid archived choices for item {i}")

    def split_rows(self, i):
        """Validate even a partial screen before the original v4 runner appends to it."""
        path = self.screens / f"split_{i}.jsonl"
        if not path.exists():
            return []
        split = self.splits[i]
        require(read(self.screens / "splits.json") == self.splits, "Screen split manifest changed")
        identity = dict(self.common, model_key=self.key, split_id=i, split_seed=split["seed"],
                        split_indices_sha256=split["indices_sha256"], calibration_seed=split["calibration_seed"],
                        eval_batch_size_per_gpu=p.DEFAULT_EVAL_BATCH_SIZE, max_new_tokens=p.MAX_NEW_TOKENS,
                        quantizer="GPTQ-W4", group_size=p.GROUP_SIZE, n=p.SCREEN_N)
        rows = []
        with path.open(encoding="utf8") as stream:
            for j, line in enumerate(stream):
                row = json.loads(line)
                require(line.endswith("\n") and j <= len(self.layers)
                        and all(row.get(k) == v for k, v in identity.items())
                        and type(row["correct"]) is int and 0 <= row["correct"] <= p.SCREEN_N
                        and row["accuracy"] == 100 * row["correct"] / p.SCREEN_N
                        and math.isfinite(row["elapsed_s"]) and row["elapsed_s"] >= 0,
                        f"Invalid probe {j} in {path}")
                if j == 0:
                    require(row["type"] == "baseline" and row.get("layer") is None,
                            f"Missing FP16 baseline: {path}")
                else:
                    require(row["type"] == "layer" and row["layer"] == self.layers[j-1]
                            and row["drop_vs_fp16"] == rows[0]["accuracy"] - row["accuracy"],
                            f"Unexpected layer or drop in {path} row {j}")
                rows.append(row)
        return rows

    def derive_policy(self):
        drops, ranks = [], []
        for i in range(len(self.splits)):
            rows = self.split_rows(i)
            require(len(rows) == len(self.layers)+1, f"Incomplete screen for {self.key} split {i}")
            scores = {x["layer"]: x["drop_vs_fp16"] for x in rows[1:]}
            order = sorted(self.layers, key=lambda k: (-scores[k], k))
            ranks.append({k: j+1 for j, k in enumerate(order)})
            drops.append(scores)
        ranking = [dict(layer=k, mean_rank=statistics.mean(x[k] for x in ranks),
                        mean_drop=statistics.mean(x[k] for x in drops)) for k in self.layers]
        ranking.sort(key=lambda x: (x["mean_rank"], -x["mean_drop"], x["layer"]))
        policy = p.select_layers_under_budget(ranking, self.selection["module_rows"])
        require(abs(policy["actual_avg_bits"] - self.selection["actual_avg_bits"]) <= 1e-6,
                "Alternate policy violates the locked budget")
        calls = len(self.splits)*(len(self.layers)+1)
        return dict(policy, ranking=ranking, calls=calls, expected=calls, splits=self.splits,
                    original_selection_sha256=p.json_sha256(self.selection))

    def verify_policy(self):
        path = self.screens / "policy.json"
        saved = read(path)
        require(all(saved.get(k) == v for k, v in self.derive_policy().items()),
                f"Policy differs from the verified probes: {path}")
        return path

    def identity(self, method, mode, *, frozen=False):
        if mode == "free":
            fields = dict(self.common, canonical_test_set="openai/gsm8k/main:test:all-1319",
                          eval_batch_size_per_gpu=p.DEFAULT_EVAL_BATCH_SIZE, max_new_tokens=p.MAX_NEW_TOKENS)
            if not frozen:
                variant, seed = method.rsplit("__c", 1)
                if variant in NEW:
                    policy = sorted(checks.allocation(self.key, variant, self.selection, root=self.root))
                else:
                    require(variant in STRUCT, f"Unexpected generation method {method}")
                    meta = self.root / "states" / self.key / seed / (variant + ".json")
                    if not meta.exists():
                        meta = p.state_metadata_path(self.key, int(seed), variant)
                    policy = sorted(read(meta)["selected_module_names"])
                fields.update(method=method, mode=mode, reviewer_policy_sha256=p.json_sha256(policy))
        else:
            require(mode in MODES, f"Unknown mode: {mode}")
            fields = dict(self.common, format_batch_size_per_gpu=p.DEFAULT_FORMAT_BATCH_SIZE)
            if not frozen:
                fields.update(method=method, mode=mode, choice_seed=self.manifest["choice_seed"],
                              manifest_sha256=self.manifest_hash, canonical_test_set="openai/gsm8k/main:test:all-1319")
        return fields

    def count(self, path, method, mode, *, frozen=False):
        if not path.exists():
            return 0
        identity = self.identity(method, mode, frozen=frozen)
        if mode == "free":
            from experiments.fix_gsm8k_500.direct_eval import extract_prediction, gold_answer, is_correct

        def check(row):
            item = self.manifest["items"][row["doc_id"]]
            if mode == "free":
                tokens = row["generated_token_count"]
                require(row["question"] == item["question"] and
                        row["gold"] == gold_answer(row["answer"]) == item["choices"][item["correct_index"]]
                        and isinstance(row["generation"], str) and row["prediction"] == extract_prediction(row["generation"])
                        and row["correct"] == is_correct(row["prediction"], row["gold"])
                        and type(tokens) is int and 0 < tokens <= p.MAX_NEW_TOKENS
                        and type(row["ended_with_eos"]) is bool
                        and row["truncated"] is (tokens == p.MAX_NEW_TOKENS and not row["ended_with_eos"]),
                        f"Invalid generation for item {row['doc_id']} in {path}")
            else:
                expected = choices_for(item, mode)
                require(row["choices"] == expected["choices"] and row["gold_label"] == expected["correct_label"],
                        f"Wrong MCQ choices for item {row['doc_id']} in {path}")
                if frozen:
                    checks.check_scores(row, "choice_log_likelihoods", path)

        batch = p.DEFAULT_EVAL_BATCH_SIZE if mode == "free" else p.DEFAULT_FORMAT_BATCH_SIZE
        return prefix(path, identity, batch, p.GSM8K_TEST_SIZE, check_row=check)

    def result(self, variant, seed, mode):
        """Resolve reused files exactly as the report does. Never combine two sources."""
        method = p.method_id(variant, seed)
        local = self.root / "results" / checks.result_file(self.key, method, mode)
        source = None
        if mode == "free" and variant in NEW:
            if variant == "alternate":
                self.verify_policy()
            source = checks.matches(self.key, variant, seed, self.selection)
        if (variant in STRUCT and seed == 41) or (mode == "label" and seed in (None, 41)):
            source = method
        archived = checks.BASE / checks.result_file(self.key, source or method, mode)
        if source:
            require(not local.exists(), f"Duplicate local and frozen results: {local}")
            require(self.count(archived, source, mode, frozen=True) == p.GSM8K_TEST_SIZE,
                    f"Missing frozen result: {archived}")
            return archived, True, p.GSM8K_TEST_SIZE
        require(not archived.exists(), f"Unexpected frozen result: {archived}")
        return local, False, self.count(local, method, mode)

    def consumers(self, variant, seed):
        """Return the validated result paths, or None until every consumer is done."""
        if variant == "alternate" and not (self.screens / "policy.json").exists():
            return None
        paths = []
        modes = MODES if variant in checks.QUANTIZED_MCQ else ("free",)
        for mode in modes:
            path, _, count = self.result(variant, seed, mode)
            if count != p.GSM8K_TEST_SIZE:
                return None
            paths.append(path)
        if variant == "alternate":
            paths.append(self.screens / "policy.json")
        return paths
