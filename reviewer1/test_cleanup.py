"""CPU-only lifecycle tests. All deletions are of small synthetic files in a temp directory."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import checks
from checks import p
import preflight
import server
import state_cleanup as sc
from evidence import Evidence


class StateTests(unittest.TestCase):
    key = "qwen05"
    seed = 97

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        for module, name, value in (
            (checks, "OUT", self.root / "reviewer1_runs"),
            (checks, "BASE", self.root / "frozen"),
            (p, "STATE_DIR", self.root / "external"),
            (p, "STATE_METADATA_DIR", self.root / "frozen_meta"),
            (p, "GSM8K_TEST_SIZE", 4),
            (server.r, "SCREEN_DIR", self.root / "reviewer1_runs/screens"),
        ):
            stack.enter_context(patch.object(module, name, value))
        splits = p.make_disjoint_screen_splits(2000)
        for split, seed in zip(splits, p.CALIB_SEEDS):
            split["calibration_seed"] = seed
        model = dict(resolved_revision="a"*40)
        dataset = dict(manifest_sha256="d"*64)
        lock = dict(screen_splits=splits, train_size=2000, dataset_snapshot=dataset,
                    model_snapshots={self.key: model})
        rows = [dict(name=f"model.layers.{i}.{role}", layer=i, short=role, n_params=1 if role in p.QKV_SHORT_NAMES else 10)
                for i in range(8) for role in sorted(p.ELIGIBLE_SHORT_NAMES)]
        sel = dict(model_key=self.key, module_rows=rows, model_snapshot=model, dataset_snapshot=dataset,
                   **p.select_layers_under_budget([dict(layer=i) for i in range(8)], rows))
        items = [dict(doc_id=i, question=f"Question {i}", choices=["5","6","7","8"],
                      correct_index=i, correct_label="ABCD"[i]) for i in range(4)]
        manifest = dict(dataset_snapshot=dataset, items=items, choice_seed=20260831)
        self.ev = Evidence(self.key, lock, sel, manifest)
        self.cleanup = sc.Cleanup(self.ev)

    def write_state(self, variant, seed=97):
        state, metadata = sc.local_files(self.key, seed, variant)
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_bytes(b"synthetic state")
        sel = self.ev.selection
        modules = sel["module_rows"]
        meta = dict(protocol_version=p.PROTOCOL_VERSION, model_key=self.key, variant=variant,
                    calibration_seed=seed, bytes=state.stat().st_size, state_entries=len(modules),
                    model_snapshot=sel["model_snapshot"], dataset_snapshot=sel["dataset_snapshot"])
        if variant == sc.BANK or variant.startswith(sc.SCREEN):
            meta.update(group_size=p.GROUP_SIZE, calibration_samples=p.CALIB_SAMPLES,
                        calibration_length=p.CALIB_LENGTH)
            if variant == sc.BANK:
                meta.update(modules=len(modules), precision_entries=[4,5,6,8],
                            calibration_dataset="wikitext train", hessian_activation_tokens_per_module=4096)
            else:
                i = p.CALIB_SEEDS.index(seed)
                meta.update(screened_layers=self.ev.layers, split_id=i, screen_seed=self.ev.splits[i]["seed"],
                            quantizer="GPTQ-W4")
        else:
            meta.update(parameter_weighted_average_bits=4 if variant=="gptq_w4" else sel["actual_avg_bits"])
            if variant in checks.NEW:
                meta.update(selection_sha256=p.json_sha256(sel),
                            selected_module_names=sorted(checks.allocation(self.key, variant, sel)))
            elif variant in checks.STRUCT:
                meta.update(selected_module_names=sel["w8_module_names"],
                            allocation_details=dict(selected_module_names=sel["w8_module_names"]))
            else:
                meta.update(selected_module_names=None, selected_layers=sorted(sel["selected_layers"]))
        metadata.write_text(json.dumps(meta))
        sc.register_local_state(self.key, seed, variant)
        return state, metadata

    @staticmethod
    def write_lines(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x)+"\n" for x in rows), encoding="utf8")

    def result(self, name, seed=97, mode="free", frozen=False):
        method = p.method_id(name,seed)
        root = checks.BASE if frozen else self.ev.root/"results"
        file = root/checks.result_file(self.key,method,mode)
        identity = self.ev.identity(method,mode,frozen=frozen)
        rows = []
        for item in self.ev.manifest["items"]:
            i = item["doc_id"]
            row = dict(identity, doc_id=i, correct=1)
            if mode=="free":
                gold = item["choices"][i]
                row.update(question=item["question"], answer=f"#### {gold}", gold=gold, prediction=gold,
                           generation=f"Answer: {gold}", generated_token_count=4, ended_with_eos=True, truncated=False)
            else:
                target = checks.choices_for(item,mode)
                row.update(choices=target["choices"], gold_label=target["correct_label"],
                           prediction_label=target["correct_label"])
                row["choice_log_likelihoods" if frozen else "scores"] = [
                    int(j==target["correct_index"]) for j in range(4)]
            rows.append(row)
        self.write_lines(file,rows)
        return file,rows

    def probes(self, i):
        split = self.ev.splits[i]
        common = dict(self.ev.common, model_key=self.key, split_id=i, split_seed=split["seed"],
                      split_indices_sha256=split["indices_sha256"], calibration_seed=split["calibration_seed"],
                      eval_batch_size_per_gpu=4,max_new_tokens=256,quantizer="GPTQ-W4",group_size=128,
                      n=p.SCREEN_N,elapsed_s=1.0)
        rows = [dict(common,type="baseline",accuracy=50.0,correct=128)]
        rows.extend(dict(common,type="layer",layer=j,drop_vs_fp16=100*j/256,
                         correct=128-j,accuracy=100*(128-j)/256) for j in self.ev.layers)
        path = self.ev.screens/f"split_{i}.jsonl"
        self.write_lines(path,rows)
        return path,rows

    def finished_screen(self):
        self.ev.screens.mkdir(parents=True)
        (self.ev.screens/"splits.json").write_text(json.dumps(self.ev.splits))
        for i in range(3):
            self.probes(i)
        (self.ev.screens/"policy.json").write_text(json.dumps(self.ev.derive_policy()))

    def test_screen_resume_and_replay_after_cleanup(self):
        calls = []
        def build(key,i,seed,force):
            self.assertEqual(server.r.require_protocol()["screen_splits"][i],self.ev.splits[i])
            calls.append(i)
            self.write_state(sc.SCREEN+str(i),seed)
        def screen(key,i,*args):
            if i==1 and calls.count(1)==1:
                raise InterruptedError()
            self.probes(i)
        with (patch.object(server.r,"build_screen_bank",side_effect=build),
              patch.object(server.r,"screen_model",side_effect=screen)):
            with self.assertRaises(InterruptedError):
                server.screen(self.ev,self.cleanup)
            self.assertFalse(sc.local_files(self.key,41,sc.SCREEN+"0")[0].exists())
            self.assertTrue(sc.local_files(self.key,97,sc.SCREEN+"1")[0].exists())
            server.screen(self.ev,self.cleanup)
            server.screen(self.ev,self.cleanup)
        self.assertEqual(calls,[0,1,1,2])
        policy = checks.read(self.ev.verify_policy())
        self.assertEqual(policy["selected_layers"],[7])
        self.assertTrue(policy["resumed"])
        self.assertIsNone(policy["wall_s"])
        self.assertEqual(policy["calls"],27)
        ids = [i for split in self.ev.lock["screen_splits"]+policy["splits"] for i in split["indices"]]
        self.assertEqual(len(set(ids)),1536)
        self.assertGreaterEqual(min(ids),5)

    def test_read_only_resume_after_first_split_and_during_second(self):
        self.ev.screens.mkdir(parents=True)
        (self.ev.screens/"splits.json").write_text(json.dumps(self.ev.splits))
        self.probes(0)
        self.write_state(sc.SCREEN+"0", 41)
        self.cleanup.screen(0)
        state, _ = self.write_state(sc.SCREEN+"1", 97)
        path, rows = self.probes(1)
        self.write_lines(path, rows[:3])
        for name in checks.STRUCT:
            self.result(name, 41, frozen=True)
        for name in checks.QUANTIZED_MCQ + ("fp16",):
            self.result(name, None if name == "fp16" else 41, mode="label", frozen=True)
        self.result("fixed")
        mcq, results = self.result("gptq_w4", mode="text")
        self.write_lines(mcq, results[:2])
        def contents():
            return {x: x.read_bytes() for x in self.root.rglob("*") if x.is_file()}
        before = contents()
        with (patch.object(checks, "matches", return_value=None),
              patch.object(server.r, "load_model_tokenizer", side_effect=AssertionError("inference"))):
            progress, totals = preflight.check_resume(self.ev)
            self.assertEqual(progress, [9, 3, 0])
            self.assertEqual(totals, dict(complete=1, partial=1, pending=33, deferred=3,
                                          reused=5, states=1, receipts=1))
            self.assertEqual(contents(), before)
            state.write_bytes(b"X" * state.stat().st_size)
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                preflight.check_resume(self.ev)
            state.write_bytes(before[state])
            self.write_lines(self.ev.screens/"split_0.jsonl", [])
            with self.assertRaisesRegex(ValueError, "Missing evidence"):
                preflight.check_resume(self.ev)

    def test_wait_timeout_does_not_change_the_completed_split_or_receipt(self):
        self.ev.screens.mkdir(parents=True)
        (self.ev.screens/"splits.json").write_text(json.dumps(self.ev.splits))
        path, _ = self.probes(0)
        self.write_state(sc.SCREEN+"0", 41)
        self.cleanup.screen(0)
        receipt = sc.receipt_path(self.key, 41, sc.SCREEN+"0")
        before = path.read_bytes(), receipt.read_bytes()
        with (patch.object(server.r, "build_screen_bank", side_effect=RuntimeError("timeout")) as build,
              patch.object(server.r, "screen_model") as probe):
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                server.screen(self.ev, self.cleanup)
            build.assert_called_once_with(self.key, 1, 97, False)
            probe.assert_not_called()
        self.assertEqual(before, (path.read_bytes(), receipt.read_bytes()))
        self.assertFalse((self.ev.screens/"split_1.jsonl").exists())

    def test_screen_rejects_incomplete_duplicate_stale_or_inconsistent_probe(self):
        self.finished_screen()
        variant = sc.SCREEN+"1"
        state,_ = self.write_state(variant)
        path,rows = self.probes(1)
        self.write_lines(path,rows[:-1])
        self.assertFalse(self.cleanup.screen(1))
        for field,value in [("layer",0),("correct",3),("split_indices_sha256","changed"),
                            ("calibration_seed",41),("elapsed_s",float("nan")),("n",255)]:
            self.write_lines(path,rows[:-1]+[dict(rows[-1],**{field:value})])
            with self.subTest(field=field),self.assertRaises(ValueError):
                self.cleanup.screen(1)
            self.assertTrue(state.exists())
        self.assertFalse(sc.receipt_path(self.key,97,variant).exists())

    def test_free_dry_run_cleanup_and_idempotent_replay(self):
        state,metadata = self.write_state("fixed")
        path,rows = self.result("fixed")
        self.write_lines(path,rows[:2])
        with self.assertRaisesRegex(ValueError, "Partial batch"):
            self.cleanup.variant(97,"fixed")
        self.assertTrue(state.exists())
        self.write_lines(path,rows)
        with patch.object(p,"GSM8K_TEST_SIZE",8):
            self.assertFalse(self.cleanup.variant(97,"fixed"))
            self.assertTrue(state.exists())
        preview = sc.Cleanup(self.ev,dry_run=True)
        preview.variant(97,"fixed")
        size = state.stat().st_size
        self.assertEqual(preview.reclaimed,size)
        receipt = sc.receipt_path(self.key,97,"fixed")
        self.assertTrue(state.exists())
        self.assertFalse(receipt.exists())
        with patch.object(server,"prepare",side_effect=AssertionError("Unnecessary rebuild")):
            server.evaluate(self.ev,"fixed",97,"free",self.cleanup)
            server.evaluate(self.ev,"fixed",97,"free",self.cleanup)
        self.assertFalse(state.exists())
        self.assertTrue(metadata.exists() and path.exists())
        self.assertEqual(self.cleanup.reclaimed,size)
        self.assertEqual(checks.read(receipt)["evidence"][0]["sha256"],sc.sha256(path))
        self.assertEqual(checks.read(receipt)["metadata"]["sha256"],sc.sha256(metadata))

    def test_stale_output_or_state_never_deleted(self):
        state,metadata = self.write_state("uniform")
        path,rows = self.result("uniform")
        for field,value in [("method","wrong"),("doc_id",1),("model_revision","wrong"),
                            ("dataset_manifest_sha256","wrong"),("question","wrong"),("prediction","wrong"),
                            ("correct",0),("truncated",True),("reviewer_policy_sha256","wrong")]:
            self.write_lines(path,[dict(rows[0],**{field:value})]+rows[1:])
            with self.subTest(field=field),self.assertRaises(ValueError):
                self.cleanup.variant(97,"uniform")
            self.assertTrue(state.exists())
        self.write_lines(path,rows)
        data = checks.read(metadata)
        for field,value in [("calibration_seed",41),("bytes",1),("selection_sha256","other"),
                            ("selected_module_names",[]),("parameter_weighted_average_bits",4)]:
            metadata.write_text(json.dumps(dict(data,**{field:value})))
            with self.subTest(field=field),self.assertRaises(ValueError):
                self.cleanup.variant(97,"uniform")
            self.assertTrue(state.exists())

    def test_same_size_state_corruption_is_not_eligible(self):
        state,_ = self.write_state("fixed")
        self.result("fixed")
        state.write_bytes(b"X"*state.stat().st_size)
        for dry_run in (False,True):
            with self.assertRaisesRegex(ValueError,"changed state"):
                sc.Cleanup(self.ev,dry_run=dry_run).variant(97,"fixed")
            self.assertTrue(state.exists())

    def test_broken_screen_policy_never_releases_alternate(self):
        self.finished_screen()
        state,_ = self.write_state("alternate")
        self.result("alternate")
        policy = self.ev.screens / "policy.json"
        data = checks.read(policy)
        data["selected_layers"] = []
        policy.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"Policy differs"):
            self.cleanup.variant(97,"alternate")
        self.assertTrue(state.exists())

    def test_mcq_retained_until_all_modes_including_frozen_label(self):
        state,_ = self.write_state("sg_mmp",41)
        frozen,_ = self.result("sg_mmp",41,"label",frozen=True)
        for mode in ("rotate","text"):
            self.result("sg_mmp",41,mode)
            self.assertFalse(self.cleanup.variant(41,"sg_mmp"))
            self.assertTrue(state.exists())
        path,rows = self.result("sg_mmp",41,"distractors")
        for change in [dict(scores=[float("nan")]*4),dict(manifest_sha256="stale"),
                       dict(choices=["6","5","7","8"]),dict(prediction_label="D")]:
            self.write_lines(path,[dict(rows[0],**change)]+rows[1:])
            with self.assertRaises(ValueError):
                self.cleanup.variant(41,"sg_mmp")
            self.assertTrue(state.exists())
        self.write_lines(path,rows)
        self.cleanup.variant(41,"sg_mmp")
        self.assertFalse(state.exists())
        self.assertTrue(frozen.exists())
        receipt = checks.read(sc.receipt_path(self.key,41,"sg_mmp"))
        self.assertEqual(len(receipt["evidence"]),4)

    def test_bank_waits_for_all_consumers_and_checks_receipt_digests(self):
        self.finished_screen()
        bank,_ = self.write_state(sc.BANK)
        for name in checks.NEW+checks.STRUCT+checks.QUANTIZED_MCQ:
            self.write_state(name)
            for mode in checks.MODES if name in checks.QUANTIZED_MCQ else ["free"]:
                self.result(name,mode=mode)
            self.assertFalse(self.cleanup.bank(97))
            self.assertTrue(bank.exists())
            self.cleanup.variant(97,name)
        first = sc.receipt_path(self.key,97,"fixed")
        original = first.read_text()
        first.write_text(original.replace('"sha256": "', '"sha256": "changed'))
        with self.assertRaises(ValueError):
            self.cleanup.bank(97)
        self.assertTrue(bank.exists())
        first.write_text(original)
        self.assertTrue(self.cleanup.bank(97,require_complete=True))
        self.assertFalse(bank.exists())
        self.cleanup.sweep(97,require_complete=True)

    def test_v4_materializer_and_metadata_survive_one_seed_cycle(self):
        # Real v4 state composition and serialization, with synthetic module choices.
        self.finished_screen()
        bank,meta = sc.local_files(self.key,97,sc.BANK)
        sel = self.ev.selection
        choices = {row["name"]: {"w4": {"method": "gptq_w4"},
                                 "w8": {"method": "w8_perchannel"},
                                 "scores": {"hessian_diag_reconstruction_nmse": i+1}}
                   for i,row in enumerate(sel["module_rows"])}
        r = server.r
        with (patch.object(r,"state_path",lambda *a:server.state_files(*a)[0]),
              patch.object(r,"state_metadata_path",lambda *a:server.state_files(*a)[1]),
              patch.object(r,"require_protocol",return_value=self.ev.lock),
              patch.object(r,"model_provenance",return_value=sel["model_snapshot"]),
              patch.object(r,"dataset_provenance",return_value=sel["dataset_snapshot"]),
              patch.object(r,"selection_for",return_value=sel),
              patch.object(r,"status"),patch.object(r,"configure_determinism"),
              patch.object(r,"ram_builder_slot",return_value=contextlib.nullcontext()),
              patch.object(r,"load_model_tokenizer",return_value=(object(),object())),
              patch.object(r,"frozen_wikitext_calibration",return_value=None),
              patch("ptq.eval.cleanup_gpu"),
              patch("ptq.quant.mixed_precision.quantize_model_precision_bank",return_value=choices) as builder):
            for name in checks.NEW+checks.STRUCT+checks.QUANTIZED_MCQ:
                server.prepare(self.key,97,name,sel)
                sc.register_local_state(self.key,97,name)
                state,metadata = sc.local_files(self.key,97,name)
                self.assertTrue(state.exists())
                for mode in checks.MODES if name in checks.QUANTIZED_MCQ else ["free"]:
                    self.result(name,mode=mode)
                self.assertTrue(self.cleanup.variant(97,name))
                self.assertFalse(state.exists())
                self.assertTrue(metadata.is_file())
                self.assertTrue(bank.exists())
            self.assertTrue(self.cleanup.bank(97,require_complete=True))
            self.assertFalse(bank.exists())
            self.assertTrue(meta.is_file())
            self.cleanup.sweep(97,require_complete=True)
            builder.assert_called_once()

    def test_external_legacy_and_unrelated_files_untouched(self):
        state = p.state_path(self.key,97,"gptq_w4")
        metadata = p.state_metadata_path(self.key,97,"gptq_w4")
        for path in (state,metadata,checks.OUT/"states"/self.key/"97"/"unknown.pt"):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"untouched")
        self.assertEqual(server.state_files(self.key,97,"gptq_w4"),(state,metadata))
        for mode in checks.MODES:
            self.result("gptq_w4",mode=mode)
        self.cleanup.sweep(97)
        self.assertEqual(state.read_bytes(),b"untouched")
        self.assertEqual(metadata.read_bytes(),b"untouched")
        self.assertEqual(path.read_bytes(),b"untouched")
        with self.assertRaises(ValueError):
            sc.local_files(self.key,97,"../unknown")

    def test_hard_link_or_overlapping_legacy_root_refused(self):
        state,_ = self.write_state("fixed")
        self.result("fixed")
        with patch.object(p,"STATE_DIR",checks.OUT/"states"):
            with self.assertRaises(ValueError):
                self.cleanup.variant(97,"fixed")
        try:
            os.link(state,self.root/"other.pt")
        except PermissionError:
            # Some Windows sandboxes forbid creating hardlinks even in the temp directory.
            stat = os.stat_result((state.stat().st_mode,0,0,2,0,0,0,0,0,0))
            original = Path.stat
            with patch.object(Path,"stat",lambda p,*a,**kw: stat if p==state else original(p,*a,**kw)):
                with self.assertRaises(ValueError):
                    self.cleanup.variant(97,"fixed")
            return
        with self.assertRaises(ValueError):
            self.cleanup.variant(97,"fixed")
        self.assertTrue(state.exists())

    def test_failed_receipt_write_and_interrupted_commit(self):
        state,_ = self.write_state("fixed")
        self.result("fixed")
        receipt = sc.receipt_path(self.key,97,"fixed")
        with patch.object(sc,"_write_atomic",side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.cleanup.variant(97,"fixed")
        self.assertTrue(state.exists())
        write = sc._write_atomic
        def interrupt(path,record):
            if record["action"]==sc.DELETED:
                raise InterruptedError()
            write(path,record)
        with patch.object(sc,"_write_atomic",side_effect=interrupt),self.assertRaises(InterruptedError):
            self.cleanup.variant(97,"fixed")
        self.assertFalse(state.exists())
        self.assertEqual(checks.read(receipt)["action"],sc.PENDING)
        self.cleanup.variant(97,"fixed")
        self.assertEqual(checks.read(receipt)["action"],sc.DELETED)

    def test_race_during_receipt_keeps_state(self):
        state,_ = self.write_state("fixed")
        file,_ = self.result("fixed")
        write = sc._write_atomic
        def edit_after_check(path,record):
            write(path,record)
            file.write_text("changed")
        with patch.object(sc,"_write_atomic",side_effect=edit_after_check),self.assertRaises(ValueError):
            self.cleanup.variant(97,"fixed")
        self.assertTrue(state.exists())

    def test_concurrent_cleanup_cannot_acquire_same_lock(self):
        with sc.model_lock(self.key):
            with self.assertRaises(RuntimeError), sc.model_lock(self.key):
                self.fail("Second writer entered")
