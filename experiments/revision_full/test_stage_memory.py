"""Local CPU objects only. Exercise the actual stage boundaries and mmap lifetime."""
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import torch

from experiments.revision_full import lifecycle, protocol, run


class Tokenizer:
    pass


class StageTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.refs = []
        self.events = []
        self.probes = []
        self.split = dict(seed=20260831, split_id=0, calibration_seed=41,
                          indices=list(range(5, 261)), indices_sha256="split")
        lock = dict(screen_splits=[self.split], execution=dict(eval_batch_size_per_gpu=4))
        stack.enter_context(patch.multiple(
            protocol, STATE_DIR=self.root/"states", STATE_METADATA_DIR=self.root/"metadata"))
        stack.enter_context(patch.object(lifecycle, "RECEIPT_DIR", self.root/"receipts"))
        stack.enter_context(patch.multiple(
            run, OUT=self.root, SCREEN_DIR=self.root/"screens",
            require_protocol=lambda: lock, configure_determinism=lambda seed: None,
            dataset_provenance=lambda: {"manifest_sha256": "data"},
            model_provenance=lambda key: {"resolved_revision": "model"},
            ram_builder_slot=lambda *args: nullcontext(),
            status=lambda name, **kw: self.events.append(name),
            load_model_tokenizer=self.load, frozen_wikitext_calibration=self.calibration,
            module_rows=lambda model: [{"layer": 0}, {"layer": 1}],
            transformer_layers=lambda model: [(i, [(str(i), m)]) for i, m in enumerate(model)],
            _train_rows=lambda: list(range(300)), _eval_loaded_model=self.evaluate,
        ))
        stack.enter_context(patch("ptq.quant.gptq.quantize_model_gptq", self.quantize))
        stack.enter_context(patch("ptq.quant.mixed_precision.quantize_model_precision_bank",
                                  self.quantize))
        self.path = run.screen_file("gemma2", 0)

    def track(self, obj):
        self.refs.append(weakref.ref(obj))
        return obj

    def load(self, key):
        model = self.track(torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(2)]))
        for layer in model:
            self.track(layer).weight.data.fill_(1)
        tok = self.track(Tokenizer())
        tok.cycle = tok  # GC, not just reference counting, must collect this.
        return model, tok

    def calibration(self, tokenizer, seed):
        self.assertEqual(seed, 41)
        return self.track(torch.zeros(2, 2))

    def quantize(self, model, calibration, **kw):
        self.assertIn(kw, [dict(bits=4, group_size=128),
                           dict(bits_w4=4, group_size=128, uniform_bits=(5, 6), max_calib_tokens=4096)])
        return {str(i): dict(w_q=self.track(torch.zeros(2, 2, dtype=torch.int8)),
                             scale=torch.ones(2, 1), zero=torch.zeros(2, 1)) for i in range(2)}

    def evaluate(self, key, model, tokenizer, examples, batch, tokens, demos):
        self.assertEqual((batch, tokens), (4, 256))
        self.assertEqual(examples, self.split["indices"])
        self.assertEqual(demos, list(range(5)))
        weights = [m.weight[0, 0].item() for m in model]
        self.probes.append(weights)
        return dict(n=256, correct=128, accuracy=50.0, elapsed_s=1.0)

    def assert_released(self):
        self.assertEqual([type(ref()).__name__ for ref in self.refs if ref() is not None], [])

    def test_both_builders_release_references_on_save_and_on_failure(self):
        run.build_screen_bank("gemma2", 0, 41, False)
        self.assert_released()
        run.build_bank("gemma2", 41, False, require_output=True)
        self.assert_released()
        def fail(*args):
            raise OSError("disk full")
        with patch.object(run, "save_torch_atomic", fail):
            try:
                run._write_bank_tensors("gemma2", 41, self.root/"failed.pt", screen=True)
            except OSError as exc:
                self.assertEqual(str(exc), "disk full")
                self.assert_released()  # Even with a live exception traceback.
            else:
                self.fail("save error suppressed")

    def test_partial_screen_then_replay_does_not_reload_or_rewrite(self):
        state = run.build_screen_bank("gemma2", 0, 41, False)
        load = torch.load
        def tracked_load(*args, **kwargs):
            values = load(*args, **kwargs)
            self.track(values["1"]["w_q"])
            return values
        def interrupted(*args):
            if len(self.probes) == 2:
                raise InterruptedError("probe")
            return self.evaluate(*args)
        with patch.object(run, "_eval_loaded_model", interrupted), patch.object(torch, "load", tracked_load):
            with self.assertRaisesRegex(InterruptedError, "probe"):
                run.screen_model("gemma2", 0, 4, 256, False)
        self.assert_released()
        prefix = self.path.read_bytes()
        self.assertEqual(len(prefix.splitlines()), 2)
        with patch.object(torch, "load", tracked_load):
            run.screen_model("gemma2", 0, 4, 256, False)
        self.assert_released()
        self.assertTrue(self.path.read_bytes().startswith(prefix))
        self.assertEqual(self.probes, [[1, 1], [0, 1], [1, 0]])
        self.assertTrue(state.is_file())
        with patch.object(lifecycle, "SCREEN_DIR", self.root/"screens"):
            lifecycle.cleanup_screen_state_artifact("gemma2", 0, 41)
        self.assertFalse(state.exists())
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with patch.object(run, "ram_builder_slot", side_effect=AssertionError("rebuild")), \
             patch.object(run, "load_model_tokenizer", side_effect=AssertionError("reload")):
            run.build_screen_bank("gemma2", 0, 41, False)
            run.screen_model("gemma2", 0, 4, 256, False)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.assertEqual(self.events[-2:], ["screen_bank_not_needed", "screen_already_complete"])
        rows = run.read_jsonl(self.path)
        rows[-1]["elapsed_s"] = 42
        self.path.write_text("".join(json.dumps(row)+"\n" for row in rows))
        with self.assertRaisesRegex(RuntimeError, "receipt"):
            run.build_screen_bank("gemma2", 0, 41, False)
        self.assertFalse(state.exists())

    def test_weights_restored_on_probe_failure(self):
        model, tok = self.load("gemma2")
        state = self.quantize(model, self.calibration(tok, 41), bits=4, group_size=128)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with run._screen_layer_weights([("0", model[0])], state):
                self.assertTrue(torch.all(model[0].weight == 0))
                raise RuntimeError("interrupted")
        self.assertTrue(torch.all(model[0].weight == 1))

    def test_incomplete_line_or_missing_locked_screen_cannot_be_overwritten(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b'{"type": "baseline"}')
        with self.assertRaisesRegex(RuntimeError, "Incomplete screen line"):
            run.build_screen_bank("gemma2", 0, 41, False)
        self.assertEqual(self.path.read_bytes(), b'{"type": "baseline"}')
        self.path.unlink()
        run.write_json(self.root/"selections/gemma2.json", {"screen_file_sha256": {"0": "frozen"}})
        with self.assertRaisesRegex(RuntimeError, "locked selection"):
            run.build_screen_bank("gemma2", 0, 41, False)
        self.assertEqual(self.refs, [])
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
