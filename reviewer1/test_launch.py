"""The launcher never starts a real process in these tests."""
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from checks import p
import launch


class LaunchTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.preflight = stack.enter_context(patch("preflight.verify"))
        self.run_child = stack.enter_context(patch.object(subprocess, "run"))
        self.pending = stack.enter_context(patch.object(launch, "pending", return_value=[]))

    def test_preview_is_read_only(self):
        launch.run(["qwen05"], False)
        self.run_child.assert_not_called()
        self.preflight.assert_not_called()

    def test_preserve_previous_states_and_pending_receipts_by_seed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(launch, "OUT", Path(tmp)):
            old = launch.OUT / "states/gemma2/97/screen_gptq_w4_split1.pt"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"existing")
            pending = launch.OUT / "lifecycle_receipts/gemma2/193/fixed.json"
            pending.parent.mkdir(parents=True)
            pending.write_text('{"action": "verified_pending_unlink"}')
            def plan(key, stage, seeds):
                return [["generate", key, "--seed", str(seeds[0]), "--variant", "fixed"]] if stage == "allocation" else []
            self.pending.side_effect = plan
            launch.run(["gemma2"], True, preserve_existing=True)
            steps = [x.args[0][3:] for x in self.run_child.call_args_list]
            self.assertEqual(steps[0], ["screen", "gemma2", "--keep-states"])
            for cmd in steps[1:]:
                kept = cmd[cmd.index("--seed")+1] in {"97", "193"}
                flag = "--dry-run" if cmd[0] == "cleanup" else "--keep-states"
                self.assertEqual(flag in cmd, kept)
            self.assertEqual(old.read_bytes(), b"existing")
            self.assertEqual(pending.read_text(), '{"action": "verified_pending_unlink"}')

    def test_plan_after_screen_and_verify_before_next_seed(self):
        events = []
        def run(cmd,check):
            self.assertTrue(check)
            events.append(cmd[3:])
        def plan(key,stage,seeds):
            events.append(["plan",stage,str(seeds[0])])
            return []
        self.run_child.side_effect = run
        self.pending.side_effect = plan
        launch.run(["smollm"],True)
        self.preflight.assert_called_once_with(local=True)
        self.assertEqual(events[0],["screen","smollm"])
        last = 0
        for seed in p.CALIB_SEEDS:
            end = events.index(["cleanup","smollm","--seed",str(seed),"--require-complete"])
            self.assertLess(last,events.index(["plan","allocation",str(seed)]))
            self.assertLess(events.index(["plan","mcq",str(seed)]),end)
            last = end

    def test_failed_screen_prevents_jobs(self):
        self.run_child.side_effect = subprocess.CalledProcessError(17,"screen")
        with self.assertRaises(subprocess.CalledProcessError):
            launch.run(["qwen05","gemma2"],True)
        self.pending.assert_not_called()
        self.run_child.assert_called_once()

    def test_preflight_failure_prevents_any_child(self):
        self.preflight.side_effect = ValueError("bad snapshot")
        with self.assertRaises(ValueError):
            launch.run(["gemma2"], True)
        self.run_child.assert_not_called()
