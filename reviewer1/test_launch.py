"""The launcher never starts a real process in these tests."""
import contextlib
import io
import subprocess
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
