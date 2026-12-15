"""CPU-only checks for the revision_full queue. No experiment commands."""
from contextlib import ExitStack
import errno
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.revision_full import protocol, run


class QueueTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.elapsed = 0
        self.calls = []
        self.events = []
        self.locked = False
        self.busy = False
        self.lock = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, LOCK_UN=4, flock=self.flock)
        stack.enter_context(patch.dict(sys.modules, {"fcntl": self.lock}))
        stack.enter_context(patch.multiple(
            run, OUT=self.root, MAX_CONCURRENT_RAM_BUILDERS=1, MIN_AVAILABLE_RAM_GIB=24,
            RAM_BUILDER_WAIT_POLL_SECONDS=30, RAM_BUILDER_WAIT_TIMEOUT_SECONDS=65,
            supports_posix_file_lock=lambda: True, _release_host_memory=lambda: None,
            time=SimpleNamespace(monotonic=lambda: self.elapsed, sleep=self.sleep),
            status=lambda event, **data: self.events.append((event, data)),
        ))
        self.available = stack.enter_context(patch.object(run, "system_available_ram_gib", return_value=24))

    def flock(self, fd, mode):
        if mode == self.lock.LOCK_UN:
            self.assertTrue(self.locked)
            self.calls.append("unlock")
            self.locked = False
            return
        self.assertEqual(mode, self.lock.LOCK_EX | self.lock.LOCK_NB)
        self.assertFalse(self.locked)
        self.calls.append("try")
        if self.busy:
            raise BlockingIOError(errno.EAGAIN, "busy")
        self.locked = True

    def sleep(self, seconds):
        self.assertFalse(self.locked, "must never sleep with the builder lock")
        self.calls.append(seconds)
        self.elapsed += seconds

    def build(self):
        with run.ram_builder_slot("build-screen-bank", "gemma2", 97):
            self.assertTrue(self.locked)
            self.calls.append("build")
            self.elapsed += 7200  # The deadline applies only to queueing.
        self.assertFalse(self.locked)

    def test_wait_before_acquiring_and_recheck_after_acquiring(self):
        self.available.side_effect = [18.8, 26.9, 23.99, 24, 24, 25]
        self.build()
        self.assertEqual(self.calls, [30, "try", "unlock", 30, "try", "build", "unlock"])
        self.assertEqual([name for name, _ in self.events], [
            "ram_builder_wait", "ram_builder_memory_wait", "ram_builder_memory_wait",
            "ram_builder_acquired", "ram_builder_released",
        ])
        self.assertEqual(self.events[2][1]["reason"], "memory_recheck")
        self.assertEqual(self.events[3][1]["waited_seconds"], 60)

    def test_memory_timeout_does_not_touch_lock(self):
        self.available.return_value = 23
        with self.assertRaisesRegex(RuntimeError, "after waiting 65"):
            self.build()
        self.assertEqual(self.calls, [30, 30, 5])
        event, info = self.events[-1]
        self.assertEqual(event, "ram_builder_timeout")
        self.assertEqual(info["required_ram_gib"], 24)
        self.assertEqual(info["available_ram_gib"], 23)
        self.assertEqual(info["model"], "gemma2")
        self.assertEqual(info["calib_seed"], 97)
        self.assertEqual(info["pid"], os.getpid())

    def test_lock_contention_and_ram_share_one_deadline(self):
        self.busy = True
        self.available.side_effect = [21, 24, 27, 29]
        with patch.object(run, "_lock_owner", return_value=1234):
            with self.assertRaisesRegex(RuntimeError, "lock owner=1234"):
                self.build()
        self.assertEqual(self.calls, [30, "try", 30, "try", 5])
        self.assertEqual(self.events[-2][0], "ram_builder_lock_wait")
        self.assertEqual(self.events[-1][1]["reason"], "lock")
        self.assertEqual(self.elapsed, 65)

    def test_lock_retry_can_succeed(self):
        def read():
            self.busy = self.elapsed < 30
            return 30
        self.available.side_effect = read
        self.build()
        self.assertEqual(self.calls, ["try", 30, "try", "build", "unlock"])

    def test_missing_memavailable_never_admits_a_builder(self):
        self.available.return_value = None
        with self.assertRaisesRegex(RuntimeError, "mem_available_unknown"):
            self.build()
        self.assertEqual(self.calls, [30, 30, 5])

    def test_deadline_during_recheck_releases_without_building(self):
        def read():
            if self.locked:
                self.elapsed = 65
            return 25
        self.available.side_effect = read
        with self.assertRaisesRegex(RuntimeError, "memory_recheck"):
            self.build()
        self.assertEqual(self.calls, ["try", "unlock"])

    def test_lock_released_on_interrupted_build_and_failed_recheck(self):
        with self.assertRaises(KeyboardInterrupt):
            with run.ram_builder_slot("build-bank", "qwen15", 41):
                raise KeyboardInterrupt
        self.available.side_effect = [30, OSError("read error")]
        with self.assertRaisesRegex(OSError, "read error"):
            self.build()
        self.assertEqual(self.calls, ["try", "unlock", "try", "unlock"])
        self.assertFalse(self.locked)

    def test_invalid_file_lock_is_not_a_contention_retry(self):
        with patch.object(self.lock, "flock", side_effect=OSError(errno.EBADF, "bad fd")):
            with self.assertRaisesRegex(OSError, "bad fd"):
                self.build()
        self.assertEqual(self.elapsed, 0)

    def test_concurrent_mode_still_enforces_memory_floor(self):
        self.available.side_effect = [23, 24, 24, 25]
        with patch.object(run, "MAX_CONCURRENT_RAM_BUILDERS", 2):
            with run.ram_builder_slot("build-bank", "qwen15", 41):
                self.assertFalse(self.locked)
        self.assertEqual(self.calls, [30])
        self.assertFalse((self.root / "ram_builder.lock").exists())


class ConfigurationTests(unittest.TestCase):
    def config(self, **variables):
        env = {"REVISION_FULL_" + name: value for name, value in variables.items()}
        with patch.dict(os.environ, env, clear=True):
            return runpy.run_path(protocol.__file__)

    def test_legacy_zero_is_bounded_and_positive_override_is_used(self):
        for env in ({}, {"RAM_BUILDER_WAIT_TIMEOUT_SECONDS": "0"}):
            self.assertEqual(self.config(**env)["RAM_BUILDER_WAIT_TIMEOUT_SECONDS"], 3600)
        settings = self.config(RAM_BUILDER_WAIT_TIMEOUT_SECONDS="123.5")
        self.assertEqual(settings["RAM_BUILDER_WAIT_TIMEOUT_SECONDS"], 123.5)
        self.assertEqual(settings["MIN_AVAILABLE_RAM_GIB"], 24)

    def test_invalid_settings_cannot_bypass_queue(self):
        for variable, values in {
            "MIN_AVAILABLE_RAM_GIB": ("23.999", "nan", "inf"),
            "RAM_BUILDER_WAIT_TIMEOUT_SECONDS": ("-1", "nan", "inf"),
            "RAM_BUILDER_WAIT_POLL_SECONDS": ("0", "-1", "nan", "inf"),
        }.items():
            for value in values:
                with self.subTest(variable=variable, value=value), self.assertRaises(ValueError):
                    self.config(**{variable: value})

    def test_swap_and_memfree_are_not_memavailable(self):
        with patch.object(Path, "read_text", return_value="MemFree: 99999999 kB\nSwapFree: 9000000 kB"):
            self.assertIsNone(run.system_available_ram_gib())
        with patch.object(Path, "read_text", return_value="MemAvailable: 25165824 kB"):
            self.assertEqual(run.system_available_ram_gib(), 24)

    def test_idle_allocator_release_is_optional(self):
        import ctypes
        pool = Mock()
        libc = SimpleNamespace(gnu_get_libc_version=Mock(), malloc_trim=Mock())
        arrow = SimpleNamespace(default_memory_pool=lambda: pool)
        with (patch.object(run.sys, "platform", "linux"),
              patch.dict(sys.modules, {"pyarrow": arrow}),
              patch.object(ctypes, "CDLL", return_value=libc) as load,
              patch.object(run.gc, "collect") as collect):
            run._release_host_memory()
            collect.assert_called_once()
            pool.release_unused.assert_called_once()
            libc.malloc_trim.assert_called_once_with(0)
            load.return_value = SimpleNamespace()
            pool.release_unused.side_effect = NotImplementedError()
            run._release_host_memory()
            load.side_effect = OSError("no libc")
            run._release_host_memory()
            self.assertEqual(collect.call_count, 3)

    def test_linux_owner_is_identified_by_device_and_inode(self):
        from io import StringIO
        locks = ("1: FLOCK ADVISORY WRITE 4001 08:0b:53 0 EOF\n"
                 "2: POSIX ADVISORY WRITE 4002 08:0a:53 0 EOF\n"
                 "3: FLOCK ADVISORY WRITE 4003 08:0a:53 0 EOF\n")
        with (patch.object(run.sys, "platform", "linux"),
              patch.object(os, "fstat", return_value=SimpleNamespace(st_dev=99, st_ino=53)),
              patch.object(os, "major", return_value=8, create=True),
              patch.object(os, "minor", return_value=10, create=True),
              patch("builtins.open", return_value=StringIO(locks))):
            self.assertEqual(run._lock_owner(Mock()), 4003)


@unittest.skipUnless(os.name == "posix", "Linux server fcntl integration")
class ProcessLockTests(unittest.TestCase):
    def test_other_process_can_lock_during_memory_wait_but_not_build(self):
        probe = """
import fcntl, sys
with open(sys.argv[1], "a+b") as file:
    try:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(7)
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ram_builder.lock"
            def probe_lock():
                return subprocess.run([sys.executable, "-c", probe, str(path)], timeout=10).returncode
            # Keep subprocess.wait's real sleep untouched on POSIX.
            wait = Mock(side_effect=lambda _delay: self.assertEqual(probe_lock(), 0))
            with (
                patch.multiple(run, OUT=Path(folder), MAX_CONCURRENT_RAM_BUILDERS=1,
                               MIN_AVAILABLE_RAM_GIB=24, RAM_BUILDER_WAIT_TIMEOUT_SECONDS=60),
                patch.object(run, "system_available_ram_gib", side_effect=[20, 26, 23, 26, 25, 27]),
                patch.object(run, "time", SimpleNamespace(monotonic=time.monotonic, sleep=wait)),
                patch.object(run, "status"),
            ):
                with run.ram_builder_slot("build-bank", "gemma2", 97):
                    self.assertEqual(probe_lock(), 7)
                self.assertEqual(wait.call_count, 2)
                self.assertEqual(probe_lock(), 0)


if __name__ == "__main__":
    unittest.main()
