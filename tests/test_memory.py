import ctypes
import sys
import unittest
from unittest.mock import Mock, patch

from core.guard import Budget, Guard, MemoryLimit, inspect
from core.pipeline import Settings
from core.series import run_series
from whisper_server import hardware


class MemoryTest(unittest.TestCase):
    @patch.dict(sys.modules, {"psutil": None})
    @patch.object(sys, "platform", "win32")
    @patch.object(ctypes, "windll", create=True)
    def test_windows_native_fallback(self, win):
        def query(pointer):
            status = pointer._obj
            self.assertEqual(status.length, 64)
            status.avail_phys = 6200 << 20
            status.total_phys = 16384 << 20
            return 1

        win.kernel32.GlobalMemoryStatusEx.side_effect = query
        self.assertEqual(hardware.physical_memory(), (6200, 16384))
        win.kernel32.GlobalMemoryStatusEx.side_effect = lambda _: 0
        self.assertEqual(hardware.physical_memory(), (None, None))

    @patch("core.guard.snapshot")
    def test_snapshot_and_reserve(self, probe):
        probe.return_value = {"ram": None, "gpus": []}
        with self.assertRaisesRegex(MemoryLimit, "無法讀取"):
            Guard(Budget(), "", "").whisper_device("small", False)
        probe.return_value = {
            "ram": 6200,
            "total": 16384,
            "gpus": [{"index": 0, "free": 7567, "total": 8192}],
        }
        self.assertIn("8704", inspect("", "", 8192))
        self.assertEqual(Guard(Budget(), "", "").whisper_device("medium", True), "cuda")

    @patch("core.series.Pipeline")
    @patch("core.series.memory", return_value=6000)
    def test_batch_preflight(self, ram, pipeline):
        lines = "\n".join(f"https://example.org/{i}" for i in range(7))
        settings = Settings(budget=Budget(ram=8192))
        events = list(run_series(lines, "medium", "", settings, "", True, "test", Mock(), Mock()))
        self.assertEqual(len(events), 1)
        self.assertIn("8704", events[0][0])
        pipeline.assert_not_called()
