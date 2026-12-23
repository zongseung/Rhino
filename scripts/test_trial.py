"""Deterministic checks for the private Strata trial-worker protocol."""
from io import BytesIO
from pathlib import Path
import runpy
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

driver = runpy.run_path(str(Path(__file__).with_name("compare-stages.py")))
prefix = driver["accepted_prefix"]


class Trial(unittest.TestCase):
    def test_prune_every_descendant(self):
        self.assertEqual(prefix([3, 4, 5], [4, 5, 6]), 3)
        self.assertEqual(prefix([3, 4, 5], [8, 5, 6]), 1)
        self.assertEqual(prefix([3, 4, 5], [4, 7, 6]), 2)

    def test_eos_and_missing_rows(self):
        self.assertEqual(prefix([3, 1, 5], [1, 5, 6]), 2)
        self.assertEqual(prefix([1, 2], [2, 3]), 1)
        with self.assertRaises(ValueError):
            prefix([3, 4], [4])

    def test_partial_ack_never_publishes(self):
        count = 4
        tensor = bytes(driver["HIDDEN"] * count)
        scores = bytes(driver["VOCAB"] * count * 4)
        replies = [tensor + struct.pack("<II", 1, count),
                   tensor + scores + struct.pack("<II", 1, count - 1)]
        workers = [SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(b)) for b in replies]
        with TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "commit mismatch"):
                driver["trial_run"](workers, Path(d))
            self.assertFalse(list(Path(d).iterdir()))


if __name__ == "__main__":
    unittest.main()
