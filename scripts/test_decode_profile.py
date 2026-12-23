"""Deterministic five-stage telemetry fixture."""
from pathlib import Path
import runpy
import unittest

profile = runpy.run_path(str(Path(__file__).with_name("decode-profile.py")))["profile"]


def token(pos):
    layers = ["35:42", "31:34", "27:30", "17:26"]
    hops = [f"telemetry: request={pos} hop={i} layers={layer} route={3-i} pos={pos} "
            "tokens=1 eval=30ms downstream_wait=150ms forward_send=1ms"
            for i,layer in enumerate(layers)]
    return hops + [f"span request={pos} pos={pos} layers=0:16 local=75ms remote=125ms total=200ms hidden=0.06MiB rc=0"]


class TestDecodeProfile(unittest.TestCase):
    def setUp(self):
        self.lines = token(1) + token(2) + ["gen=1 decoding chunk=5 t/s 0.2s"] + token(3) + [
            "gen=2 decoding chunk=5 t/s 0.4s", "chat ctx=0..2:2 gen=2 finish=stop 4.0s"]

    def test_exclude_prefill_and_overlapping_wait(self):
        r = profile(self.lines)["overall"]
        self.assertEqual(r["spans"], 2)
        self.assertEqual(r["mean_ms"]["residual"], 5)
        self.assertEqual(r["tokens_s"], 5)

    def test_lost_worker(self):
        del self.lines[6]
        with self.assertRaisesRegex(ValueError, "incomplete worker"):
            profile(self.lines)

    def test_local_output(self):
        lines = []
        for s in self.lines:
            if s.startswith("span"):
                req = s.split()[1]
                lines.append(f"remote {req} output_head=3.0ms total=125.0ms rc=0")
            lines.append(s)
        stats = profile(lines)
        self.assertEqual(stats["output"], "GPU0")
        self.assertEqual(stats["overall"]["mean_ms"]["GPU0"], 78)
        self.assertEqual(stats["overall"]["mean_ms"]["residual"], 2)

    def test_local_output_without_timing(self):
        route = "complete route ready: local 0:19 -> worker Q4 35:42 -> local output"
        with self.assertRaisesRegex(ValueError, "timing missing"):
            profile([route] + self.lines)

    def test_duplicate_output_timing(self):
        event = "remote request=1 output_head=3.0ms total=125.0ms rc=0"
        with self.assertRaisesRegex(ValueError, "duplicate output"):
            profile([event, event] + self.lines)

    def test_missing_end(self):
        with self.assertRaisesRegex(ValueError, "unfinished"):
            profile(self.lines[:-1])


if __name__ == "__main__":
    unittest.main()
