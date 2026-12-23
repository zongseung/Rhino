import http.client
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import unittest

from serve import Handler, Monitor, ThreadingHTTPServer, active_logs, parse, parse_route, read_samples, vm


def route_line(split, local):
    last = "42 -> local output" if local else "output"
    return (f"ds4: distributed coordinator: complete route ready: local 0:{split} "
            f"-> host:1 Q4 {split+1}:26 -> host:2 Q4 27:30 "
            f"-> host:3 Q4 31:34 -> host:4 Q4 35:{last}\r\n")


class MetricsTest(unittest.TestCase):
    def test_route_change_updates_output_and_history(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(follow_runs=folder, samples=None, live=True)
            m = Monitor(args)
            d = Path(folder) / ("q4-" + "3"*16)
            d.mkdir()
            (d / "a.log").write_text("t=1s\n")
            (d / "control.log").write_text(route_line(16, False))
            m.record(active_logs(args), parse("0, 900, 2"))
            old = m.snapshot()
            self.assertEqual(old["route"]["output"], "B")
            self.assertEqual(old["route"]["layers"]["gpu1"], [17,26])
            self.assertEqual(old["route"]["layers"]["B"], [35,42])
            self.assertIn("gpu0", old["last"])
            (d / "control.log").write_text(route_line(16, False) + route_line(19, True))
            m.record(active_logs(args), parse("1, 800, 3"))
            new = m.snapshot()
            self.assertEqual(new["route"]["output"], "gpu0")
            self.assertEqual(new["route"]["layers"]["gpu0"], [0,19])
            self.assertEqual(new["route"]["layers"]["gpu1"], [20,26])
            self.assertNotIn("host:", json.dumps(new))
            self.assertNotIn("gpu0", new["history"])
            self.assertIn("gpu1", new["last"])
            m.record(None, {})
            self.assertIsNone(m.snapshot()["route"])

    def test_reject_inconsistent_routes(self):
        line = route_line(19, True)
        for bad in [line.replace("20:26", "19:26"), line.replace("35:42", "35:output"),
                    line.replace(" -> local output", ""), line.replace("35:42", "35:41")]:
            self.assertIsNone(parse_route(bad))

    def test_follow_complete_live_route(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(follow_runs=folder)
            old = Path(folder) / ("q4-" + "1"*16)
            new = Path(folder) / ("q4-" + "2"*16)
            for d in (old, new):
                d.mkdir()
                (d / "a.log").write_text("t=1s\n")
            self.assertIsNone(active_logs(args))
            (old / "control.log").write_text("complete route ready")
            self.assertEqual(active_logs(args).local_log, str(old / "a.log"))
            (old / "a.log").write_text("stopped peak_swap_growth_mib=0")
            self.assertIsNone(active_logs(args))
            (new / "control.log").write_text("complete route ready")
            selected = active_logs(args)
            self.assertEqual(selected.worker_log, f"Documents/ds4q2/{new.name}/metal.log")
            self.assertEqual(selected.gpu_log, f"/mnt/d/DS4/{new.name}/mixed-coord.log")
            self.assertFalse(hasattr(args, "worker_log"))

    def test_numeric_allowlist(self):
        result = parse("""prompt secret
0, 9001, 16311, 0
1, 9321, 99
C t=11s Stats { pressure: 1, swap: 0, reclaim_est: 6144 } rss_mib=121
prefill chunk 41/60 (68%) chunk=1 t/s avg=1.2 t/s
""")
        self.assertEqual(result["gpu0"], dict(total=16311, used=9001, util=0))
        self.assertEqual(result["gpu1"]["total"], 16384)
        self.assertEqual(result["C"]["used"], 10240)
        self.assertEqual(result["prefill"]["done"], 41)
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("B", result)

    def test_invalid(self):
        self.assertEqual(parse("1, 123, 12, 1\nprefill chunk 1/0 avg=... t/s"), {})
        with self.assertRaises(ValueError):
            vm("invalid\n0\n1")

    def test_vm(self):
        sample = vm("""17179869184
1
total = 0.00M used = 0.00M free = 0.00M
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 65536.
File-backed pages: 65536.""")
        self.assertEqual(sample["used"], 14336)
        self.assertEqual(sample["swap"], 0)
        self.assertIsNone(sample["rss"])

    def test_vm_without_sysctl(self):
        sample = vm("page size of 16384 bytes\nPages free: 65536.\nFile-backed pages: 65536.", 16384)
        self.assertEqual(sample["used"], 14336)
        self.assertIsNone(sample["pressure"])
        self.assertIsNone(sample["swap"])

    def test_archive_and_live(self):
        stamp = int(time.time()) - 30
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "sample"
            date = datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            log.write_text(date+"\n0, 1024, 10\n1, 512, 0\nprefill chunk 5/10 x avg=2 t/s\n")
            self.assertEqual(len(read_samples(log)), 1)
            m = Monitor(SimpleNamespace(samples=log, live=True))
            m.rows.append((stamp+29, parse("0, 900, 2\nprefill chunk 5/10 x avg=2 t/s")))
            state = m.snapshot()
            self.assertEqual(state["last"]["gpu1"]["at"], stamp)
            self.assertEqual(state["last"]["prefill"]["at"], stamp)
            self.assertEqual(state["last"]["gpu0"]["used"], 900)
            self.assertEqual(len(state["history"]["gpu0"]), 2)

    def test_http(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.monitor = Monitor(SimpleNamespace(samples=None, live=True))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for path, headers, expected in [
                    ("/", {}, 200), ("/api/metrics", {}, 200), ("/app.js", {}, 200),
                    ("/../serve.py", {}, 404), ("/api/metrics", {"Host":"outside.invalid"}, 403)
                ]:
                    c = http.client.HTTPConnection(*server.server_address, timeout=3)
                    c.request("GET", path, headers=headers)
                    r = c.getresponse()
                    self.assertEqual(r.status, expected)
                    if path == "/api/metrics" and expected == 200:
                        self.assertEqual(json.load(r)["last"], {})
                    c.close()
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
