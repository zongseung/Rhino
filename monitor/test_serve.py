import http.client
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import unittest

from serve import Handler, Monitor, ThreadingHTTPServer, parse, read_samples, vm


class MetricsTest(unittest.TestCase):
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
