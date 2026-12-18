"""End-to-end local test. Requires nginx with auth_request and redis-server."""
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time
import unittest


class Engine(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[]}')

    def do_POST(self):
        self.server.received = (self.headers, self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b"data: first\n\n")
        self.wfile.flush()
        # The test client must see the first event before we finish the response.
        self.server.released = self.server.release.wait(3)
        self.wfile.write(b"data: [DONE]\n\n")


class Gateway(unittest.TestCase):
    def setUp(self):
        self.engine = HTTPServer(("127.0.0.1", 0), Engine)
        self.engine.release = threading.Event()
        threading.Thread(target=self.engine.serve_forever, daemon=True).start()
        self.addCleanup(self.engine.server_close)
        self.addCleanup(self.engine.shutdown)
        self.issuer = secrets.token_hex(32)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        proc = subprocess.Popen([
            sys.executable, str(Path(__file__).with_name("serve.py")),
            "--port", str(self.port), "--engine", str(self.engine.server_port),
            "--ttl", "2"], env=dict(os.environ, RIHNO_ISSUER=self.issuer))
        self.addCleanup(proc.wait, 8)
        self.addCleanup(proc.terminate)
        self.addCleanup(self.engine.release.set)
        for _ in range(100):
            self.assertIsNone(proc.poll())
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                    return
            except ConnectionRefusedError:
                time.sleep(0.05)
        self.fail("gateway startup timed out")

    def request(self, method, path, token="", body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(conn.close)
        headers = {"Cookie": "never-forward", "Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        conn.request(method, path, body, headers)
        return conn.getresponse()

    def issue(self):
        response = self.request("POST", "/session", self.issuer)
        self.assertEqual(response.status, 201)
        return json.load(response)["token"]

    def test_lifecycle_and_streaming(self):
        self.assertEqual(self.request("GET", "/v1/models").status, 401)
        self.assertEqual(self.request("POST", "/session", "wrong").status, 403)
        a, b = self.issue(), self.issue()
        self.assertNotEqual(a, b)
        self.assertEqual(self.request("GET", "/_check", a).status, 404)
        self.assertEqual(self.request("DELETE", "/v1/models", a).status, 405)
        self.assertEqual(self.request("GET", "/v1/models?token=bad", a).status, 400)
        self.assertEqual(self.request("POST", "/v1/chat/completions", "", b"{}").status, 401)
        self.assertFalse(hasattr(self.engine, "received"))
        self.assertEqual(self.request("GET", "/v1/models", self.issuer).status, 401)
        self.assertEqual(self.request("GET", "/session", a).status, 200)
        self.assertEqual(self.request("DELETE", "/session", a).status, 204)
        self.assertEqual(self.request("GET", "/v1/models", a).status, 401)
        self.assertEqual(self.request("GET", "/v1/models", b).status, 200)
        body = b'{"stream":true,"messages":[]}'
        resp = self.request("POST", "/v1/chat/completions", b, body)
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.readline(), b"data: first\n")
        self.engine.release.set()
        self.assertIn(b"[DONE]", resp.read())
        self.assertTrue(self.engine.released, "SSE was buffered")
        headers, received = self.engine.received
        self.assertIsNone(headers.get("Authorization"))
        self.assertIsNone(headers.get("Cookie"))
        self.assertEqual(received, body)
        time.sleep(2.1)
        self.assertEqual(self.request("GET", "/v1/models", b).status, 401)


if __name__ == "__main__":
    unittest.main()
