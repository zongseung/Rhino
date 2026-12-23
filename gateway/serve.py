"""Local NGINX gateway with an ephemeral, private Redis instance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import redis


class Sessions(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(2)

    def log_message(self, *args):
        pass  # Never log request data or session tokens.

    def reply(self, status, **payload):
        body = json.dumps(payload).encode() if payload else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def dispatch(self):
        path = self.path.partition("?")[0]
        if path not in ("/session", "/check"):
            return self.reply(404)
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not auth[0].startswith("Bearer "):
            return self.reply(401)
        value = auth[0][7:]
        db = self.server.db
        try:
            if self.command == "POST" and path == "/session":
                if not secrets.compare_digest(value.encode(), self.server.issuer):
                    return self.reply(403)
                token = secrets.token_urlsafe(32)
                if not db.set(session_key(token), "1", nx=True, ex=self.server.ttl):
                    return self.reply(503)
                return self.reply(201, token=token, expires_in=self.server.ttl)
            if not re.fullmatch(r"[A-Za-z0-9_-]{43}", value):
                return self.reply(401)
            key = session_key(value)
            if self.command == "DELETE" and path == "/session":
                return self.reply(204 if db.delete(key) else 401)
            if self.command != "GET":
                return self.reply(405)
            remaining = db.ttl(key)
            if remaining < 0:
                return self.reply(401)
            if path == "/check":
                return self.reply(204)
            return self.reply(200, expires_in=remaining)
        except redis.RedisError:
            return self.reply(503)

    do_GET = do_POST = do_DELETE = dispatch


def session_key(token):
    return "rhino:v1:" + hashlib.sha256(token.encode()).hexdigest()


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def serve(args, issuer):
    with tempfile.TemporaryDirectory(prefix="rhino-") as folder, \
            HTTPServer(("127.0.0.1", 0), Sessions) as http:
        socket = str(Path(folder) / "redis.sock")
        http.issuer, http.ttl, http.timeout = issuer, args.ttl, 0.25
        http.db = redis.Redis(unix_socket_path=socket, socket_timeout=1,
                              socket_connect_timeout=1)
        config = Path(__file__).with_name("nginx.conf.in").read_text()
        for k, v in (("AUTH", http.server_port), ("PORT", args.port), ("ENGINE", args.engine)):
            config = config.replace("@" + k + "@", str(v))
        Path(folder, "nginx.conf").write_text(config)
        proxy = store = None
        try:
            store = subprocess.Popen([
                "redis-server", "--port", "0", "--unixsocket", socket,
                "--unixsocketperm", "600", "--save", "", "--appendonly", "no",
                "--maxmemory", "32mb", "--maxmemory-policy", "noeviction",
                "--loglevel", "warning"], cwd=folder)
            for _ in range(100):
                if store.poll() is not None:
                    raise RuntimeError("Redis exited during startup")
                if Path(socket).exists() and http.db.ping():
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("Redis startup timed out")
            cmd = ["nginx", "-p", folder + "/", "-c", "nginx.conf"]
            subprocess.run(cmd + ["-t"], check=True)
            proxy = subprocess.Popen(cmd)
            while proxy.poll() is None and store.poll() is None:
                http.handle_request()
            raise RuntimeError("Gateway child exited")
        finally:
            stop(proxy)
            stop(store)


def shutdown(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8181)
    parser.add_argument("--engine", type=int, required=True)
    parser.add_argument("--ttl", type=int, default=3600)
    args = parser.parse_args()
    if not (0 < args.port <= 65535 and 0 < args.engine <= 65535
            and args.port != args.engine and 1 <= args.ttl <= 86400):
        parser.error("choose distinct valid ports and a TTL from 1 to 86400 seconds")
    issuer = os.environ.pop("RHINO_ISSUER", os.environ.pop("RIHNO_ISSUER", ""))
    if not re.fullmatch(r"[a-f0-9]{64}", issuer):
        parser.error("set RHINO_ISSUER to 32 random bytes in lowercase hex")
    if os.geteuid() == 0:
        parser.error("run as an unprivileged user")
    signal.signal(signal.SIGTERM, shutdown)
    try:
        serve(args, issuer.encode())
    except KeyboardInterrupt:
        pass
