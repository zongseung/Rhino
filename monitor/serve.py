"""Read-only, loopback monitor for the five-stage Flash Q4 profile."""
import argparse
from copy import copy
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parent / "web"
STATIC = {"": "text/html", "style.css": "text/css", "font.css": "text/css",
          "app.js": "text/javascript", "OFL.txt": "text/plain"}
GPU = re.compile(r"^([01]), *(\d+), *(?:(\d+), *)?(\d+|\[N/A\]) *$", re.M)
MAC = re.compile(r"^([ABC])? *t=\d+s Stats \{ pressure: (\d+), swap: (\d+), "
                 r"reclaim_est: (\d+) \} rss_mib=(\d+)$", re.M)
PREFILL = re.compile(r"prefill chunk (\d+)/(\d+) .*?avg=(\d+(?:\.\d+)?) t/s")
SMI = ("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu "
       "--format=csv,noheader,nounits")
VM = ("LC_ALL=C; export LC_ALL; /usr/sbin/sysctl -n hw.memsize "
      "kern.memorystatus_vm_pressure_level vm.swapusage; /usr/bin/vm_stat")


def parse(text):
    """Only numeric, recognized metrics leave this parser."""
    data = {}
    for idx, used, total, util in GPU.findall(text):
        used, total = int(used), int(total or 16384)
        if 0 <= used <= total and total:
            data["gpu" + idx] = dict(used=used, total=total,
                                     util=int(util) if util.isdigit() else None)
    for key, pressure, swap, available, rss in MAC.findall(text):
        if 0 <= int(available) <= 16384:
            data[key or "A"] = dict(used=16384-int(available), total=16384,
                                    pressure=int(pressure), swap=int(swap), rss=int(rss))
    jobs = PREFILL.findall(text)
    if jobs:
        done, size, rate = jobs[-1]
        if 0 <= int(done) <= int(size) and int(size) and math.isfinite(float(rate)):
            data["prefill"] = dict(done=int(done), size=int(size), rate=float(rate))
    return data


def vm(text, capacity_mib=None):
    pressure = swap = None
    if capacity_mib is None:
        lines = text.splitlines()
        total, pressure = int(lines[0]) >> 20, int(lines[1])
        match = re.search(r"used =\s*([\d.]+)M", lines[2])
        if not match:
            raise ValueError("invalid swap data")
        swap = math.ceil(float(match[1]))
    else:
        total = capacity_mib
    page = re.search(r"page size of (\d+)", text)
    pages = re.findall(r"^(?:Pages free|File-backed pages):\s*(\d+)", text, re.M)
    if not (page and len(pages) == 2):
        raise ValueError("incomplete vm_stat")
    available = (sum(map(int, pages))*int(page[1])) >> 20
    if not total or not 0 <= available <= total:
        raise ValueError("invalid memory sample")
    return dict(used=total-available, total=total, pressure=pressure,
                swap=swap, rss=None)


def tail(path, size):
    with Path(path).open("rb") as file:
        file.seek(max(0, file.seek(0, 2)-size))
        return file.read(size).decode("utf-8", "replace")


def read_samples(path):
    if not path:
        return []
    try:
        text = tail(path, 512*1024)
    except OSError:
        return []
    rows = []
    for block in re.split(r"(?m)(?=^\d{4}-\d\d-\d\dT)", text):
        date, _, body = block.partition("\n")
        try:
            stamp = int(datetime.strptime(date, "%Y-%m-%dT%H:%M:%S%z").timestamp())
            values = parse(body)
        except (ValueError, OverflowError):
            continue
        if values and stamp <= time.time()+5:
            rows.append((stamp, values))
    return rows[-120:]


def run(args):
    return subprocess.run(args, timeout=4, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, errors="replace", check=True).stdout


def probe(args, host):
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
           "-oConnectTimeout=3"]
    if args.ssh_config:
        ssh += ["-F", args.ssh_config]
    ssh.append(getattr(args, "ssh_prefix", "rhino") + "-" + host.lower())
    try:
        if host == "cuda":
            command = SMI
            if args.gpu_log:
                command += ("; tail -c 65536 -- " + shlex.quote(args.gpu_log) +
                            " | grep -F 'prefill chunk' | tail -1")
            return parse(run(ssh + [command]))
        log = args.local_log if host == "A" else args.worker_log
        if log:
            if host == "A":
                if time.time()-Path(log).stat().st_mtime > 15:
                    return {}
                text = tail(log, 8192)
            else:
                name = shlex.quote(log)
                text = run(ssh + ['f=' + name + '; test $(( $(date +%s) - $(stat -f %m "$f") )) '
                                  '-lt 15 && tail -c 8192 "$f" | grep "^t=" | tail -1'])
            stats = parse(text).get("A")
        elif host == "A" and args.local_mib:
            stats = vm(run(["/usr/bin/vm_stat"]), args.local_mib)
        else:
            stats = vm(run(["sh", "-c", VM] if host == "A" else ssh + [VM]))
        return {host: stats} if stats else {}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def parse_route(control):
    """Expose only the layer ranges and output owner of the five-stage Q4 route."""
    marker = "complete route ready: "
    line = next((s for s in reversed(control.splitlines()) if marker in s), "")
    parts = line.partition(marker)[2].split(" -> ")
    local = parts[-1] == "local output"
    if local:
        parts.pop()
    if len(parts) != 5:
        return None
    layers = {}
    first = 0
    for device, part in zip(("gpu0", "gpu1", "A", "C", "B"), parts):
        prefix = "local " if device == "gpu0" else r"\S+ Q4 "
        match = re.fullmatch(prefix + r"([0-9]{1,2}):([0-9]{1,2}|output)", part)
        if not match or int(match[1]) != first:
            return None
        has_head = match[2] == "output"
        if has_head != (device == "B" and not local):
            return None
        last = 42 if has_head else int(match[2])
        if not first <= last <= 42:
            return None
        layers[device] = [first, last]
        first = last + 1
    if first != 43:
        return None
    return dict(layers=layers, output="gpu0" if local else "B")


def active_logs(args):
    """Select one complete five-stage route per sample, including after restart."""
    if not getattr(args, "follow_runs", None):
        return args
    candidates = []
    now = time.time()
    for d in Path(args.follow_runs).glob("q4-*"):
        if not re.fullmatch(r"q4-[a-f0-9]{16}", d.name) or d.is_symlink():
            continue
        try:
            stamp = (d / "a.log").stat().st_mtime
            if not -5 <= now - stamp < 15:
                continue
            if "stopped peak_" in tail(d / "a.log", 2048):
                continue
            control = tail(d / "control.log", 65536)
            if "complete route ready" in control:
                candidates.append((stamp, d, parse_route(control)))
        except OSError:
            continue
    if not candidates:
        return None
    _, d, route = max(candidates)
    current = copy(args)
    current.route = route
    current.local_log = str(d / "a.log")
    current.worker_log = f"Documents/ds4q2/{d.name}/metal.log"
    current.gpu_log = f"/mnt/d/DS4/{d.name}/mixed-coord.log"
    return current


class Monitor:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.rows = deque(maxlen=800)
        self.archive = read_samples(args.samples)
        self.last_read = time.monotonic()
        self.interval = 5 if args.live else 60
        self.active_run = None
        self.route = None

    def record(self, current, data):
        with self.lock:
            run = getattr(current, "local_log", None)
            route = getattr(current, "route", None)
            if self.active_run != run or self.route != route:
                self.rows.clear()
                self.active_run = run
                self.route = route
            self.rows.append((int(time.time()), data))

    def collect(self):
        with ThreadPoolExecutor(4) as pool:
            while True:
                start = time.monotonic()
                if start - self.last_read < 30:
                    if self.args.samples:
                        samples = read_samples(self.args.samples)
                        if samples:
                            with self.lock:
                                self.archive = samples
                    if self.args.live:
                        current = active_logs(self.args)
                        hosts = ("cuda", "A", "B", "C") if current else ("cuda",)
                        data = {}
                        for row in pool.map(lambda h: probe(current or self.args, h), hosts):
                            data.update(row)
                        self.record(current, data)
                time.sleep(max(0.1, 5-(time.monotonic()-start)))

    def snapshot(self):
        self.last_read = time.monotonic()
        with self.lock:
            # Live values win at equal timestamps. Backfill periods without a browser.
            archive = self.archive
            live = list(self.rows)
            route = self.route
        rows = sorted(({**dict(archive), **dict(live)}).items())
        now = int(time.time())
        last, history = {}, {}
        for stamp, data in rows:
            if stamp < now-3700 or stamp > now+5:
                continue
            for key, values in data.items():
                if key != "prefill":
                    history.setdefault(key, []).append([stamp, values["used"]])
                # A repeated log line isn't fresh evidence of progress.
                if (key == "prefill" and last.get(key, {}).get("done") == values["done"]
                        and last[key]["size"] == values["size"]):
                    continue
                last[key] = dict(at=stamp, **values)
        result = dict(now=now, interval=self.interval, last=last, history=history)
        if getattr(self.args, "follow_runs", None):
            result["route"] = route
        return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.send_error(403)
        path = self.path.partition("?")[0][1:]
        if path == "api/metrics":
            body = json.dumps(self.server.monitor.snapshot(), allow_nan=False).encode()
            mime = "application/json"
        elif path in STATIC:
            body = (ROOT / (path or "index.html")).read_bytes()
            mime = STATIC[path]
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; font-src data:; "
                         "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8787, type=int)
    parser.add_argument("--samples", help="path to a local five-device samples.log")
    parser.add_argument("--live", action="store_true", help="read Mac A locally and use SSH aliases")
    parser.add_argument("--ssh-prefix", choices=("rhino", "rihno"), default="rhino",
                        help="use rihno for SSH aliases created before the rename")
    parser.add_argument("--ssh-config", help="optional OpenSSH config file")
    parser.add_argument("--local-mib", type=int, help="use vm_stat only with known Mac A RAM in MiB")
    parser.add_argument("--local-log", help="Mac A guard log instead of vm_stat")
    parser.add_argument("--worker-log", help="same guard log path on Mac B and C, relative to home")
    parser.add_argument("--gpu-log", help="optional coordinator log on rhino-cuda")
    parser.add_argument("--follow-runs", help="follow active q4-* directories in the five-stage launcher")
    args = parser.parse_args()
    if args.follow_runs and (not args.live or args.local_log or args.worker_log or args.gpu_log):
        parser.error("--follow-runs requires --live and replaces the three explicit log paths")
    if not (args.samples or args.live):
        parser.error("provide --samples FILE or --live")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.monitor = Monitor(args)
    threading.Thread(target=server.monitor.collect, daemon=True).start()
    print(f"Rhino  http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()
