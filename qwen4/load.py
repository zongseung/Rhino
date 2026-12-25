"""Split the model over the Macs in the cluster and wait until it answers. Downloads it if needed."""
import json
import sys
import time
import urllib.parse
import urllib.request

API, MODEL, NODES = sys.argv[1], sys.argv[2], int(sys.argv[3])
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    with OPEN.open(urllib.request.Request(API + path, body, {"Content-Type": "application/json"}), timeout=60) as r:
        return json.load(r)


def runners():
    return [next(iter(r)) if isinstance(r, dict) else r for r in call("/state")["runners"].values()]


def assigned(preview):
    return len(next(iter(preview["instance"].values()))["shardAssignments"]["nodeToRunner"])


if not call("/state")["instances"]:
    previews = call("/instance/previews?model_id=" + urllib.parse.quote(MODEL, safe=""))["previews"]
    plans = [p for p in previews if p.get("instance") and p["sharding"] == "Pipeline"
             and p["instance_meta"] == "MlxRing" and assigned(p) == NODES]
    if not plans:
        reasons = sorted({str(p["error"]) for p in previews if p.get("error")})
        sys.exit(f"No split over {NODES} Macs is possible yet. Every Mac must reach the two others on port 52425.\n"
                 + "\n".join(reasons))
    call("/instance", {"instance": plans[0]["instance"]})
last = None
while True:
    now = runners()
    if now != last:
        print(time.strftime("%H:%M"), " ".join(now) or "waiting or downloading", flush=True)
        last = now
    if "RunnerFailed" in now:
        sys.exit("Loading failed. Check qwen4/exo.log on every Mac.")
    if len(now) == NODES and set(now) <= {"RunnerReady", "RunnerRunning"}:
        break
    time.sleep(2)
print("Ready:", MODEL)
