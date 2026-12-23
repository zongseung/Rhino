"""Summarize one five-stage ds4 coordinator log with DS4_DIST_DECODE_PROFILE=1."""
import argparse
import json
from pathlib import Path
from math import ceil
import re
from statistics import mean

HOP = re.compile(r"telemetry: request=(\d+) hop=(\d+) layers=(\d+:\d+) route=\d+ pos=(\d+) tokens=1 eval=([\d.]+)ms")
SPAN = re.compile(r"span request=(\d+) pos=(\d+) layers=(\d+:\d+) local=([\d.]+)ms remote=[\d.]+ms total=([\d.]+)ms .*rc=0\b")
CHUNK = re.compile(r"gen=(\d+) decoding chunk=.*? ([\d.]+)s$")
FINISH = re.compile(r"chat ctx=\d+\.\.(\d+):\d+ gen=(\d+) finish=(\w+)")
NAMES = ('GPU0', 'GPU1', 'MacA', 'MacC', 'MacB')
HEAD = re.compile(r"remote request=(\d+) output_head=([\d.]+)ms .*rc=0\b")


def summarize(spans, generated, seconds):
    if not spans or seconds <= 0:
        raise ValueError("missing decoder spans or timing")
    ms = dict(zip((*NAMES, "residual", "total"), map(mean, zip(*spans))))
    total = sorted(v[-1] for v in spans)
    return dict(tokens=generated, spans=len(spans), decode_s=round(seconds, 4),
                tokens_s=round(generated/seconds, 4),
                p95_span_ms=total[ceil(len(total)*0.95)-1],
                mean_ms={k: round(v, 4) for k,v in ms.items()})


def profile(lines):
    pending, current, all_spans, jobs = {}, [], [], []
    heads = {}
    output = None
    timing = layout = None
    for line in lines:
        if "complete route ready:" in line:
            owner = "GPU0" if line.rstrip().endswith(" -> local output") else "MacB"
            if output and owner != output:
                raise ValueError("output head changed within log")
            output = owner
        elif match := HEAD.search(line):
            if match[1] in heads:
                raise ValueError("duplicate output head timing")
            heads[match[1]] = float(match[2])
        elif match := HOP.search(line):
            request, hop, layers, pos, elapsed = match.groups()
            hops = pending.setdefault((request, pos), {})
            if hop in hops:
                raise ValueError("duplicate worker sample")
            hops[hop] = layers, float(elapsed)
        elif match := SPAN.search(line):
            request, pos, layers, local, total = match.groups()
            hops = pending.pop((request, pos), {})
            if set(hops) != {"0", "1", "2", "3"}:
                raise ValueError("incomplete worker telemetry")
            owner = "GPU0" if request in heads else "MacB"
            if output and output != owner:
                raise ValueError("output head changed or timing missing")
            output = owner
            # The coordinator's output kernel is timed within remote, after receiving HC.
            gpu0 = float(local) + heads.pop(request, 0.0)
            chain = [(layers, gpu0)] + [hops[str(i)] for i in (3, 2, 1, 0)]
            ranges = [r for r, _ in chain]
            blocks = [tuple(map(int, r.split(":"))) for r in ranges]
            if (blocks[0][0] != 0 or blocks[-1][1] != 42
                    or any(first > last for first, last in blocks)
                    or any(a[1]+1 != b[0] for a,b in zip(blocks, blocks[1:]))):
                raise ValueError("expected five contiguous Flash Q4 stages")
            if layout and layout != ranges:
                raise ValueError("route changed within log")
            layout = ranges
            # Downstream waits overlap other stages. Only use local evaluations.
            values = [v for _, v in chain]
            current.append((int(pos), values + [float(total)-sum(values), float(total)]))
        elif match := CHUNK.search(line):
            # ds4 reports elapsed decode time cumulatively, even at chunk boundaries.
            timing = int(match[1]), float(match[2])
        elif match := FINISH.search(line):
            start, n, reason = match.groups()
            start, n = int(start), int(n)
            if reason not in ("length", "stop") or not timing or timing[0] != n:
                raise ValueError("unexpected completion or missing decode clock")
            decoded = [(p,v) for p,v in current if p >= start]
            if len(decoded) not in (n-1,n) or any(p != start+i for i,(p,_) in enumerate(decoded)):
                raise ValueError("missing or out-of-order decode spans")
            spans = [v for _,v in decoded]
            jobs.append(dict(prompt=start, finish=reason, **summarize(spans,n,timing[1])))
            all_spans.extend(spans)
            pending.clear()
            if heads:
                raise ValueError("unmatched output head timing")
            current.clear()
            timing = None
    if not jobs or current or timing or pending or heads:
        raise ValueError("no complete measurements or unfinished request")
    return dict(layers=dict(zip(NAMES,layout)), output=output, jobs=jobs,
                overall=summarize(all_spans, sum(j['tokens'] for j in jobs), sum(j['decode_s'] for j in jobs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open(errors='replace') as src:
        print(json.dumps(profile(src), indent=2))
