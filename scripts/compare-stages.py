"""Run local or SSH worker argv lists. Input is trusted local configuration."""
import argparse
import array
import json
import math
import pathlib
import struct
import subprocess
import sys
import time
from contextlib import ExitStack

PROMPT = [0, 671, 6102, 294, 8760, 344]  # BOS, The capital of France is
HIDDEN = 4*4096*4
VOCAB = 129280


def terminate(p):
    p.stdin.close()
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def read_exact(p, n):
    data = p.stdout.read(n)
    if len(data) != n:
        raise RuntimeError(f"short reply: {len(data)} / {n}")
    return data



def accepted_prefix(ids, greedy, eos=1):
    """ids[0] is the confirmed seed. Never publish a descendant of a rejected row."""
    if not ids or len(ids) != len(greedy):
        raise ValueError("missing verification rows")
    keep = 1
    while keep < len(ids) and ids[keep-1] != eos and ids[keep] == greedy[keep-1]:
        keep += 1
    return keep


def trial_run(workers, output):
    """Force abort, partial acceptance and full acceptance against the serial fixture."""
    position = sequence = 0

    def evaluate(ids, forced=None):
        nonlocal position, sequence
        n = len(ids)
        if not 1 <= n <= 4 or position+n > 256:
            raise ValueError("trial outside stage limits")
        sequence += 1
        packet = struct.pack(f"<III{n}I", sequence, position, n, *ids)
        residual = b""
        for p in workers:
            p.stdin.write(packet + residual)
            p.stdin.flush()
            residual = read_exact(p, HIDDEN*n)
            if not all(map(math.isfinite, array.array("f", residual))):
                raise ValueError("non-finite trial residual")
        rows, greedy = [], []
        for _ in ids:
            raw = read_exact(workers[-1], VOCAB*4)
            scores = array.array("f", raw)
            if not all(map(math.isfinite, scores)):
                raise ValueError("non-finite trial logits")
            rows.append(raw)
            greedy.append(max(range(VOCAB), key=scores.__getitem__))
        keep = accepted_prefix(ids, greedy) if forced is None else forced
        if forced not in (None, 0, n):
            raise ValueError("only a prompt or cancellation can override verification")
        for p in workers:
            p.stdin.write(struct.pack("<II", sequence, keep))
            p.stdin.flush()
        for p in workers:
            if struct.unpack("<II", read_exact(p, 8)) != (sequence, position+keep):
                # ExitStack closes every process. Never reuse a partially committed route.
                raise RuntimeError("stage commit mismatch")
        print(json.dumps(dict(round=sequence, position=position, count=n, keep=keep,
                              acknowledgements=len(workers))), flush=True)
        for i in range(keep):
            (output / f"{position+i}.hc").write_bytes(residual[i*HIDDEN:(i+1)*HIDDEN])
            if position+i >= len(PROMPT)-1:
                (output / f"{position+i}.f32").write_bytes(rows[i])
        position += keep
        return keep, greedy, rows

    for i in range(0, len(PROMPT)-1, 4):
        batch = PROMPT[:-1][i:i+4]
        evaluate(batch, len(batch))

    # Test fixture only. Read back rejected logits to force known successes
    # and failures, never as a predictor for a throughput benchmark.
    seed = PROMPT[-1]
    _, draft, first = evaluate([seed], 0)
    keep, verified, partial = evaluate([seed, (draft[0]+1) % VOCAB], None)
    if keep != 1 or partial[0] != first[0] or verified[0] == 1:
        raise RuntimeError("abort changed logits or unexpected partial verification")
    token = verified[0]
    _, draft, second = evaluate([token], 0)
    keep, verified, full = evaluate([token, draft[0]], None)
    if keep != 2 or full[0] != second[0]:
        raise RuntimeError("rejected suffix changed the next logits")
    (output / "tokens.json").write_text(json.dumps(PROMPT+[token, verified[0]]))


def run(config, output, stack, trial=False):
    banner = "TRIAL1" if trial else "READY"
    workers = []
    next_layer = 0
    for stage in config:
        first, last = stage["layers"]
        if first != next_layer or last < first or last >= 43:
            raise ValueError("invalid layer partition")
        next_layer = last+1
        log = stack.enter_context((output / f"{first}-{last}.log").open("xb"))
        p = subprocess.Popen(stage["argv"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        stack.callback(terminate, p)
        if p.stdout.readline() != f"{banner} {first} {last}\n".encode():
            raise RuntimeError(f"worker {first}-{last} failed startup")
        workers.append(p)
        print("ready", first, last, flush=True)
    if next_layer != 43:
        raise ValueError("incomplete route")
    if trial:
        return trial_run(workers, output)
    tokens = list(PROMPT)
    for pos in range(len(PROMPT)+1):
        emit = pos >= len(PROMPT)-1
        start = time.monotonic()
        buf = b""
        for p in workers:
            p.stdin.write(struct.pack("<III", pos, tokens[pos], emit) + buf)
            p.stdin.flush()
            buf = read_exact(p,HIDDEN)
        if not all(math.isfinite(x) for x in array.array("f",buf)):
            raise ValueError("invalid residual")
        (output / f"{pos}.hc").write_bytes(buf)
        row = dict(position=pos, token=tokens[pos], transfer_bytes=(len(workers)-1)*HIDDEN)
        if emit:
            logits = array.array("f", read_exact(p, VOCAB*4))
            if not all(math.isfinite(x) for x in logits):
                raise ValueError("invalid logits")
            (output / f"{pos}.f32").write_bytes(logits.tobytes())
            top = sorted(range(VOCAB), key=logits.__getitem__, reverse=True)[:3]
            row.update(top=top, gap=logits[top[0]]-logits[top[1]])
            tokens.append(top[0])
        row["seconds"] = time.monotonic()-start
        print(json.dumps(row), flush=True)
        if emit and tokens[-1] == 1:
            break
    (output / "tokens.json").write_text(json.dumps(tokens))


def compare(reference, output):
    tokens = json.loads((output / "tokens.json").read_text())
    if tokens != json.loads((reference / "tokens.json").read_text()):
        raise RuntimeError("greedy IDs differ")
    print("matched greedy", tokens[len(PROMPT):])
    failed=[]
    for pos in range(len(tokens)-1):
        for ext in (["hc","f32"] if pos>=len(PROMPT)-1 else ["hc"]):
            name=f"{pos}.{ext}"
            a,b = (array.array("f",(d / name).read_bytes()) for d in (reference,output))
            expected = VOCAB if ext == "f32" else HIDDEN//4
            if len(a)!=expected or len(b)!=expected:
                raise ValueError(f"invalid vector size in {name}")
            error = math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/sum(x*x for x in a))
            print(name,"relative_l2",error)
            if not math.isfinite(error) or error>1e-3:
                failed.append(name)
    if failed:
        raise RuntimeError("relative L2 exceeds 1e-3 in "+", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--reference", type=pathlib.Path)
    parser.add_argument("--trial", action="store_true", help="use trial-worker and force deterministic verification decisions")
    args = parser.parse_args()
    if sys.byteorder != "little":
        raise ValueError("little-endian host required")
    args.output.mkdir(mode=0o700)
    with ExitStack() as stack:
        run(json.loads(args.config.read_text()), args.output, stack, args.trial)
    if args.reference:
        compare(args.reference,args.output)
