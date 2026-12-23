"""Run on an isolated ds4 coordinator with an empty snapshot directory."""
import argparse
import http.client
import json
import time


def measure(port, text, *, think=True, limit=160):
    body = dict(model="deepseek-v4-flash", max_tokens=limit, temperature=0, think=think,
                messages=[dict(role="user", content=text)], stream=True,
                stream_options={"include_usage": True})
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    first = usage = finish = None
    answer = []
    start = time.monotonic()
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body),
                       {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} {response.read(256)!r}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                piece = choice.get("delta", {}).get("content")
                if piece:
                    if first is None:
                        first = time.monotonic() - start
                    answer.append(piece)
        else:
            raise RuntimeError("stream ended without DONE")
    finally:
        client.close()
    if finish != "stop":
        raise RuntimeError(f"incomplete answer (finish={finish!r}, max_tokens={limit})")
    if not usage or first is None:
        raise RuntimeError("missing completion or usage")
    total = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if not 0 <= cached <= total:
        raise RuntimeError("bad token accounting")
    return dict(prompt=total, cached=cached, processed=total-cached, first_text_s=first,
                think=think, max_tokens=limit, completion=usage["completion_tokens"], finish=finish,
                elapsed_s=time.monotonic()-start, text="".join(answer))


def prompts(compact):
    if compact:
        # Preserve the shared prefix and the function selector at token index 135.
        code = "# module" + " x"*22 + "\n"
        code += "".join(f"def f{i}(x): return x + {i}\n" for i in range(9))
        for label, i in zip(("A", "B", "C", "D", "repeat-A"), (1, 2, 3, 4, 1)):
            yield label, code + f"\nReturn only the integer result without formatting.\nf{i}(7)", i
        return
    code = "".join(f"def f{i}(x): return x + {i}\n" for i in range(48))
    cases = [("A", "Alpha", 1), ("B", "Bravo", 2), ("C", "Charlie", 3)]
    for label, name, index in cases:
        text = code + f"\n{name}: Output only the integer returned by f{index}(7)."
        yield label, text, index


def run(port, require_hit, *, compact=False, direct=False):
    results = {}
    for label, text, index in prompts(compact):
        limit = (8 if compact else 16) if direct else 160
        result = measure(port, text, think=not direct, limit=limit)
        result["correct"] = result["text"].strip() == str(7 + index)
        print(json.dumps(dict(case=label, **result)), flush=True)
        results[label] = result
    if results["A"]["cached"]:
        raise RuntimeError("A was already cached, use a fresh server and cache directory")
    if compact and any(r["prompt"] != 141 for r in results.values()):
        raise RuntimeError("compact prompt token count changed, check the chat template")
    if require_hit:
        for key in (("C", "D") if compact else ("C",)):
            if results[key]["cached"] < 128:
                raise RuntimeError(f"{key} did not restore a shared block")
    failed = [k for k, r in results.items() if not r["correct"]]
    if failed:
        raise RuntimeError(f"incorrect answers in {failed}, compare with the cold control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--require-hit", action="store_true")
    parser.add_argument("--compact", action="store_true", help="replay the 141-token A/B/C/D/A fixture")
    parser.add_argument("--direct", action="store_true", help="replay the original short, non-thinking control")
    args = parser.parse_args()
    run(args.port, args.require_hit, compact=args.compact, direct=args.direct)
