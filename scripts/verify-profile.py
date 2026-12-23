"""Audit single-stream greedy verification rounds in a coordinator log."""
import argparse
import json
import re
from pathlib import Path

ROUND = re.compile(r"rihno: verify pos=(\d+) rows=(\d+) keep=(\d+) replay=(\d+) ms=([\d.]+) rc=(-?\d+)")
CHUNK = re.compile(r"gen=(\d+) decoding chunk=.*? ([\d.]+)s$")
FINISH = re.compile(r"chat ctx=\d+\.\.(\d+):\d+ gen=(\d+) finish=(\w+)")


def summary(rounds, tokens, seconds):
    if seconds <= 0 or tokens <= 0:
        raise ValueError("missing decode time or completion")
    attempted = sum(rows - 1 for _, rows, _, _ in rounds)
    accepted = sum(keep - 1 for _, _, keep, _ in rounds)
    return dict(tokens=tokens, decode_s=round(seconds, 4), tokens_s=round(tokens/seconds, 4),
                rounds=len(rounds), proposed=attempted, accepted=accepted,
                replays=sum(keep < rows for _, rows, keep, _ in rounds),
                replay_rows=sum(keep for _, rows, keep, _ in rounds if keep < rows),
                verify_s=round(sum(ms for _, _, _, ms in rounds)/1000, 4))


def profile(lines):
    jobs, rounds, all_rounds = [], [], []
    clock = None
    for line in lines:
        if "rihno: verify" in line:
            match = ROUND.search(line)
            if not match:
                raise ValueError("malformed round")
            pos, rows, keep, replay = map(int, match.groups()[:4])
            ms = float(match[5])
            if (int(match[6]) or rows not in (2, 3) or not 1 <= keep <= rows
                    or replay != int(keep < rows) or ms < 0
                    or (rounds and pos < rounds[-1][0] + rounds[-1][2])):
                raise ValueError("failed or inconsistent verification round")
            rounds.append((pos, rows, keep, ms))
        elif match := CHUNK.search(line):
            clock = int(match[1]), float(match[2])
        elif match := FINISH.search(line):
            start, count = int(match[1]), int(match[2])
            if (match[3] not in ("stop", "length") or not clock or clock[0] != count
                    or any(pos < start or pos + keep > start + count
                           for pos, _, keep, _ in rounds)):
                raise ValueError("inconsistent completion")
            jobs.append(dict(prompt=start, finish=match[3], **summary(rounds, count, clock[1])))
            all_rounds.extend(rounds)
            rounds = []
            clock = None
    if not jobs or rounds or clock:
        raise ValueError("no completed jobs or incomplete log")
    return dict(jobs=jobs, overall=summary(all_rounds, sum(j['tokens'] for j in jobs),
                                          sum(j['decode_s'] for j in jobs)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    with parser.parse_args().log.open(errors='replace') as src:
        print(json.dumps(profile(src), indent=2))
