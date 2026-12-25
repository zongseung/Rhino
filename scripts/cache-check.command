#!/bin/zsh
set -eu
cd "${EXO_RUNTIME:-$(dirname "$0")/..}"
export PYTHONPATH="$PWD/native/base:$PWD/native/early"
"${PYTHON:-native/py/bin/python3.13}" -B -s - <<'PY'
"""Read only local telemetry. Do not print chat text, paths, or arbitrary log lines."""
from collections import deque
from pathlib import Path
import json, re, os
import msgspec

def count_rules(messages):
    agents = skills = reads = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get('content')
        if isinstance(content, str):
            if m.get('role') == 'system':
                agents += len(re.findall(r'Instructions from:[^\n]*?AGENTS\.md\b',content,re.I))
            if m.get('role') == 'user':
                skills += content.count('<skill_content ')
        for call in m.get('tool_calls') or []:
            fn = call.get('function') or {}
            if fn.get('name') != 'read':
                continue
            arg = fn.get('arguments')
            if isinstance(arg,str):
                try:
                    arg = json.loads(arg)
                except ValueError:
                    continue
            if isinstance(arg,dict):
                path = arg.get('filePath') or arg.get('path')
                if path and Path(str(path)).name.upper() in {'AGENTS.MD','CLAUDE.MD','SKILL.MD'}:
                    reads += 1
    return agents, skills, reads

tasks = {}
rows = deque(maxlen=15)
file = Path('native-home/event_log/api/events.bin')
with file.open('rb') as f:
    end = os.fstat(f.fileno()).st_size
    while f.tell()+4 <= end:
        size = int.from_bytes(f.read(4),'big')
        if f.tell()+size > end or not size:
            break
        if size > 64*1024**2:
            f.seek(size,1)
            continue
        raw = f.read(size)
        if b'TaskCreated' not in raw and b'prompt_tokens' not in raw:
            continue
        try:
            event = msgspec.msgpack.decode(raw)
        except msgspec.DecodeError:
            continue
        task = event.get('TaskCreated',{}).get('task',{}).get('TextGeneration')
        if task:
            params = task.get('task_params') or {}
            tasks[task['command_id']] = count_rules(params.get('chat_template_messages') or [])
        chunk = event.get('ChunkGenerated',{})
        u = (chunk.get('chunk') or {}).get('TokenChunk',{}).get('usage') or {}
        n = u.get('prompt_tokens')
        h = (u.get('prompt_tokens_details') or {}).get('cached_tokens')
        if not isinstance(n,int) or not isinstance(h,int) or not 0 <= h <= n or not n:
            continue
        key = chunk.get('command_id','')
        label = key[:8] if re.fullmatch('[a-fA-F0-9-]+',key) else '?'
        a,s,r = tasks.get(key, ('-','-','-'))
        rows.append(f'{label:8} {n:8} {h:8} {n-h:8} {100*h/n:6.1f}% {a:3} {s:3} {r:3}')
print('EXO   현재 이벤트 파일에서 사용량이 기록된 최근 요청 (아래가 최신)')
print('ID          input   cached      new     hit   A   S   R')
print('\n'.join(rows) or '아직 사용량 기록이 없습니다.')
print('new = 전체 입력 − 캐시 재사용. 실제 prefill 수와는 끝 토큰 처리 때문에 차이가 날 수 있습니다.')
print('A = 시스템 AGENTS.md 표식, S = 사용자 메시지의 스킬 표식, R = 이력에 있는 규칙 파일 read 호출 수')
print('한 행은 한 요청입니다. 같은 이력이 다음 요청에도 포함되므로 R을 합산하지 마세요.')
print('\n최근 캐시 동작 (native.log 끝 4 MiB 내, 위 표와 별도)\ncommon = 공통 길이, restored = 복원량, no_snapshot = 복원 지점 없음')
pattern = re.compile(r'^\[ (\d\d:\d\d:\d\d\.\d+(?:AM|PM)) \| INFO\s*\] (KV cache (?:hit: \d+/\d+ tokens cached \([\d.]+%\)|added: \d+ tokens|updated \(index \d+\): \d+ tokens|evicted LRU entry \(\d+ tokens\) due to memory usage))$')
lookup = re.compile(r'^\[ (\d\d:\d\d:\d\d\.\d+(?:AM|PM)) \| INFO\s*\] (KV (?:lookup: input=\d+ common=\d+ restored=\d+ reason=(?:empty|prefix|no_snapshot|hit)|pressure: peak=\d\.\d{3} threshold=\d\.\d{3}|bypass: short=\d+ kept=\d+))$')
events = deque(maxlen=24)
with open('native.log','rb') as f:
    f.seek(max(0,os.fstat(f.fileno()).st_size - 4*1024**2))
    for line in f.read(4*1024**2).splitlines():
        if b'KV ' in line:
            clean = re.sub(r'\x1b\[[\d;]*m','',line.decode('ascii','replace'))
            match = lookup.fullmatch(clean) or pattern.fullmatch(clean)
            if match:
                events.append('  '.join(match.groups()))
print('\n'.join(events) or '일치하는 캐시 로그가 없습니다.')
PY
