import asyncio
from copy import deepcopy
from exo.api.tool_budget import limit_tools, _tokenizer, exo_tool_budget
from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.types import ChatCompletionRequest
from exo.api.generation_limits import limit_compaction, RepetitionGuard

def prepare(req):
    return asyncio.run(chat_request_to_text_generation(ChatCompletionRequest.model_validate(req)))

model = "mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit"
task=prepare(dict(model=model,messages=[dict(role="user",content="hello")]))
tok=_tokenizer(task.model)
count=lambda s:len(tok.encode(s,add_special_tokens=False).ids)
for tool,cap in [('shell',2048),('bash',2048),('read',2048),('glob',1024),('grep',1024)]:
    assert exo_tool_budget.limit(tool,'short',tok) is None
    for s in ['시작👩‍💻 '+('안녕하세요 테스트 👀\n'*1800)+'LAST ERROR', 'x1.'*22000+'LAST ERROR']:
        text,n,used=exo_tool_budget.limit(tool,s,tok)
        assert count(s)==n and count(text)==used<=cap and '�' not in text
        if tool in ['shell','bash']:assert text.endswith('LAST ERROR')
assert exo_tool_budget.limit('edit','x2'*3000,tok) is None
s='Read file abc.md, lines 238-2037\n'+'\n'.join(f'{i}: a test line' for i in range(238,2038))
text,_,_=exo_tool_budget.limit('read',s,tok)
assert 'offset: '+str(1+int(text.splitlines()[-2].split(':')[0]))+' ' in text
summary=dict(model=model,messages=[dict(role='user',content='<template>## Objective\n## Next Move\n</template>')],max_tokens=1024)
assert limit_compaction(prepare(summary)).max_output_tokens==1024
summary["max_tokens"]=8192
assert limit_compaction(prepare(summary)).max_output_tokens==2048
guard=RepetitionGuard()
assert sum(guard.push(77) for _ in range(256))==1
print("PASS: caps, Unicode, long lines, paging, compaction and repetition")

# A read starting far below the old prefix must be discoverable in either language.
import re, json
def page(lines):
    return "Read file fixture.txt, lines 1-"+str(len(lines))+"\n"+"\n".join(
        f"{i}: {line}" for i,line in enumerate(lines,1))
lines=['placeholder sample repeated text 352.7' for _ in range(420)]
lines[307] = '여름철 판매량을 비교합니다.'
lines[385] = 'CacheInvalidation schedule for alpha'
s=page(lines)
for query,target in [('판매량은?',308),('where is CacheInvalidation?',386)]:
    text,n,used=exo_tool_budget.limit("read",s,tok,query)
    assert used==count(text)<=896
    ids=[int(m) for m in re.findall(r'^(\d+): ',text,re.M)]
    assert ids==sorted(set(ids)) and target in ids and 1 not in ids
    assert text.splitlines()[-1].startswith('[End of search excerpts.')
    assert all(line in s.splitlines() for line in text.splitlines()[1:-1])
    assert exo_tool_budget.limit('read',text,tok,query) is None
    assert 'Selected lines only' in text
assert 'Continue with offset:' in exo_tool_budget.limit('read',s,tok,'unmatchedtoken')[0]
assert exo_tool_budget.limit("read",page(lines[:2]),tok,'sample') is None
assert 'Selected lines only' not in exo_tool_budget.limit("read",s.replace('3: placeholder','x: placeholder'),tok,'sample')[0]
from exo.api import tool_budget as adapter
call=dict(id="call1",type="function",function=dict(id="fixture",name="read",arguments="{}"))
req=dict(model=model,messages=[dict(role="user",content="Find CacheInvalidation"),
    dict(role="assistant",content="",tool_calls=[call]),
    dict(role="tool",tool_call_id="call1",content=s)])
task=prepare(req)
baseline=deepcopy(task)
out=limit_tools(task)
assert baseline==task and out.input==task.input and limit_tools(out)==out
assert "386: CacheInvalidation" in out.chat_template_messages[-1]["content"]
follow=deepcopy(req)
follow["messages"].append(dict(role="user",content="new question"))
assert limit_tools(prepare(follow)).chat_template_messages[:-1]==out.chat_template_messages
call["function"]["arguments"]='{"offset":1,"limit":420}'
assert "Continue with offset:" in limit_tools(prepare(req)).chat_template_messages[-1]["content"]
print("PASS: synthetic tool calls, late matches, stable history, explicit offsets")
