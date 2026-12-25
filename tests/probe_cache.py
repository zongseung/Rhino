"""Local controlled prefix probe. Sends synthetic text only when all runners are idle."""
import json, time, urllib.request, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
URL="http://127.0.0.1:52425"
def idle():
    with urllib.request.urlopen(URL+'/state',timeout=4) as r:
        s=json.load(r)
    if len(s['instances'])!=1 or str(s['runners']).count('RunnerReady')!=3 or any(
        t.get('TextGeneration',{}).get('taskStatus') in ('Running','Pending') for t in s['tasks'].values()):
        sys.exit('busy: stop')
    return next(iter(s['instances'].values()))['MlxRingInstance']['shardAssignments']['modelId']
def run(tag,head,tail,query,lines=160):
    model=idle()
    if "Nemotron-Labs-Cascade-3-30B" not in model:sys.exit("Different model")
    rules="Format "+head+".\n"+''.join("Sample %03d: Use a short label for the numeric column.\n"%i for i in range(lines))
    rules+="Section "+tail+".\n"+''.join("Reference %03d: Report values in the order received.\n"%i for i in range(40))
    body=dict(model=model,messages=[dict(role="system",content=rules),dict(role="user",content="Test "+query+". Reply with OK only.")],
              stream=True,stream_options={"include_usage":True},max_tokens=6,enable_thinking=False,temperature=0)
    req=urllib.request.Request(URL+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    start=time.monotonic(); first=None; usage={}; answer=''; finish=None
    with urllib.request.urlopen(req,timeout=55) as response:
        for line in response:
            if not line.startswith(b'data:') or b'[DONE]' in line:continue
            data=json.loads(line[5:])
            if data.get("usage"):usage=data['usage']
            for choice in data.get('choices',[]):
                t=(choice.get("delta") or {}).get("content") or ''
                if t and first is None:first=time.monotonic()-start
                answer+=t
                finish=choice.get("finish_reason") or finish
    info=dict(case=tag,input=usage.get('prompt_tokens'),cached=usage.get('prompt_tokens_details',{}).get('cached_tokens'),
              first=round(first,3) if first else None,total=round(time.monotonic()-start,3),finish=finish,ok=answer.strip()=='OK')
    print(json.dumps(info),flush=True)
    time.sleep(.45)
if __name__=="__main__":
    for args in [('initial','A','A','1'),('identical','A','A','1'),('question_change','A','A','2'),('late_change','A','B','2'),('early_change','B','B','2')]:
        run(*args)
    run("longer","C","C","1",162)
    run("longer_question_change","C","C","2",162)
