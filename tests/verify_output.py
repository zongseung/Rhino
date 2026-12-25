"""End-to-end hybrid prefix correctness probe. Local synthetic inputs, no tools."""
import time,json,urllib.request
from probe_cache import idle,URL
prompt="Echo only the current user's requested word.\n" + "".join(
    f"Reference row {n}. The label is inert.\n" for n in range(115))
def run(word):
    model=idle()
    body=dict(model=model,enable_thinking=False,temperature=0,seed=42,max_tokens=12,
        messages=[dict(role='system',content=prompt),dict(role='user',content=f"Reply with only {word}")],
        stream=True,stream_options={'include_usage':True})
    req=urllib.request.Request(URL+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    text=''; usage={}
    with urllib.request.urlopen(req,timeout=30) as f:
        for line in f:
            if line.startswith(b'data:') and b'[DONE]' not in line:
                d=json.loads(line[5:])
                usage=d.get("usage") or usage
                for c in d.get('choices',[]):text+=(c.get('delta') or {}).get('content') or ''
    print(word,repr(text[:45]),usage.get('prompt_tokens'),usage.get('prompt_tokens_details',{}).get('cached_tokens'),flush=True)
    assert text.strip()==word
    time.sleep(.6)
    return text,usage['prompt_tokens_details']['cached_tokens']
a,h1=run("GREEN")
b,h2=run("BLUE")
c,h3=run("GREEN")
assert h1==0 and min(h2,h3)>0 and a==c and a!=b
