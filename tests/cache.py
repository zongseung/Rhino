from unittest.mock import patch
import mlx.core as mx
from mlx_lm.models.cache import ArraysCache,KVCache
from exo.worker.engines.mlx import cache as c
from exo.worker.engines.mlx.generator.generate import prefill
from exo.api.tool_budget import _stable_inputs
from types import SimpleNamespace

def states(n):
    a=ArraysCache(1)
    a[0]=mx.array([n])
    kv=KVCache()
    kv.offset=n
    return [a,kv]
def snap(n):
    return c.snapshot_ssm_states(states(n))
def positions(snaps):
    return [p.token_count for p in snaps]

for stable,history,n_tokens,expected in [(2934,1467,2951,[1408,2816,2949]), (1541,6623,9572,[1536,6528,9570]),(2964,1482,2981,[1408,2944,2979])]:
    latest=[]
    for n in [*range(0,n_tokens-2,128),n_tokens-2]:
        latest=c.retain_snapshots(latest+[snap(n)],stable,history)
        assert len(latest)<=3 and latest[-1].token_count==n
    assert positions(latest)==expected,positions(latest)
print('PASS: three checkpoint positions and final pre-decode state')
for stable in (0,1,127,128,384,1090,2934,2950,4096):
    latest=[]
    for n in [*range(0,2950,128),2949,2951]:
        latest=c.retain_snapshots(latest+[snap(n)],stable)
        assert len(latest)<=3
    assert positions(latest)[-2:]==[2949,2951]
    if stable==2934:
        assert positions(latest)==[2816,2949,2951]
cache=c.KVPrefixCache(None)
cache.get_memory_used_percentage=lambda:0.3
tokens=mx.arange(2951)
cache.add_kv_cache(tokens,states(2949),[snap(2816),snap(2949)])
query=mx.concatenate([tokens[:2936],mx.zeros((15,),dtype=mx.int32)])
out,rest,i,exact=cache.get_kv_cache(None,query)
assert len(rest)==135 and i==0 and not exact
assert out[0][0].item()==2816 and out[1].offset==2816
assert cache.caches[0][1].offset==2949
assert positions(cache.inherit_anchors(0,2816,2934,0,[snap(2949)]))==[2816,2949]
cache.update_kv_cache(0,query,states(2949),[snap(2816),snap(2949)],restore_pos=2816,stable_end=2934)
assert positions(cache._snapshots[0])==[2816,2949]
assert len(cache.get_kv_cache(None,query)[1])==2
# A longer text match without a valid snapshot must not block a shorter hit.
cache.add_kv_cache(tokens,states(2949),[snap(2949)])
q=mx.concatenate([tokens[:2940],mx.ones((11,),dtype=mx.int32)])
assert cache.get_kv_cache(None,q)[2]==0
short=tokens[:2817]
with patch.object(c,'make_kv_cache',return_value=[]):
    assert cache.get_kv_cache(None,short)[2] is None
    assert cache.get_kv_cache(None,query+1)[2] is None
cache.clear()
cache.get_memory_used_percentage=lambda:0.76
cache.add_kv_cache(tokens,states(2949),[snap(2816),snap(2949)])
cache.add_kv_cache(tokens[:40],states(38),[snap(38)])
assert len(cache.prompts[0])==2951
cache.add_kv_cache(tokens[:41],states(39),[snap(39)])
assert len(cache.prompts)==1 and len(cache.prompts[0])==41
cache.clear()
cache.get_memory_used_percentage=lambda:0.92
cache.add_kv_cache(tokens,states(2949),[snap(2816),snap(2949)])
cache.add_kv_cache(tokens[:40],states(38),[snap(38)])
assert len(cache.prompts[0])==40
print("PASS: 3-state cap, rollback, shorter input, candidate fallback, exact/partial, pressure")
class Task(SimpleNamespace):
    def model_copy(self,update):
        return Task(**(vars(self)|update))
block='<skill_content name="test">'+'hello '*300+'</skill_content>'
m=[dict(role='user',content=block+x) for x in [' first',' second']]
tools=[dict(type='function',function={'name':name}) for name in ('read','glob')]
t=Task(chat_template_messages=m,tools=tools)
u=_stable_inputs(t)
assert u.tools==tools[::-1] and t.tools==tools and u.chat_template_messages[0]==m[0]
assert u.chat_template_messages[1]['content'].endswith(' second') and block not in u.chat_template_messages[1]['content']
assert _stable_inputs(u)==u
assert _stable_inputs(Task(chat_template_messages=[m[1]],tools=[])).chat_template_messages==[m[1]]
print("PASS: permission-preserving ordering, skill arguments, idempotence and isolated requests")
