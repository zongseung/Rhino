from exo.api.tool_budget import _stable_inputs
from types import SimpleNamespace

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
