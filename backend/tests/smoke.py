"""Exercise the actual container against a mock loopback engine. No private data."""
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Engine(BaseHTTPRequestHandler):
    def log_message(self,*args): pass

    def do_GET(self):
        assert self.path == "/v1/models"
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(b'{"data":[]}')

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        assert "Authorization" not in self.headers
        self.server.input = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.end_headers()
        try:
            self.wfile.write(b'data: {"chunk":1}\n\n')
            self.wfile.flush()
            for _ in range(150):
                if self.server.finish.wait(0.05): break
                self.wfile.write(b': keepalive\n\n')
                self.wfile.flush()
            self.wfile.write(b'data: [DONE]\n\n')
        except (BrokenPipeError, ConnectionResetError):
            self.server.cancelled.set()

def request(path, data=None):
    c=http.client.HTTPConnection("127.0.0.1",8787,timeout=5)
    body=json.dumps(data) if isinstance(data,dict) else data
    c.request("POST" if data else "GET",path,body,
              {"Authorization":"Bearer dummy","Content-Type":"application/json","Connection":"close"})
    return c.getresponse()

with ThreadingHTTPServer(("127.0.0.1",18295), Engine) as engine:
    engine.finish=threading.Event()
    engine.cancelled=threading.Event()
    threading.Thread(target=engine.serve_forever,daemon=True).start()
    for _ in range(60):
        try:
            if request("/healthz").read()==b"ok": break
        except OSError: pass
        time.sleep(.25)
    assert request("/v1/models").read()==b'{"data":[]}'
    assert request("/state").status==404
    assert request("/v1/chat/completions","{").status==400
    payload=dict(model="mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",stream=True,
        max_completion_tokens=8192,messages=[
            dict(role="user",content="review"),
            dict(role="assistant",tool_calls=[dict(id="c",function=dict(name="bash",arguments="{}"))]),
            dict(role="tool",tool_call_id="c",content="START "+"한글 example "*5000+" END"),
            dict(role="user",content="<template>## Objective\n## Next Move\n</template>")])
    first=request("/v1/chat/completions",payload)
    assert first.status==200 and first.readline().startswith(b'data: ')
    assert engine.input["max_tokens"]==2048
    text=engine.input["messages"][2]["content"]
    assert text.startswith("START") and text.endswith("END") and "omitted" in text
    assert request("/v1/chat/completions",payload).status==429
    first.close()
    assert engine.cancelled.wait(5),"upstream not cancelled"
    engine.finish.set()
    last=request("/v1/chat/completions",payload)
    assert last.status==200 and b'[DONE]' in last.read()
    engine.shutdown()
down=request("/v1/chat/completions",payload)
assert down.status==502 and b"Cannot connect to EXO" in down.read()
print("PASS stream, tool budget, summary, isolation, backpressure, disconnect and errors")
