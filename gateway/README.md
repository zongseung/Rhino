# Local inference gateway

NGINX validates each request with a small Python service. Redis holds one key per session, with a SHA-256 digest of the bearer token, a constant value and a fixed expiry. The token is returned once, on issuance. Redis uses a private Unix socket, a 32 MiB memory limit and no persistence. Restarting the gateway invalidates every session.

The gateway can authorize several clients of a trusted local service. Clients keep their own message histories and send the required messages with each request. Session revocation blocks future requests. It does not cancel a generation that has already started, partition the engine's prefix snapshots, erase model state or schedule GPU work.

## Run

Use a non-root account on a trusted Linux or WSL2 host. Install Python 3.10+, `nginx` built with `http_auth_request_module` and `redis-server` on the executable search path. No system service needs to be started. The script manages its own NGINX and Redis processes.

From the repository root, with the ds4 API already bound to loopback on port 8080, run the following commands in Bash. Change the engine port to match your service.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r gateway/requirements.txt
python gateway/test_gateway.py

# Keep this shell open. Avoid tracing or logging secrets.
export RHINO_ISSUER="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python gateway/serve.py --engine 8080 --port 8181 --ttl 3600 &
gateway_pid=$!
```

Once the gateway is listening, issue a client session in the same shell. Keep the issuer secret with the operator. The inference client only needs the short-lived session token.

```bash
base=http://127.0.0.1:8181
session="$(printf 'Authorization: Bearer %s\n' "$RHINO_ISSUER" | \
  curl -fsS -X POST -H @- "$base/session" | \
  python -c 'import sys,json; print(json.load(sys.stdin)["token"])')"
unset RHINO_ISSUER

rhino_request() {
  printf 'Authorization: Bearer %s\n' "$session" | curl -fsS -H @- "$@"
}
rhino_request "$base/v1/models"
rhino_request -N -H 'Content-Type: application/json' "$base/v1/chat/completions" \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Hello"}],"stream":true,"max_tokens":16}'
rhino_request "$base/session"
rhino_request -X DELETE "$base/session"
unset session
kill "$gateway_pid"
wait "$gateway_pid"
```

| Route | Credential | Behavior |
| --- | --- | --- |
| POST /session | Issuer | Creates one session with a TTL of 1 to 86,400 seconds |
| GET /session | Session | Returns remaining whole seconds without refreshing the TTL |
| DELETE /session | Session | Revokes only the supplied session |
| GET /v1/models | Session | Reads the engine model list |
| POST /v1/chat/completions | Session | Forwards JSON and streams responses with buffering and retries disabled |

The gateway listens only on IPv4 loopback. Query strings on inference routes are rejected. NGINX limits request bodies to 16 MiB and may temporarily spool large requests in its private working directory. The 24-hour upstream read timeout applies between reads. Access logging is disabled. Inspect the engine's own logs and disk cache separately before processing sensitive prompts.

**Deployment boundary.** Local processes can reach the underlying engine directly. Keep both ports private. Exposing this setup to untrusted users would require a separate network access policy, encrypted transport, per-user quotas and engine-side isolation.

The integration test launches real NGINX and Redis with a mock engine. It checks expiry, revocation, credential stripping, request bodies, rejected routes and the arrival of a first SSE event before the mock finishes generating.
