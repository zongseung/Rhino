#!/bin/bash
# Run on Mac mini A. Installs the gateway binary that CI built and tested. Never compiles here.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
usage() { echo 'Usage: scripts/macmini.sh start [private address of this Mac] | check | stop' >&2; exit 2; }
name=nemotron-agent-macos-arm64
release=https://github.com/zongseung/exo-custom-agent/releases/latest/download
binary=$PWD/.cache/$name
mkdir -p .cache

running() {
    [[ -f gateway.pid ]] && [[ $(ps -p "$(<gateway.pid)" -o command=) == "$binary" ]]
}
stop() {
    running || return 0
    kill "$(<gateway.pid)"
    for _ in {1..50}; do running || return 0; sleep .1; done
    echo 'The gateway did not stop.' >&2
    exit 1
}
check() {
    local url
    url=http://$(<.cache/gateway-host):8787
    for _ in {1..10}; do
        if curl --noproxy '*' -fsS --max-time 2 "$url/healthz" 2>/dev/null | grep -q '^ok$'; then
            if curl --noproxy '*' -fsS --max-time 10 "$url/v1/models" | grep -qiE 'Nemotron-Labs-Cascade-3|Qwen4-35B-A3B'; then
                echo "Gateway and EXO reachable. Set the OpenCode baseURL to $url/v1"
                return
            fi
            echo 'Gateway healthy, but EXO lists neither Cascade nor Qwen4. Check python3 cluster.py --start.' >&2
            exit 1
        fi
        sleep 1
    done
    echo 'Gateway is not ready. Check gateway.log.' >&2
    exit 1
}

case "${1:-}" in
  stop) stop; exit ;;
  check) [[ -f .cache/gateway-host ]] || usage; check; exit ;;
  start) ;;
  *) usage ;;
esac
if [[ -n ${2:-} ]]; then
    # The gateway has no login, so listen on one private address and never on all of them.
    python3 -c 'import ipaddress as i, sys
try: a = i.IPv4Address(sys.argv[1])
except ValueError: sys.exit(1)
sys.exit(not (a in i.ip_network("100.64.0.0/10") or a.is_private and not a.is_unspecified))' "$2" ||
        { echo "Not a private IPv4 address: $2" >&2; exit 2; }
    echo "$2" > .cache/gateway-host
fi
[[ -f .cache/gateway-host ]] || usage
./scripts/tokenizer.sh
tmp=$(mktemp -d .cache/gateway.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
for file in "$name" "$name.sha256"; do
    curl -fLsS --proto '=https' --proto-redir '=https' --retry 2 "$release/$file" -o "$tmp/$file"
done
(cd "$tmp" && shasum -a 256 -c "$name.sha256")
chmod 755 "$tmp/$name"
stop
# Otherwise check would get its answer from the other program and report success.
if curl --noproxy '*' -s --max-time 2 -o /dev/null "http://$(<.cache/gateway-host):8787/"; then
    echo 'Another program already answers on port 8787. Find it with: lsof -nP -iTCP:8787' >&2
    exit 1
fi
mv "$tmp/$name" "$binary"
BIND=$(<.cache/gateway-host):8787 EXO_ORIGIN=http://127.0.0.1:52425 \
    TOKENIZER_PATH="$PWD/.cache/tokenizer.json" RAYON_NUM_THREADS=2 \
    nohup "$binary" >>gateway.log 2>&1 </dev/null &
echo $! > gateway.pid
check
