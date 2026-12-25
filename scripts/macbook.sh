#!/bin/bash
# Run on the development Mac only. Never execute a build on an EXO node.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-start}
export LC_ALL=C
if [[ -e native.pid || -d native-home/event_log ]]; then
    echo 'This directory is an EXO runtime. Use a separate development checkout on the MacBook.' >&2
    exit 1
fi
if [[ $mode == dev ]]; then
    : "${EXO_ORIGIN:?export EXO_ORIGIN=http://your-private-exo-host:52425}"
    ./scripts/tokenizer.sh
    export TOKENIZER_PATH="$PWD/.cache/tokenizer.json" BIND=127.0.0.1:8787
    export RAYON_NUM_THREADS=2
    exec cargo run --locked --manifest-path backend/Cargo.toml
fi
command -v docker >/dev/null || { echo 'Start Docker Desktop and make the Docker CLI available.' >&2; exit 1; }
docker compose version >/dev/null
case "$mode" in
  start|build|check) ;;
  stop) exec docker compose stop gateway ;;
  *) echo 'Usage: scripts/macbook.sh [start|dev|build|check|stop]' >&2; exit 2 ;;
esac
if [[ $mode != check ]]; then
    docker info >/dev/null
    docker compose config --quiet
    ./scripts/tokenizer.sh
    if [[ $mode == build ]]; then
        export NEMOTRON_IMAGE=nemotron-agent:dev
        docker compose build gateway
    else
        docker compose pull gateway
    fi
    docker compose up -d --no-build gateway
fi
url=http://127.0.0.1:8787
for _ in {1..25}; do
    if curl --noproxy '*' -fsS --max-time 2 "$url/healthz" 2>/dev/null | grep -q '^ok$'; then
        if curl --noproxy '*' -fsS --max-time 10 "$url/v1/models" | grep -qiE 'Nemotron-Labs-Cascade-3|Qwen4-35B-A3B'; then
            echo "Gateway and EXO reachable: $url/v1"
            exit 0
        fi
        echo 'Gateway healthy. Check Tailscale, EXO_ORIGIN and the remote /v1/models endpoint.' >&2
        exit 1
    fi
    sleep 1
done
echo 'Gateway is not ready. Check docker compose logs --tail 20 gateway.' >&2
exit 1
