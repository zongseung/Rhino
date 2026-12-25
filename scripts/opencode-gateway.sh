#!/bin/bash
# Session-only configuration. Do not change the global user configuration.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if command -v opencode >/dev/null; then
    cli=$(command -v opencode)
else
    for candidate in "$HOME/.opencode/bin/opencode" /Applications/OpenCode.app/Contents/MacOS/{opencode-cli,opencode}; do
        if [[ -x "$candidate" ]]; then cli=$candidate; break; fi
    done
fi
: "${cli:?OpenCode CLI was not found}"
case "$("$cli" --version)" in
    1.*|v1.*) v=v1 ;;
    2.*|v2.*) v=v2 ;;
    *) echo 'Unsupported OpenCode version' >&2; exit 1 ;;
esac
curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8787/v1/models | grep -qi 'Nemotron-Labs-Cascade-3'
export OPENCODE_CONFIG="$root/opencode/exo-code.$v.json"
exec "$cli" --agent exo-code -m exo/cascade-3 "$@"
