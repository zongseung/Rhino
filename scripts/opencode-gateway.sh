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
# Accept "2.6.7", "v2.6.7" and "opencode v2.6.7".
version=$("$cli" --version)
version=${version#opencode }
case "${version#v}" in
    1.*) v=v1; flags=(--agent exo-code -m exo/cascade-3) ;;
    # 2.x selects the agent with default_agent. Its shared background service
    # ignores this session's OPENCODE_CONFIG, so use a private server.
    2.*) v=v2; flags=(--standalone) ;;
    *) echo "Unsupported OpenCode version: $version" >&2; exit 1 ;;
esac
curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8787/v1/models | grep -qi 'Nemotron-Labs-Cascade-3' ||
    { echo 'The gateway on port 8787 did not list Cascade 3. Run scripts/macbook.sh check.' >&2; exit 1; }
export OPENCODE_CONFIG="$root/opencode/exo-code.$v.json"
exec "$cli" "${flags[@]}" "$@"
