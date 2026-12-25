#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
deps=${EXO_DEPENDENCIES:-"$PWD/native"}
py=${PYTHON:-"$deps/py/bin/python3.13"}
export PYTHONPATH="${EXO_TREE:-$PWD/native/exo-1.0.71}/src:$deps/lm:$deps/early:$deps/base"
export EXO_MODELS_READ_ONLY_DIRS="${EXO_MODELS_READ_ONLY_DIRS:-$HOME/.exo/models}"
export EXO_OFFLINE=true HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export EXO_DASHBOARD_DIR="${EXO_DASHBOARD_DIR:-/Applications/EXO.app/Contents/Resources/exo/_internal/dashboard}"
EXO_HOME=$(mktemp -d)
export EXO_HOME
trap 'rmdir "$EXO_HOME" 2>/dev/null || true' EXIT
if [[ "${NEMOTRON_LEGACY_TOOLS:-0}" == 1 ]]; then
    (cd context-mode && node exo/check.mjs)
    "$py" tests/tools.py
    "$py" tests/legacy.py
fi
"$py" tests/cache.py
"$py" tests/cancel.py
