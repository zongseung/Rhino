#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
root=$PWD
dest=${EXO_TREE:-"$root/native/exo-1.0.71"}/src/exo/api
test -f "$dest/tool_budget.py" || { echo "Only for legacy installs. Run scripts/prepare.py --legacy-tools first" >&2; exit 1; }
export PYO3_PYTHON=${PYO3_PYTHON:-"$root/native/py/bin/python3.13"}
cd token-budget
cargo build --locked --release
cp "${CARGO_TARGET_DIR:-target}/release/libexo_tool_budget.dylib" "$dest/exo_tool_budget.so.new"
mv "$dest/exo_tool_budget.so.new" "$dest/exo_tool_budget.so"
