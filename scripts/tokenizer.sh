#!/bin/sh
# Fetch only the public tokenizer used by the running model.
set -eu
cd "$(dirname "$0")/.."
export LC_ALL=C
mkdir -p .cache
hash=3e2ca77237bf38244493a2cc8259ee308923fe008459f886178a523b981f66f8
verify() {
    if command -v shasum >/dev/null; then
        printf '%s  %s\n' "$hash" "$1" | shasum -a 256 -c -
    else
        printf '%s  %s\n' "$hash" "$1" | sha256sum -c -
    fi
}
if [ -f .cache/tokenizer.json ]; then
    verify .cache/tokenizer.json
    exit
fi
tmp=$(mktemp .cache/tokenizer.XXXXXX)
trap 'rm -f "$tmp"' EXIT
curl -fLsS --proto '=https' --proto-redir '=https' --retry 2 \
    'https://huggingface.co/mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit/resolve/4c140920741482913ea9cc9071387fba1395e226/tokenizer.json' -o "$tmp"
verify "$tmp"
chmod 644 "$tmp"
mv "$tmp" .cache/tokenizer.json
