#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 ]]; then echo "usage: $0 STRATA_DIR DS4_DIR MODEL LAYER..." >&2; exit 2; fi
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$root/target"
d=$(mktemp -d "$root/target/flash.XXXXXXXX")
trap 'rm -rf "$d"' EXIT
mkdir -p "$d/strata/artifact"
cp "$1/engine/include/strata/artifact/"{model_family,gguf_reader}.hpp "$d/strata/artifact/"
cp "$root/strata/deepseek4.hpp" "$d/strata/artifact/"
patch -s -d "$d" -p1 <"$root/patches/strata-deepseek4.patch"
ld=-Wl,--gc-sections
if [[ $(uname) = Darwin ]]; then ld=-Wl,-dead_strip; fi
cc -std=gnu11 -O1 -ffp-contract=off -ffunction-sections -fdata-sections -I"$2" -c "$root/strata/reference.c" -o "$d/ref.o"
c++ -std=c++17 -O2 -ffp-contract=off -I"$d" -I"$1/engine/include" "$root/strata/test.cpp" "$d/ref.o" "$ld" -o "$d/check"
# Exercise the parser on small private copies. Never mutate model weights.
python3 - "$3" "$d" <<'PY'
import pathlib, sys, struct
with open(sys.argv[1], 'rb') as src:
    header=src.read(16 << 20)
out=pathlib.Path(sys.argv[2])
(out/'short').write_bytes(header)
key=b'deepseek4.expert_count'
i=header.index(key)+len(key)
if struct.unpack_from('<II', header, i) != (4,256):
    raise ValueError("unexpected expert_count encoding")
(out/'invalid').write_bytes(header[:i+4]+struct.pack('<I',255)+header[i+8:])
(out/'oversized').write_bytes(header[:8]+b'\xff'*8+header[16:])
PY
reject() {
    if "$d/check" "$d/$1" 0 >"$d/error" 2>&1 || ! grep -Fq "$2" "$d/error"; then
        cat "$d/error" >&2
        exit 1
    fi
}
reject short 'invalid or truncated tensor'
reject invalid 'invalid deepseek4.expert_count'
reject oversized 'oversized GGUF directory'
echo 'rejected truncated model, invalid expert count and oversized directory'
"$d/check" "${@:3}"
