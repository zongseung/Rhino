#!/usr/bin/env bash
# Always unpack a clean, pinned upstream tree. Never edit the supplied checkout.
set -euo pipefail
revision=2c2efbae63e174619c8a5122666f075d78992153
if [[ $# != 2 || ( $1 != cuda && $1 != metal ) ]]; then
    echo "usage: $0 cuda|metal /path/to/ds4" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$root/target"
dest="$root/target/ds4-$1"
if [[ -e "$dest" ]]; then
    echo "Move the previous build out of $dest before preparing a new one." >&2
    exit 1
fi
temp=$(mktemp -d "$root/target/prepare.XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
git -C "$2" archive "$revision" | tar -xf - -C "$temp"
for change in server "$1"; do
    patch -s -d "$temp" -p1 < "$root/patches/$change.patch"
done
if [[ $1 = cuda ]]; then
    cp "$root/cuda/q4-pages.h" "$root/cuda/adaptive.cuh" "$temp/"
    cat >>"$temp/Makefile" <<'MAKE'

override CFLAGS += -DQ4_ADAPTIVE -I$(CUDA_HOME)/include
override DS4_LINK_LIBS := ../release/libds4_io.a -ldl -lrt $(CUDA_LDLIBS) -L/usr/lib/wsl/lib -lcuda
ds4.o: q4-pages.h
ds4_cuda.o: adaptive.cuh
MAKE
else
    echo '' >>"$temp/Makefile"
    echo 'override METAL_LDLIBS += ../release/libds4_metal.a -framework Security' >>"$temp/Makefile"
fi
mv "$temp" "$dest"
echo "Prepared $dest"
