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
for change in server prefill mixed-rows "$1"; do
    patch -s -d "$temp" -p1 < "$root/patches/$change.patch"
done
if [[ $1 = cuda ]]; then
    patch -s -d "$temp" -p1 < "$root/patches/heat.patch"
    patch -s -d "$temp" -p1 < "$root/patches/hash-read.patch"
    patch -s -d "$temp" -p1 < "$root/patches/staging.patch"
    cp "$root/cuda/staging.hpp" "$temp/"
    cp "$root/cuda/hash_read.hpp" "$temp/"
    cp "$root/cuda/heat.hpp" "$root/third_party/strata/expert_heat.hpp" "$temp/"
    cp "$root/cuda/q4-pages.h" "$root/cuda/adaptive.cuh" "$temp/"
    cat >>"$temp/Makefile" <<'MAKE'

override CFLAGS += -DQ4_ADAPTIVE -I$(CUDA_HOME)/include
override DS4_LINK_LIBS := ../release/libds4_io.a -ldl -lrt $(CUDA_LDLIBS) -L/usr/lib/wsl/lib -lcuda
ds4.o: q4-pages.h
ds4_cuda.o: staging.hpp adaptive.cuh heat.hpp expert_heat.hpp hash_read.hpp
MAKE
else
    patch -s -d "$temp" -p1 < "$root/patches/metal-wide.patch"
    # Keep the original dense kernels available for all other models and controls.
    patch -s -d "$temp" -p1 < "$root/patches/expert-path.patch"
    patch -s -d "$temp" -p1 -o moe-pair.metal < "$root/patches/expert-pair.patch"
    patch -s -d "$temp" -p1 -o dense-cuda-q8.metal < "$root/patches/metal-q8-input.patch"
    echo '' >>"$temp/Makefile"
    echo 'override METAL_LDLIBS += ../release/libds4_metal.a -framework Security' >>"$temp/Makefile"
fi
patch -s -d "$temp" -p1 < "$root/patches/spec.patch"
if [[ $1 = cuda ]]; then
    patch -s -d "$temp" -p1 < "$root/patches/verify-cuda.patch"
fi
for part in dist round verify worker; do
    cp "$root/spec/$part.h" "$temp/rihno_$part.h"
done
cat >>"$temp/Makefile" <<'MAKE'
ds4.o: rihno_verify.h rihno_round.h
ds4_distributed.o: rihno_dist.h rihno_worker.h
MAKE
mv "$temp" "$dest"
echo "Prepared $dest"
