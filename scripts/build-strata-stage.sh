#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then echo "usage: $0 STRATA_DIR DS4_DIR OUT check|precision|cpu|metal|cuda" >&2; exit 2; fi
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$3"
d=$(cd "$3" && pwd)
mkdir -p "$d/strata/artifact"
cp "$1/engine/include/strata/artifact/"{model_family,gguf_reader}.hpp "$d/strata/artifact/"
cp "$root/strata/deepseek4.hpp" "$d/strata/artifact/"
patch -s -d "$d" -p1 <"$root/patches/strata-deepseek4.patch"
ld=(-Wl,--gc-sections -lpthread -lm)
if [[ $(uname) = Darwin ]]; then ld=(-Wl,-dead_strip); fi
includes=(-I"$2")
if [[ $4 == precision ]]; then
  probe=$(mktemp -d "$d/precision.XXXXXXXX")
  trap 'rm -rf -- "$probe"' EXIT
  cp "$2/ds4.c" "$probe/"
  patch -s -d "$probe" -p1 <"$root/patches/precision-probe.patch"
  includes=(-DRIHNO_PRECISION -I"$probe" -I"$2")
fi
cc -std=gnu11 -O2 -ffp-contract=off -ffunction-sections -fdata-sections "${includes[@]}" -c "$root/strata/attention.c" -o "$d/attention.o"
flags=()
case "$4" in
 check) flags=(-DVERIFY_ONLY) ;;
 precision) flags=(-DVERIFY_ONLY -DRIHNO_PRECISION) ;;
 cpu) flags=(-DDEVICE_CPU) ;;
 metal)
  xcrun clang++ -O2 -std=c++17 -fobjc-arc -c "$root/strata/device.mm" -o "$d/device.o"
  cp "$root/strata/dot.h" "$d/"
  flags=(-DDEVICE_METAL "$d/device.o" -framework Foundation -framework Metal) ;;
 cuda)
  nvcc -arch=sm_120 -O2 --fmad=false -c "$root/strata/device.cu" -o "$d/device.o"
  flags=(-DDEVICE_CUDA "$d/device.o" -L"$(dirname "$(command -v nvcc)")/../lib64" -lcudart) ;;
 *) exit 2;;
esac
if [[ ${RIHNO_DIRECT_READ:-0} == 1 && $(uname) = Linux ]]; then
    flags+=(-DRIHNO_DIRECT_READ)
fi
c++ -std=c++17 -O2 -ffp-contract=off -I"$d" -I"$1/engine/include" "$root/strata/stage.cpp" "$d/attention.o" "${flags[@]}" "${ld[@]}" -o "$d/stage-$4"
