#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_HOME:?Set CUDA_HOME to your CUDA toolkit directory}"
inc=(-Itarget/ds4-cuda "-I$CUDA_HOME/include")
libs=(-L/usr/lib/wsl/lib -lcuda "-L$CUDA_HOME/lib64" -lcudart -lpthread -ldl)
cc -std=c99 -O2 "${inc[@]}" cuda/page-test.c "${libs[@]}" -o target/page-test
cc -std=c99 -O2 "${inc[@]}" -c cuda/banks.c -o target/banks.o
c++ -std=c++17 -O2 "${inc[@]}" cuda/adaptive-test.cpp target/banks.o \
    target/release/libds4_io.a "${libs[@]}" -o target/replay
