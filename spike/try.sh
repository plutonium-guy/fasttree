#!/bin/bash
# THROWAWAY SPIKE: compile given files to wasm32-wasi with zig c++, print errors.
cd "$(dirname "$0")"
mkdir -p obj
F="-target wasm32-wasi -std=c++17 -O2 -Ixgboost/include -Ixgboost/dmlc-core/include -Ixgboost/src \
 -DDMLC_LOG_STACK_TRACE=0 -DDMLC_USE_CXX11=1 \
 -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_PROCESS_CLOCKS $EXTRA"
for f in "$@"; do
  echo "=== $f"
  zig c++ $F -c "$f" -o obj/t.o 2>&1 | grep -E "error|fatal" | head -${N:-8}
done
