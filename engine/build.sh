#!/usr/bin/env bash
# Build the fasttree engine.
#   engine/build.sh wasm    -> engine/build-wasm/ (fasttree + ft_parity.js),
#                              copies fasttree.js + fasttree.wasm to web/src/engine/gen/,
#                              then builds wasm-mt as well (the page needs both)
#   engine/build.sh wasm-mt -> engine/build-wasm-mt/ (fasttree-mt: OpenMP over pthreads),
#                              copies fasttree-mt.js + fasttree-mt.wasm to web/src/engine/gen/
#   engine/build.sh native  -> engine/build-native/ (ftshim + ft_parity)
set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$ENGINE_DIR")"
GEN_DIR="$REPO_DIR/web/src/engine/gen"

usage() {
  echo "usage: $0 wasm|wasm-mt|native" >&2
  exit 2
}

[[ $# -eq 1 ]] || usage

case "$1" in
  wasm)
    BUILD_DIR="$ENGINE_DIR/build-wasm"
    emcmake cmake -G Ninja -S "$ENGINE_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$BUILD_DIR" --target fasttree ft_parity
    mkdir -p "$GEN_DIR"
    cp "$BUILD_DIR/fasttree.js" "$BUILD_DIR/fasttree.wasm" "$GEN_DIR/"
    echo "wrote $GEN_DIR/fasttree.js and fasttree.wasm"
    "$0" wasm-mt
    ;;
  wasm-mt)
    BUILD_DIR="$ENGINE_DIR/build-wasm-mt"
    emcmake cmake -G Ninja -S "$ENGINE_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DFT_THREADS=ON
    cmake --build "$BUILD_DIR" --target fasttree
    mkdir -p "$GEN_DIR"
    cp "$BUILD_DIR/fasttree-mt.js" "$BUILD_DIR/fasttree-mt.wasm" "$GEN_DIR/"
    echo "wrote $GEN_DIR/fasttree-mt.js and fasttree-mt.wasm"
    ;;
  native)
    BUILD_DIR="$ENGINE_DIR/build-native"
    cmake -G Ninja -S "$ENGINE_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$BUILD_DIR"
    echo "built $BUILD_DIR"
    ;;
  *)
    usage
    ;;
esac
