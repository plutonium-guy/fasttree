#!/usr/bin/env bash
# Builds both engines natively and as WASM, runs the parity program on each and
# compares the results. The last line printed is compare.mjs's verdict.
# Run: engine/test/parity.sh
set -euo pipefail

ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ft_parity.XXXXXX")"
trap 'rm -rf "$OUT_DIR"' EXIT

"$ENGINE_DIR/build.sh" native >&2
"$ENGINE_DIR/build.sh" wasm >&2
"$ENGINE_DIR/build-native/ft_parity" > "$OUT_DIR/n.jsonl"
node "$ENGINE_DIR/build-wasm/ft_parity.js" > "$OUT_DIR/w.jsonl"
node "$ENGINE_DIR/test/compare.mjs" "$OUT_DIR/n.jsonl" "$OUT_DIR/w.jsonl"
