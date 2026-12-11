# Spike (throwaway)

Proof that real XGBoost and LightGBM compile to WebAssembly with Emscripten
and match a native build of the same source. Not product code. Results are
recorded in `docs/superpowers/specs/2026-12-11-fasttree-no-code-boosting-design.md`.

Reproduce (needs `emscripten`, `cmake`, `node`):

```sh
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/dmlc/xgboost.git
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/microsoft/LightGBM.git lightgbm

# XGBoost
emcmake cmake -S xgboost -B build-wasm -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=OFF \
  -DBUILD_STATIC_LIB=ON -DCMAKE_CXX_FLAGS="-fwasm-exceptions -msimd128"
cmake --build build-wasm -j
em++ -O3 -std=c++17 -fwasm-exceptions -msimd128 -Ixgboost/include test_train.cc \
  xgboost/lib/libxgboost.a build-wasm/dmlc-core/libdmlc.a -sALLOW_MEMORY_GROWTH=1 -o test.js
node test.js 20000 100

# LightGBM
emcmake cmake -S lightgbm -B lgb-wasm -DCMAKE_BUILD_TYPE=Release -DUSE_OPENMP=OFF \
  -DBUILD_STATIC_LIB=ON -DBUILD_CLI=OFF -DCMAKE_CXX_FLAGS="-fwasm-exceptions -msimd128"
cmake --build lgb-wasm -j
em++ -O3 -std=c++17 -fwasm-exceptions -msimd128 -Ilightgbm/include test_lgb.cc \
  lightgbm/lib_lightgbm.a -sALLOW_MEMORY_GROWTH=1 -o lgb.js
node lgb.js 20000 100
```

`try.sh` records the failed attempt with `zig c++ -target wasm32-wasi`.
