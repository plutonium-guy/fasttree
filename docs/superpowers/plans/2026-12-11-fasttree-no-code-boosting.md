# fasttree No-Code Boosting Implementation Plan

Status: built; kept as history. The README describes what is current.

## Changes since this design (2026-12-14)

- **Threads.** A second module, `fasttree-mt.wasm` (OpenMP over pthreads, `engine/build.sh wasm-mt`, CMake option `FT_THREADS`), is used when the page is cross-origin isolated. `web/public/sw.js` adds the two headers on GitHub Pages, so the first visit reloads once. Threads per model follow the data size; the option "Same result on every computer" caps a run at 4 cores. `engine/build.sh wasm` builds both modules (about 5.9 MB and 6.6 MB). The statements below that the engine is single-threaded, has no OpenMP, or is one module are no longer true. Models still run on one thread when the page is not isolated.
- **Search.** After the default settings, known-good "warm" settings are tried first (`web/src/tuner/warm.ts`), so the first 10 trials are not all random. Early stopping waits `5 / learning rate` rounds, between 20 and 100 (not a fixed 50). XGBoost also searches `max_bin` (63 to 255; nine parameters), LightGBM `max_bin` (63 or 255). Above 50,000 rows early trials use a quarter of the rows and only the best quarter run on all rows (`web/src/tuner/fidelity.ts`). Up to three helper workers run trials in parallel.
- **Validation.** 20% of rows (200 or more) are set aside before the search as a final check; the validation rule below applies to the remaining 80%, and the leaderboard shows both. Final models are refit on all rows.
- **Scope.** Also built: several labels, forecasting, a mix of both libraries, correction of chances, weights, monotone rules, hand-set settings, made and joined columns, date parts and simple text features. The Non-goals about time series and date or text features no longer hold. Settings searched and chosen are in the Details tab, not an "Advanced" disclosure. Effort labels are "30 seconds", "2 minutes", "10 minutes"; importance shows 6 columns.
- **Models.** Model file `formatVersion` 2 adds `members` (several seeds of one library, averaged in probability space); version 1 still loads. One-file page for a model (`web/src/model/page.ts`). Shim also has row subsets, weights, contributions and `ft_set_threads`.
- **Toolchain.** Emscripten 7.0.5 in CI and docs; XGBoost v3.4.2 and LightGBM v4.7.0 are the pins. CI also runs a parity job and a speed gate (`npm run profile:check`); an accuracy benchmark is `npm run quality`.
- **Where the truth is.** The README describes what is built. This file is the first design only.
- **Plan files.** The file map and task outputs below are out of date: there is no `ColumnsStep.tsx` (see `web/src/ui/Setup.tsx`), no `web/e2e/fixtures/` (fixtures are in `web/e2e/data.ts`), no `web/scripts/export_models.mjs` (see `export_models.test.ts` and `python_check.sh`), and many files are not listed (for example `web/src/model/page.ts`, `python.ts`, `open.ts`, `web/src/tuner/helper.ts`, `finish.ts`, `warm.ts`, `fidelity.ts`). The protocol and engine types have grown (`multilabel`, `forecast`, `predictOne`, `whatIf`, `compare`, `restoreModels`, `contrib`, `uploadMatrix`, `setThreads`). The plan's tests for `SPACES` and `DEFAULTS` would need `max_bin`. The Python check uses `xgboost==3.4.1` (no 3.4.2 on PyPI). CI does not run the browser end-to-end tests or the Python check; they are run by hand.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A static web page where a person drops a CSV, picks a target and columns, and gets tuned XGBoost and LightGBM models trained in the browser, which they can download and use to predict on a new CSV.

**Architecture:** The original XGBoost and LightGBM C++ sources are compiled unmodified with Emscripten into one WebAssembly module behind a thin C shim (`engine/`). A TypeScript app (`web/`) runs that module in a Web Worker together with CSV handling and an Optuna-style tuner (TPE + median pruner); a Preact UI talks to the worker by messages only.

**Tech Stack:** Emscripten 7.0.5, CMake, Ninja, XGBoost v3.4.2, LightGBM v4.7.0, TypeScript 7, Vite 8, Preact 11, PapaParse 5, Vitest 5, Playwright 1.66, Node 24.

**Spec:** `docs/superpowers/specs/2026-12-11-fasttree-no-code-boosting-design.md`. Read it before any task. `spike/` holds working throwaway examples of the Emscripten builds and of both libraries' C APIs (`spike/README.md`, `spike/test_train.cc`, `spike/test_lgb.cc`); read them, do not build on them.

## Global Constraints

- Upstream sources are git submodules pinned to `v3.4.2` (XGBoost) and `v4.7.0` (LightGBM) and are never edited.
- Compile and link flags for WASM: `-fwasm-exceptions -msimd128`. Never `-mrelaxed-simd`. The plain module has no pthreads and no OpenMP (`USE_OPENMP=OFF`); a second, threaded module was added later (see the changes at the top).
- Every booster is created with single-thread, deterministic settings (the engine later raises the thread count in the threaded module): XGBoost `nthread=1 tree_method=hist verbosity=0`; LightGBM `num_threads=1 deterministic=true force_row_wise=true verbosity=-1 feature_pre_filter=false`.
- No Rust, no Zig, no CatBoost, no server, no network calls with user data.
- The UI thread never imports the WASM module; only the worker does.
- The shim holds no algorithm logic. Each shim call maps onto the libraries' own C API calls.
- Browsers: current desktop Chrome, Edge, Firefox, Safari. One build.
- All randomness in TypeScript goes through the seeded `Rng` from Task 6. Default seed `42`.
- Engines are shown under their real names with versions: `XGBoost 3.4.2`, `LightGBM 4.7.0`.
- Commit after every task. Commit messages end with the repo's attribution trailer if one is configured.

## Review Focus

1. CSV that is not plain: UTF-8 BOM, CRLF line ends, quoted cells containing commas or newlines, `;` or tab as delimiter. Expected: parsed the same as the clean equivalent. (Test in Task 4.)
2. Messy numbers: cells with surrounding spaces, `1e5`, `-`, `inf`, `Infinity`, or text in an otherwise numeric column at predict time. Expected: spaces trimmed, exponent parsed, the rest treated as missing and counted; never `NaN` in the target. (Tests in Tasks 4, 5, 8.)
3. Bad headers: empty names and duplicates. Expected: empty becomes `column_N` (1-based position), duplicates get `_2`, `_3`; nothing crashes and names stay unique in the model file. (Test in Task 4.)
4. A model file that is not ours: truncated JSON, another JSON file, a wrong `format` version, an engine name we do not know. Expected: one plain error message, page still usable. (Test in Task 8.)
5. A class with too few rows to split: a class with one row under hold-out, or fewer rows than folds under cross-validation. Expected: training refuses to start with a message naming the class and its row count. (Test in Task 5.)

---

## File Structure

```
engine/
  CMakeLists.txt            builds shim + both libs; targets: fasttree (wasm), ft_parity (native+wasm)
  build.sh                  `build.sh wasm` | `build.sh native`
  src/ft_api.h              the C interface (below)
  src/ft_xgboost.cc         XGBoost half of the shim
  src/ft_lightgbm.cc        LightGBM half of the shim
  src/ft_common.cc          error string, param splitting, dispatch
  test/parity.cc            trains fixed cases through ft_api.h, prints JSON lines
  test/compare.mjs          compares native vs wasm JSON lines
  third_party/xgboost       submodule @ v3.4.2
  third_party/lightgbm      submodule @ v4.7.0
web/
  package.json, tsconfig.json, vite.config.ts, index.html
  src/engine/engine.ts      typed wrapper over the WASM module
  src/engine/gen/           build output fasttree.js + fasttree.wasm (gitignored)
  src/data/csv.ts           parse CSV to a column table
  src/data/detect.ts        column kinds, task detection
  src/data/encode.ts        schema, matrix encoding, category maps
  src/data/split.ts         hold-out and k-fold splits
  src/tuner/rng.ts          seeded RNG
  src/tuner/spaces.ts       search spaces, defaults, engine param strings
  src/tuner/tpe.ts          TPE sampler
  src/tuner/pruner.ts       median pruner
  src/tuner/metrics.ts      MAE, R², accuracy, AUC
  src/tuner/trial.ts        run one trial round by round
  src/tuner/tune.ts         budget scheduler, refit
  src/model/modelFile.ts    .fasttree.json build / parse / validate
  src/model/predict.ts      predict on a table, build output CSV
  src/worker/protocol.ts    message types
  src/worker/worker.ts      worker entry
  src/worker/client.ts      UI-side wrapper, restart on crash
  src/ui/App.tsx + steps    screens
  tests/…                   Vitest unit tests mirror src/
  e2e/train-predict.spec.ts Playwright
  scripts/python_check.py   loads raw models in pip xgboost/lightgbm
NOTICE                      upstream licence notices
```

---

## Stage 1: Engine

### Task 1: Pinned sources and a WASM module that reports versions

**Files:**
- Create: `engine/CMakeLists.txt`, `engine/build.sh`, `engine/src/ft_api.h`, `engine/src/ft_common.cc`, `engine/test/version.mjs`, `NOTICE`
- Modify: `.gitignore` (add `engine/build-*/`, `web/src/engine/gen/`)
- Submodules: `engine/third_party/xgboost` @ `v3.4.2` (recursive, for `dmlc-core`), `engine/third_party/lightgbm` @ `v4.7.0` (recursive)

**Interfaces:**
- Produces: `const char* ft_engine_version(int engine)` returning `"3.4.2"` for `0` and `"4.7.0"` for `1`; `engine/build.sh wasm` writes `web/src/engine/gen/fasttree.js` and `fasttree.wasm`; `engine/build.sh native` writes `engine/build-native/`.

- [ ] **Step 1:** Add both submodules at the pinned tags. Verify: `git -C engine/third_party/xgboost describe --tags` prints `v3.4.2`; same for LightGBM `v4.7.0`.
- [ ] **Step 2:** Write `engine/test/version.mjs`: imports `../../web/src/engine/gen/fasttree.js`, calls `ft_engine_version(0)` and `(1)` via `UTF8ToString`, asserts `"3.4.2"` and `"4.7.0"`, exits non-zero otherwise. Run `node engine/test/version.mjs`; expected: fails, module not found.
- [ ] **Step 3:** Write `engine/CMakeLists.txt`. `add_subdirectory` both libraries with `USE_OPENMP=OFF BUILD_STATIC_LIB=ON` and LightGBM `BUILD_CLI=OFF`; shim library `ftshim` from `src/*.cc`; under Emscripten an executable `fasttree` linking `ftshim`, `xgboost`, `dmlc`, `_lightgbm`, and LightGBM's `nanoarrow_static`. Link flags: `-sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPF32,HEAPF64,UTF8ToString,stringToNewUTF8,lengthBytesUTF8 --no-entry -O3` plus `-sEXPORTED_FUNCTIONS` listing `_malloc`, `_free`, and every `ft_*` function in `ft_api.h`. `ft_engine_version` reads the libraries' own version macros/calls (`XGBoostVersion`, `LGBM_GetLibraryVersion` or the version header), not a hard-coded string.
- [ ] **Step 4:** Write `engine/build.sh` (`wasm`: `emcmake cmake -G Ninja -B engine/build-wasm`, build, copy outputs to `web/src/engine/gen/`; `native`: plain `cmake -G Ninja -B engine/build-native`).
- [ ] **Step 5:** Run `engine/build.sh wasm && node engine/test/version.mjs`. Expected: exit 0. If the two libraries fail to link into one module (duplicate symbols), stop and report; the spec's fallback is two modules behind the same interface and that changes Task 3.
- [ ] **Step 6:** Write `NOTICE` with the Apache-2.0 notice for XGBoost and the MIT licence text for LightGBM, copied from the submodules' `LICENSE` files.
- [ ] **Step 7:** Commit.

### Task 2: The shim API, with native-vs-WASM parity tests

**Files:**
- Modify: `engine/src/ft_api.h`, `engine/src/ft_common.cc`, `engine/CMakeLists.txt` (add `ft_parity` target for both native and wasm)
- Create: `engine/src/ft_xgboost.cc`, `engine/src/ft_lightgbm.cc`, `engine/test/parity.cc`, `engine/test/compare.mjs`

**Interfaces:**
- Produces (`ft_api.h`, all `extern "C"`, every `int` return is `0` ok / `-1` error with message in `ft_last_error()`; no call may trap or throw across the boundary):

```c
enum { FT_XGBOOST = 0, FT_LIGHTGBM = 1 };
typedef struct FtDataset FtDataset;
typedef struct FtBooster FtBooster;

const char* ft_last_error(void);
const char* ft_engine_version(int engine);

/* data: row-major rows*cols float32, NaN = missing. labels may be NULL (predict-only).
   cat_idx: column indexes holding integer category codes. reference: the training
   dataset when creating a validation dataset (NULL otherwise). The shim copies what it needs;
   the caller may free data/labels after the call returns. */
int ft_dataset_create(int engine, const float* data, int rows, int cols,
                      const float* labels, const int* cat_idx, int n_cat,
                      const FtDataset* reference, FtDataset** out);
void ft_dataset_free(FtDataset*);

/* params: "key=value" pairs separated by '\n', in the engine's own parameter names. */
int ft_booster_create(int engine, const FtDataset* train, const char* params, FtBooster** out);
int ft_booster_set_valid(FtBooster*, const FtDataset* valid);
int ft_booster_update(FtBooster*);                       /* one boosting round */
int ft_booster_eval(FtBooster*, double* out);            /* first eval metric on the valid set */
int ft_booster_num_outputs(const FtBooster*, int* out);  /* 1, or number of classes */
/* num_iteration: 0 = all rounds. out: rows*num_outputs doubles, row-major.
   Regression: value. Binary: P(class 1). Multiclass: one probability per class. */
int ft_booster_predict(FtBooster*, const FtDataset* data, int num_iteration,
                       double* out, int out_len);
int ft_booster_importance_gain(FtBooster*, double* out, int cols);
/* Native model text: XGBoost JSON / LightGBM text. Pointer valid until next call on this booster. */
int ft_booster_save(FtBooster*, const char** out, int* out_len);
int ft_booster_load(int engine, const char* buf, int len, FtBooster** out);
void ft_booster_free(FtBooster*);
```

- [ ] **Step 1:** Write `engine/test/parity.cc`. Synthetic data from the xorshift64 generator in `spike/test_train.cc` (seed `88172645463325252`), 5,000 rows x 10 columns, column 3 has 5% `NaN`. Cases, each run for both engines, 50 rounds, 80/20 split by row index: `regression`, `binary`, `multiclass3` (3 classes), and each again with column 5 replaced by a 12-level categorical passed in `cat_idx` (six cases x two engines). Params: the Global Constraints settings plus objective/metric (`reg:squarederror`+`rmse`, `binary:logistic`+`logloss`, `multi:softprob`+`mlogloss`+`num_class=3`; LightGBM `regression`+`rmse`, `binary`+`binary_logloss`, `multiclass`+`multi_logloss`+`num_class=3`), `seed=42`, subsample/`bagging_fraction` `0.8` (`bagging_freq=1`). For each case print one JSON line: `{"case","engine","metric":<ft_booster_eval after round 50>,"model_fnv1a":"<hex>","num_outputs":N,"preds":[first 300 prediction values, %.9g],"importance":[...],"reload_max_abs_diff":<max |pred - pred after save+load into a new booster|>}`. Also one line `{"case":"error","msg":"..."}` from calling `ft_booster_create` with `params="objective=not_a_real_objective"`, asserting return `-1` and a non-empty `ft_last_error()`.
- [ ] **Step 2:** Write `engine/test/compare.mjs <native.jsonl> <wasm.jsonl>`. Fails unless: same set of cases; `reload_max_abs_diff <= 1e-9` on both sides; every `metric` finite; LightGBM cases have equal `model_fnv1a` and exactly equal `preds`; XGBoost cases have `preds` equal within `1e-6` absolute; `num_outputs` is `1`, `1`, `3` for the three tasks; the error case is present on both sides.
- [ ] **Step 3:** Run both builds; expected: link failure, shim functions undefined.
- [ ] **Step 4:** Implement the shim. XGBoost: `XGDMatrixCreateFromMat` + `label`; categorical columns via `XGDMatrixSetStrFeatureInfo(..., "feature_type", ...)` with `"c"`/`"q"`; `XGBoosterUpdateOneIter`; eval by parsing the number after the last `:` in `XGBoosterEvalOneIter`'s string; predict via `XGBoosterPredictFromDMatrix` with `iteration_end`; importance via `XGBoosterFeatureScore` with `importance_type=gain` mapped onto column indexes; save/load via `XGBoosterSaveModelToBuffer` (`{"format":"json"}`) / `XGBoosterLoadModelFromBuffer`. LightGBM: `LGBM_DatasetCreateFromMat` with `categorical_feature=` in the dataset params and `reference`; `LGBM_BoosterAddValidData`; `LGBM_BoosterUpdateOneIter`; `LGBM_BoosterGetEval(…, 1, …)`; `LGBM_BoosterPredictForMat` (the dataset keeps its own copy of the matrix for this); `LGBM_BoosterFeatureImportance` with gain; `LGBM_BoosterSaveModelToString` / `LGBM_BoosterLoadModelFromString`. Wrap every call body in `try/catch(...)` that records the message.
- [ ] **Step 5:** Run `engine/build.sh native && engine/build.sh wasm && engine/build-native/ft_parity > /tmp/n.jsonl && node engine/build-wasm/ft_parity.js > /tmp/w.jsonl && node engine/test/compare.mjs /tmp/n.jsonl /tmp/w.jsonl`. Expected: `parity ok: 12 cases`.
- [ ] **Step 6:** If XGBoost categorical training needs a parameter beyond feature types on v3.4.2, set it inside the shim's dataset/booster creation (not in callers) and note it in a comment. Re-run Step 5.
- [ ] **Step 7:** Commit.

---

## Stage 2: Data and tuner (Node-testable TypeScript)

### Task 3: Web project and the typed engine wrapper

**Files:**
- Create: `web/package.json`, `web/tsconfig.json`, `web/vite.config.ts`, `web/index.html`, `web/src/engine/engine.ts`, `web/tests/engine/engine.test.ts`

**Interfaces:**
- Consumes: `web/src/engine/gen/fasttree.js` (Task 1), `ft_*` functions (Task 2).
- Produces:

```ts
export type EngineName = 'xgboost' | 'lightgbm';
export class EngineError extends Error {}
export interface Engine {
  version(engine: EngineName): string;
  createDataset(engine: EngineName, x: Float32Array, rows: number, cols: number,
                y: Float32Array | null, catIdx: number[], reference?: Dataset): Dataset;
  createBooster(engine: EngineName, train: Dataset, params: Record<string, string | number>): Booster;
  loadBooster(engine: EngineName, modelText: string): Booster;
}
export interface Dataset { readonly rows: number; readonly cols: number; free(): void; }
export interface Booster {
  setValid(valid: Dataset): void;
  update(): void;
  evalValid(): number;
  numOutputs(): number;
  predict(data: Dataset, numIteration?: number): Float64Array; // rows * numOutputs
  importanceGain(cols: number): Float64Array;
  save(): string;
  free(): void;
}
export function loadEngine(): Promise<Engine>;
```

- [ ] **Step 1:** Scaffold `web/` (Vite + Preact + TypeScript strict, Vitest with `environment: 'node'`, scripts `dev`, `build`, `test`, `e2e`). Dependencies: `preact`, `papaparse`; dev: `vite`, `@preact/preset-vite`, `typescript`, `vitest`, `@types/papaparse`, `@playwright/test`.
- [ ] **Step 2:** Write `engine.test.ts`: for each engine, build a 500x4 regression set where `y = 2*x0 + noise` (seeded), train 30 rounds with a 100-row valid set; assert `evalValid()` after round 30 is lower than after round 1; `predict` length is `rows`; `loadBooster(save())` predicts identically (max abs diff `<= 1e-9`); `importanceGain(4)` has its maximum at index 0; `createBooster` with `{objective: 'nope'}` throws `EngineError` with a non-empty message; after `free()` on 200 datasets in a loop the module's heap size has not grown by more than 16 MB.
- [ ] **Step 3:** Run `npm test -- engine`; expected: fails, `loadEngine` not defined.
- [ ] **Step 4:** Implement `engine.ts`: copies typed arrays into the WASM heap with `_malloc`, calls the shim, frees temporaries in `finally`, turns `-1` into `EngineError(ft_last_error())`. `params` become `key=value\n`.
- [ ] **Step 5:** Run `npm test -- engine`; expected: pass.
- [ ] **Step 6:** Commit.

### Task 4: CSV parsing, column kinds, task detection

**Files:**
- Create: `web/src/data/csv.ts`, `web/src/data/detect.ts`, `web/tests/data/csv.test.ts`, `web/tests/data/detect.test.ts`

**Interfaces:**
- Produces:

```ts
export interface Table { headers: string[]; columns: string[][]; rows: number; }
export class CsvError extends Error {}
export function parseCsv(input: string | File): Promise<Table>;

export type ColumnKind = 'numeric' | 'categorical' | 'skip';
export interface ColumnInfo { name: string; kind: ColumnKind; reason: string; distinct: number; missing: number; }
export function isMissing(cell: string): boolean;          // '', 'NA', 'N/A', 'NaN', 'null', 'None' (case-insensitive, trimmed)
export function parseNumber(cell: string): number;         // NaN when missing or not a finite number
export function detectColumns(t: Table): ColumnInfo[];

export type Task = 'regression' | 'binary' | 'multiclass';
export type TaskDetection =
  | { ok: true; task: Task; alternatives: Task[]; classLabels: string[] }
  | { ok: false; error: string };
export function detectTask(targetCells: string[]): TaskDetection;
export function sizeWarning(rows: number, bytes: number): string | null; // >500_000 rows or >200 MB
```

- [ ] **Step 1:** Write `csv.test.ts`. Assertions: a clean 3x2 CSV gives the expected headers and columns; the same content with a UTF-8 BOM, with CRLF, with `;` delimiter, with tab delimiter, and with a quoted cell `"a, b\nc"` each parse to the same shape and values; headers `['', 'x', 'x', 'x']` become `['column_1', 'x', 'x_2', 'x_3']`; header-only file, single-column file, and a file whose rows have differing cell counts each reject with `CsvError` whose message says which problem; trailing empty line is ignored.
- [ ] **Step 2:** Write `detect.test.ts`. `parseNumber`: `' 3 '`→3, `'1e5'`→100000, `'-'`, `'inf'`, `'Infinity'`, `'abc'`, `''`, `'NA'` → `NaN`. `detectColumns` (1,000-row fixtures): floats → numeric; text with 4 values → categorical; whole numbers with 10 distinct values → categorical, with 11 → numeric; text unique per row → skip (reason mentions ID); text with 256 distinct values → skip (too many categories), with 255 → categorical; single value → skip (constant); ISO dates `2024-01-31` in ≥90% of cells → skip (date). `detectTask`: `['yes','no',…]` → binary, labels sorted `['no','yes']`; `[0,1,…]` → binary with `alternatives` including regression; text with 3 values → multiclass; text with 51 values → `ok:false`, error mentions ID or free text; whole numbers 1–5 → multiclass with `alternatives: ['regression']`; whole numbers with 11 distinct values → regression; floats → regression; one distinct value → `ok:false`. Missing target cells are ignored by detection. `sizeWarning(500_001, 0)` and `sizeWarning(10, 200*1024*1024+1)` are non-null; `sizeWarning(500_000, 1)` is null.
- [ ] **Step 3:** Run `npm test -- data`; expected: fail.
- [ ] **Step 4:** Implement with PapaParse (`header: false`, `skipEmptyLines: true`, delimiter auto-detect, `worker: false`), storing data column-wise. Detection order for a column: constant → date → numeric (≥95% of non-missing cells parse as numbers; then whole-number ≤10-distinct rule) → text rules (ID-like when distinct > 50% of non-missing rows and > 50; >255 distinct → skip) → categorical.
- [ ] **Step 5:** Run `npm test -- data`; expected: pass.
- [ ] **Step 6:** Commit.

### Task 5: Encoding and splits

**Files:**
- Create: `web/src/data/encode.ts`, `web/src/data/split.ts`, `web/tests/data/encode.test.ts`, `web/tests/data/split.test.ts`

**Interfaces:**
- Consumes: `Table`, `ColumnKind`, `Task`, `isMissing`, `parseNumber` (Task 4); `Rng` (Task 6 — do Task 6 Step for `rng.ts` first, or implement `rng.ts` here; it is specified in Task 6's Interfaces).
- Produces:

```ts
export interface FeatureSpec { name: string; kind: 'numeric' | 'categorical'; categories?: string[]; }
export interface Schema { target: string; task: Task; classLabels: string[]; features: FeatureSpec[]; }
export interface Encoded { x: Float32Array; y: Float32Array; rows: number; cols: number; catIdx: number[]; droppedRows: number; }
export class DataError extends Error {}
export function buildSchema(t: Table, target: string, task: Task, features: { name: string; kind: 'numeric' | 'categorical' }[]): Schema;
export function encodeTraining(t: Table, s: Schema): Encoded;
export function encodeFeatures(t: Table, s: Schema): { x: Float32Array; rows: number; cols: number; catIdx: number[]; unseenCategories: number; unparsedNumbers: number };
export function takeRows(e: Encoded, idx: Int32Array): { x: Float32Array; y: Float32Array; rows: number };

export interface Fold { train: Int32Array; valid: Int32Array; }
export function makeSplits(y: Float32Array, task: Task, rng: Rng): Fold[]; // rows < 2000 → 5 folds, else one 80/20 fold
```

- [ ] **Step 1:** Write `encode.test.ts`. Categories are the sorted distinct non-missing training values; code = index; missing → `NaN`. Regression `y` is the parsed number; classification `y` is the index into `classLabels` (sorted distinct target values as text). Rows with a missing or unparseable target are dropped and counted in `droppedRows`; `y` never contains `NaN`. `encodeFeatures`: columns matched by name regardless of order; extra columns ignored; a missing feature column throws `DataError` naming it; an unseen category → `NaN` and counted in `unseenCategories`; text in a numeric column → `NaN` and counted in `unparsedNumbers`; `catIdx` lists the positions of categorical features.
- [ ] **Step 2:** Write `split.test.ts`. 1,999 rows → 5 folds whose valid sets partition all rows; 2,000 rows → 1 fold with 400 valid rows; classification folds are stratified (each class's share in every valid set within one row of proportional); same seed → identical folds, different seed → different; a class with 1 row at 2,000 rows throws `DataError` whose message contains the class index and `1`; a class with 4 rows at 500 rows (5 folds) throws likewise.
- [ ] **Step 3:** Run; expected: fail. **Step 4:** Implement. **Step 5:** Run `npm test -- data`; expected: pass.
- [ ] **Step 6:** In `makeSplits` callers will need label text for the error; export `describeSplitError(e: DataError, classLabels: string[]): string` that replaces the class index with its label, and test it.
- [ ] **Step 7:** Commit.

### Task 6: RNG, search spaces, TPE sampler, median pruner

**Files:**
- Create: `web/src/tuner/rng.ts`, `web/src/tuner/spaces.ts`, `web/src/tuner/tpe.ts`, `web/src/tuner/pruner.ts`, tests under `web/tests/tuner/`

**Interfaces:**
- Produces:

```ts
export class Rng { constructor(seed: number); next(): number /* [0,1) */; int(n: number): number; normal(): number; shuffle(a: Int32Array): void; }

export interface ParamSpec { name: string; type: 'float' | 'int'; low: number; high: number; log: boolean; }
export type Params = Record<string, number>;
export const SPACES: Record<EngineName, ParamSpec[]>;
export const DEFAULTS: Record<EngineName, Params>;
export function engineParams(engine: EngineName, task: Task, numClass: number, p: Params, seed: number): Record<string, string | number>;

export interface FinishedTrial { params: Params; value: number; /* lower is better */ curve: number[]; /* metric per round */ }
export function suggest(space: ParamSpec[], history: FinishedTrial[], rng: Rng): Params;
export function shouldPrune(history: FinishedTrial[], round: number, value: number): boolean;
```

- [ ] **Step 1:** Tests for `spaces.ts`. `SPACES` matches the spec's Search spaces section exactly (names, bounds, log flags; `max_depth`, `num_leaves`, `min_data_in_leaf` are `int`). `DEFAULTS.xgboost = {eta: 0.3, max_depth: 6, min_child_weight: 1, subsample: 1, colsample_bytree: 1, lambda: 1, alpha: 0, gamma: 0}`; `DEFAULTS.lightgbm = {learning_rate: 0.1, num_leaves: 31, min_data_in_leaf: 20, feature_fraction: 1, bagging_fraction: 1, lambda_l1: 0, lambda_l2: 0}` (the libraries' defaults; values outside a log range's lower bound are allowed for defaults only). `engineParams` adds the Global Constraints settings, the objective and metric for the task (same names as Task 2 Step 1), `num_class` only for multiclass, `bagging_freq=1` for LightGBM, and the seed.
- [ ] **Step 2:** Tests for `tpe.ts`. With fewer than 10 history entries `suggest` returns a uniform (log-uniform where `log`) sample inside bounds; ints are integers. With ≥10 entries: good set = best 20% (at least 1), 24 candidates drawn from the good-set Parzen estimator, returned candidate maximises `l(x)/g(x)`. Behavioural test: minimising `f(a,b) = (log10(a)+2)^2 + (b-0.7)^2` over `a∈[1e-4,1] log, b∈[0,1]`, median best value after 60 trials across 20 seeds is lower for `suggest` than for pure random sampling. Determinism: same seed and history → same suggestion.
- [ ] **Step 3:** Tests for `pruner.ts`. Fewer than 5 history entries → never prune; only checked when `round % 10 === 0`; prunes when `value` is strictly worse than the median of `curve[round-1]` over history trials whose curve reaches that round; never prunes when fewer than 3 such trials.
- [ ] **Step 4:** Tests for `rng.ts`: same seed → same sequence; `next()` in `[0,1)`; `shuffle` is a permutation; mean of 10,000 `normal()` within 0.05 of 0.
- [ ] **Step 5:** Run `npm test -- tuner`; expected: fail. **Step 6:** Implement (`Rng` = mulberry32; Parzen estimator = mixture of Gaussians at observed points in the transformed (log where applicable) unit space, bandwidth `max(range/ n_good, 0.05)` clipped to bounds, plus a uniform prior component). **Step 7:** Run; expected: pass.
- [ ] **Step 8:** Commit.

### Task 7: Trial runner, metrics, and the budget scheduler

**Files:**
- Create: `web/src/tuner/metrics.ts`, `web/src/tuner/trial.ts`, `web/src/tuner/tune.ts`, tests under `web/tests/tuner/`

**Interfaces:**
- Consumes: `Engine`, `Booster`, `Dataset` (Task 3); `Encoded`, `Fold`, `takeRows` (Task 5); everything from Task 6.
- Produces:

```ts
export interface Scores { tuning: number; mae?: number; r2?: number; accuracy?: number; auc?: number; }
export function computeScores(task: Task, y: Float32Array, pred: Float64Array, numOutputs: number): Omit<Scores, 'tuning'>;

export interface TrialOutcome { params: Params; value: number; bestRound: number; curve: number[]; scores: Scores; state: 'done' | 'pruned' | 'cut'; }
export interface TrialControl { deadline: number; now(): number; cancelled(): boolean; onRound?(round: number, value: number): void; }
export function runTrial(engine: Engine, name: EngineName, data: PreparedData, params: Params, history: FinishedTrial[], ctl: TrialControl): TrialOutcome;

export interface PreparedData { task: Task; numClass: number; cols: number; catIdx: number[]; folds: { train: Dataset; valid: Dataset; yValid: Float32Array }[]; free(): void; }
export function prepareData(engine: Engine, name: EngineName, e: Encoded, folds: Fold[], task: Task, numClass: number): PreparedData;

export const BUDGETS = { quick: 30_000, balanced: 120_000, thorough: 600_000 } as const;
export type Effort = keyof typeof BUDGETS;
export interface TuneProgress { phase: 'tuning' | 'finishing'; trial: number; engine: EngineName; bestByEngine: Partial<Record<EngineName, number>>; msLeft: number; }
export interface EngineResult { engine: EngineName; version: string; params: Params; rounds: number; scores: Scores; trials: number; modelText: string; importance: number[]; }
export interface TuneOptions { effort: Effort; seed: number; now(): number; cancelled(): boolean; onProgress(p: TuneProgress): void; yieldToEvents(): Promise<void>; }
export function tune(engine: Engine, e: Encoded, task: Task, numClass: number, opts: TuneOptions): Promise<EngineResult[]>; // sorted best first
```

- [ ] **Step 1:** Tests for `metrics.ts` with hand-computed values: MAE and R² on a 4-point example; accuracy and AUC on a 6-point binary example including a tie (AUC by rank, ties get half credit); multiclass accuracy by arg-max over `numOutputs` columns.
- [ ] **Step 2:** Tests for `runTrial` using a fake `Engine` whose `evalValid` replays a scripted curve per fold. Assert: rounds advance all folds in lockstep and `value` is the minimum over rounds of the fold-mean; stops 50 rounds after the best round; hard cap 2,000 rounds; returns `'pruned'` when `shouldPrune` fires; returns `'cut'` with the best round so far when `now() >= deadline` or `cancelled()`; `scores` are computed from `predict(valid, bestRound)` on each fold and averaged; every booster it created is freed, including on the pruned and cut paths.
- [ ] **Step 3:** Tests for `tune` with the fake engine and a fake clock where each round costs a fixed number of ms. Assert the spec's rules: trial 1 of each engine uses `DEFAULTS`; first trial of each engine has `deadline = start + budget/4`; engines alternate until each has 10 trials; afterwards, over the next 100 trials, the leading engine receives 70 (deterministic schedule: 7 of every 10); tuning ends at `budget`; then phase `'finishing'` refits each engine on all rows for its `bestRound` rounds with its best params and returns `modelText` and gain importance; results are sorted by `scores.tuning`; with a clock where one XGBoost trial takes longer than the whole quick budget, both engines still appear in the result; `cancelled()` during tuning stops trials and still returns refit results for every engine that has at least one trial; `cancelled()` during finishing makes `tune` reject with an error whose message is `cancelled`; `yieldToEvents` is awaited at least once per trial.
- [ ] **Step 4:** Integration test with the real engine (Node): 3,000-row synthetic binary set with one categorical column, a real clock, `effort` replaced by a 6,000 ms budget via a test-only parameter; assert two results, each `scores.accuracy > 0.8`, `modelText` loads with `engine.loadBooster`, importance length equals `cols`.
- [ ] **Step 5:** Run; expected: fail. **Step 6:** Implement. Datasets per fold are created once per engine in `prepareData` and reused by every trial. **Step 7:** Run `npm test -- tuner`; expected: pass.
- [ ] **Step 8:** Commit.

---

## Stage 3: Model file and prediction

### Task 8: `.fasttree.json`, raw export, predict on a table

**Files:**
- Create: `web/src/model/modelFile.ts`, `web/src/model/predict.ts`, tests under `web/tests/model/`

**Interfaces:**
- Consumes: `Schema`, `encodeFeatures` (Task 5); `EngineResult` (Task 7); `Engine` (Task 3); `Table` (Task 4).
- Produces:

```ts
export interface ModelFile {
  format: 'fasttree-model'; formatVersion: 1;
  engine: EngineName; engineVersion: string;
  schema: Schema; params: Params; rounds: number; scores: Scores;
  createdAt: string; // ISO time
  nativeModel: string;
}
export class ModelFileError extends Error {}
export function buildModelFile(r: EngineResult, s: Schema, createdAt: string): ModelFile;
export function parseModelFile(text: string): ModelFile;
export function rawModelDownload(m: ModelFile): { filename: string; text: string; note: string };
export interface PredictionResult { csv: string; rows: number; unseenCategories: number; unparsedNumbers: number; }
export function predictTable(engine: Engine, m: ModelFile, t: Table): PredictionResult;
```

- [ ] **Step 1:** Tests for `modelFile.ts`. Round trip `parseModelFile(JSON.stringify(buildModelFile(...)))` is deep-equal. `parseModelFile` throws `ModelFileError` with a plain-language message for: truncated JSON; valid JSON that is not an object; `format` missing or different; `formatVersion: 2` (message says the file is from a newer version); unknown `engine`; missing `schema.features`; empty `nativeModel`. `rawModelDownload`: filename ends `.xgboost.json` or `.lightgbm.txt`; `note` lists feature names in order and, for each categorical feature, its `value → code` pairs.
- [ ] **Step 2:** Tests for `predict.ts` with the real engine: train small models for each task; output CSV keeps every input column and row order and appends `prediction` (regression), `prediction` + `probability` (binary; `prediction` is the class label text, `probability` is P of `classLabels[1]`, label chosen at 0.5), `prediction` + `probability_<label>` per class (multiclass). Input with reordered and extra columns gives the same predictions. A missing feature column throws `DataError` naming it. Unseen categories and text-in-numeric cells are counted, not fatal. Cells containing commas or quotes are quoted correctly in the output. If an input column is already named `prediction`, the new column is `prediction_2`.
- [ ] **Step 3:** Run; expected: fail. **Step 4:** Implement (PapaParse `unparse` for output). **Step 5:** Run `npm test -- model`; expected: pass.
- [ ] **Step 6:** Commit.

---

## Stage 4: Worker and UI

### Task 9: Worker, protocol, crash recovery

**Files:**
- Create: `web/src/worker/protocol.ts`, `web/src/worker/worker.ts`, `web/src/worker/client.ts`, `web/src/worker/handlers.ts`, `web/tests/worker/handlers.test.ts`

**Interfaces:**
- Consumes: everything from Tasks 3–8.
- Produces:

```ts
export type Request =
  | { type: 'loadCsv'; file: File }
  | { type: 'train'; target: string; task: Task; features: { name: string; kind: 'numeric' | 'categorical' }[]; effort: Effort }
  | { type: 'cancel' }
  | { type: 'loadModel'; text: string }
  | { type: 'predict'; modelIndex: number | 'loaded'; file: File };
export type Response =
  | { type: 'csvLoaded'; headers: string[]; rows: number; columns: ColumnInfo[]; warning: string | null }
  | { type: 'progress'; progress: TuneProgress }
  | { type: 'trained'; results: { engine: EngineName; version: string; scores: Scores; trials: number; importance: { name: string; gain: number }[]; params: Params; rounds: number }[]; droppedRows: number; models: ModelFile[] }
  | { type: 'modelLoaded'; engine: EngineName; version: string; target: string; features: string[] }
  | { type: 'predicted'; result: PredictionResult }
  | { type: 'error'; message: string; fatal: boolean };

export class WorkerClient { constructor(onResponse: (r: Response) => void); send(r: Request): void; dispose(): void; }
```

- [ ] **Step 1:** Add `{ type: 'detectTask'; target: string }` / `{ type: 'taskDetected'; detection: TaskDetection }` to the protocol.
- [ ] **Step 2:** Write `handlers.test.ts` against `handlers.ts` (a class holding state, with `handle(req, post)`; no `self`/`postMessage` inside, so it runs in Node). Flow test: `loadCsv` → `csvLoaded`; `detectTask` → `taskDetected`; `train` (short test budget) → at least one `progress` with phase `tuning`, one with `finishing`, then `trained` with two models; `predict` with `modelIndex: 0` → `predicted`; `loadModel` + `predict` with `'loaded'` → `predicted` with the same CSV. Error tests: `train` before `loadCsv`, a `DataError` from splits (message uses the class label, per Task 5 Step 6), a `CsvError`, and a `ModelFileError` each produce `error` with `fatal: false` and the handler still serves the next request. `cancel` during training produces `trained`. An exception whose message matches `/out of memory|memory access out of bounds|Cannot enlarge memory/i` produces `error` with `fatal: true` and a message that says the data is too large for the browser's memory.
- [ ] **Step 3:** Run; expected: fail. **Step 4:** Implement `handlers.ts`; `worker.ts` is the thin `self.onmessage` shell. `cancel` sets a flag read by `TuneOptions.cancelled`; `yieldToEvents` awaits a `setTimeout(0)` so the `cancel` message can arrive. `client.ts`: creates the worker with `new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })`; on a `fatal` error or the worker's `onerror`, terminates and recreates the worker and forwards one `error` response.
- [ ] **Step 5:** Run `npm test -- worker`; expected: pass. **Step 6:** Commit.

### Task 10: The page

**Files:**
- Create: `web/src/ui/App.tsx`, `web/src/ui/state.ts`, `web/src/ui/UploadStep.tsx`, `web/src/ui/ColumnsStep.tsx`, `web/src/ui/TrainingPanel.tsx`, `web/src/ui/Leaderboard.tsx`, `web/src/ui/PredictStep.tsx`, `web/src/ui/download.ts`, `web/src/ui/styles.css`, `web/src/main.tsx`, `web/tests/ui/state.test.ts`
- Modify: `web/index.html`

**Interfaces:**
- Consumes: `WorkerClient`, `Request`, `Response` (Task 9); `rawModelDownload` (Task 8).
- Produces: `reduce(state: AppState, event: Response | UiEvent): AppState` in `state.ts`; DOM hooks used by Task 11's browser test: `data-testid` values `csv-input`, `target-select`, `task-select`, `effort-quick`, `effort-balanced`, `effort-thorough`, `train-button`, `stop-button`, `progress`, `leaderboard-row`, `download-model`, `download-raw`, `predict-input`, `model-input`, `download-predictions`, `error-banner`.

- [ ] **Step 1:** Write `state.test.ts` for the reducer: steps unlock in order (columns after `csvLoaded`; train button enabled only with a target, a valid task and at least one feature); `skip` columns start unchecked, others checked, the target is never in the feature list; changing the target requests detection and resets the task to the detected one; `task-select` offers `detection.alternatives` plus the detected task; a failed detection shows its error and disables training; `progress` updates percent as `1 - msLeft/budget` during tuning and shows "Finishing" in that phase; `trained` fills the leaderboard, best first, with a star on the first row; `error` sets the banner, and a `fatal` one returns to the columns step with data cleared and a message asking to load the file again; starting a new training clears the previous results.
- [ ] **Step 2:** Run; expected: fail. **Step 3:** Implement the reducer; run; expected: pass.
- [ ] **Step 4:** Build the components to the spec's screen sketch: one page, sections in order; effort labels `Quick (about 30 seconds)`, `Balanced (about 2 minutes)`, `Thorough (about 10 minutes)`, default Balanced; leaderboard rows show `XGBoost 3.4.2` / `LightGBM 4.7.0`, the tuning metric name and value (`RMSE`, `Log loss`) and the extra scores; importance as horizontal bars for the top 10 features of the best model; each row has `Download model` (`<target>-<engine>.fasttree.json`) and `Raw model for Python` (shows `note` beside it); an `Advanced` `<details>`, closed by default, lists the search ranges and the chosen parameters and round count; predict section accepts a CSV, uses the starred model unless a model file is loaded, shows counts of unseen categories and unreadable numbers when non-zero; dropped-rows count and the size warning are shown where they arise. Downloads use `Blob` + object URL in `download.ts`.
- [ ] **Step 5:** Run `npm run dev`, load a small CSV by hand, train on Quick, download a model, predict with a second CSV. Check the page stays responsive during training (scrolling works, Stop responds within a second).
- [ ] **Step 6:** Commit.

---

## Stage 5: Proof and packaging

### Task 11: Browser end-to-end, Python load check, static build

**Files:**
- Create: `web/e2e/train-predict.spec.ts`, `web/e2e/fixtures/train.csv`, `web/e2e/fixtures/new.csv`, `web/playwright.config.ts`, `web/scripts/export_models.mjs`, `web/scripts/python_check.py`, `README.md`

**Interfaces:**
- Consumes: the `data-testid` hooks from Task 10; `tune`, `buildModelFile`, `rawModelDownload`, `predictTable` (Tasks 7–8).

- [ ] **Step 1:** Create fixtures: `train.csv` with 600 rows, columns `id` (unique text), `size` (float), `rooms` (1–6), `city` (4 text values, 3% empty), `price` (float, depends on the others); `new.csv` with 50 rows, same feature columns in a different order, no `price`, one `city` value not in training.
- [ ] **Step 2:** Write `train-predict.spec.ts`, run in Chromium, Firefox and WebKit against `vite preview`: upload `train.csv`; choose target `price`; assert task shows regression and `id` is unchecked; choose Quick; click train; within 90 s two leaderboard rows appear; download the starred model and assert it parses as JSON with `format === 'fasttree-model'`; upload `new.csv` to predict; download predictions; assert 50 data rows, a `prediction` column with finite numbers, and the page reports 1 unseen category. Second test: reload, load the downloaded model file through `model-input`, predict `new.csv` again, assert the same predictions. Third test: upload a file that is not CSV-like (one column); assert `error-banner` is visible and the upload step still works afterwards.
- [ ] **Step 3:** Run `npm run build && npm run e2e`; expected: pass in all three browsers. If WebKit fails on WASM exceptions or SIMD, stop and report: it contradicts the browser constraint and needs a decision.
- [ ] **Step 4:** Write `export_models.mjs` (Node): trains one regression, one binary and one multiclass model per engine on fixed synthetic data that includes a categorical column, writes each raw model, the encoded feature matrix as CSV, the `catIdx`, and the WASM predictions to `web/scripts/out/`.
- [ ] **Step 5:** Write `python_check.py`: in a virtualenv with `xgboost==3.4.2` and `lightgbm==4.7.0`, loads each raw model (`xgboost.Booster.load_model`, `lightgbm.Booster(model_file=…)`), predicts on the saved matrix (XGBoost `DMatrix` with `feature_types` set and `enable_categorical=True`; LightGBM on the plain matrix), and asserts max abs difference from the WASM predictions `<= 1e-6`. Prints `python check ok: 6 models`.
- [ ] **Step 6:** Run it; expected: `python check ok: 6 models`. If a pinned pip version has no wheel for this machine's Python, use the nearest patch release that does and record it in `README.md`.
- [ ] **Step 7:** Write `README.md`: what the app does, prerequisites (Emscripten 7, CMake, Ninja, Node 24), the commands (`git submodule update --init --recursive`, `engine/build.sh wasm`, `cd web && npm ci && npm test && npm run build`), that `web/dist/` is a static site servable from any host with no special headers, the row/size guidance, and the licence notices pointer. Confirm `web/dist/` contains `fasttree.wasm` and loads when served by `npx serve web/dist`.
- [ ] **Step 8:** Commit.

---

## Notes for the executor

- Order is strict within a stage. Across stages, Task 5 needs `rng.ts` from Task 6; write that one file first.
- Tasks 1–2 take a few minutes per full build; use `ninja` incremental builds and never delete `engine/build-*` between steps.
- Anything that contradicts a spike result recorded in the spec (a build that no longer works on the pinned tags, parity that no longer holds) is a stop-and-report, not something to patch around in upstream sources.
