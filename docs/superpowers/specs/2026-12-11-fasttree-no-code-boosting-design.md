# fasttree: no-code gradient boosting in the browser

Date: 2026-12-11
Status: built; superseded in several places, see the README for what is current

## Changes since this design (2026-12-14)

- **Threads.** A second module, `fasttree-mt.wasm` (OpenMP over pthreads, `engine/build.sh wasm-mt`, CMake option `FT_THREADS`), is used when the page is cross-origin isolated. `web/public/sw.js` adds the two headers on GitHub Pages, so the first visit reloads once. Threads per model follow the data size; the option "Same result on every computer" caps a run at 4 cores. `engine/build.sh wasm` builds both modules (about 5.9 MB and 6.6 MB). The statements below that the engine is single-threaded, has no OpenMP, or is one module are no longer true. Models still run on one thread when the page is not isolated.
- **Search.** After the default settings, known-good "warm" settings are tried first (`web/src/tuner/warm.ts`), so the first 10 trials are not all random. Early stopping waits `5 / learning rate` rounds, between 20 and 100 (not a fixed 50). XGBoost also searches `max_bin` (63 to 255; nine parameters), LightGBM `max_bin` (63 or 255). Above 50,000 rows early trials use a quarter of the rows and only the best quarter run on all rows (`web/src/tuner/fidelity.ts`). Up to three helper workers run trials in parallel.
- **Validation.** 20% of rows (200 or more) are set aside before the search as a final check; the validation rule below applies to the remaining 80%, and the leaderboard shows both. Final models are refit on all rows.
- **Scope.** Also built: several labels, forecasting, a mix of both libraries, correction of chances, weights, monotone rules, hand-set settings, made and joined columns, date parts and simple text features. The Non-goals about time series and date or text features no longer hold. Settings searched and chosen are in the Details tab, not an "Advanced" disclosure. Effort labels are "30 seconds", "2 minutes", "10 minutes"; importance shows 6 columns.
- **Models.** Model file `formatVersion` 2 adds `members` (several seeds of one library, averaged in probability space); version 1 still loads. One-file page for a model (`web/src/model/page.ts`). Shim also has row subsets, weights, contributions and `ft_set_threads`.
- **Toolchain.** Emscripten 7.0.5 in CI and docs; XGBoost v3.4.2 and LightGBM v4.7.0 are the pins. CI also runs a parity job and a speed gate (`npm run profile:check`); an accuracy benchmark is `npm run quality`.
- **Where the truth is.** The README describes what is built. This file is the first design only.

## Intent

Anyone with a spreadsheet should be able to build a good tabular model by
clicking a few columns, without writing code. They open a web page, drop a
CSV, pick what to predict and which columns to use, press train, and get a
tuned model. They can download the model and use it to predict on a new CSV.

The owner wants the *exact* XGBoost and LightGBM algorithms, not look-alikes,
and wants everything to run as WebAssembly in the browser.

## Goals

- Train real XGBoost and real LightGBM in the browser, compiled from their
  original C++ source to WebAssembly.
- No code and no ML knowledge needed: the person picks columns and a time
  budget; the app detects the task and column types and tunes hyperparameters.
- Data never leaves the person's machine. No server, no upload. The app is a
  static site.
- Download the trained model. Predict on a new CSV in the page and download
  the predictions.
- Downloaded models also load in the Python `xgboost` / `lightgbm` packages.

## Non-goals

- CatBoost (tried, dropped by the owner before a WASM compile was attempted).
- Rust or Zig anywhere (dropped by the owner once real C++ → WASM was proven).
- Multi-threaded training in the browser (later stage; needs COOP/COEP
  headers).
- GPU, distributed training, ranking objectives, time-series handling, text
  or date feature engineering.
- A server, accounts, or saved projects.

## Anti-goals

- Re-implementing the algorithms. If it is not the upstream source, it is not
  what was asked for.
- Showing hyperparameter knobs to a normal user by default.
- Sending data anywhere.
- A page that freezes while training.

## Constraints

- Toolchain: Emscripten (7.0.4 installed via Homebrew). Zig's own WASM target
  cannot build these libraries (see Spike results).
- Single-threaded WASM (a threaded module was added later, see the changes at the top), 32-bit address space (4 GB ceiling). Comfortable up to
  a few hundred thousand rows.
- Browsers: current desktop Chrome, Edge, Firefox, and Safari. One build for
  all of them. Product build flags are `-fwasm-exceptions -msimd128`; relaxed
  SIMD from the spike is left out because it is not available everywhere and
  its results may differ by hardware, which would break the parity tests.
  Mobile browsers are not a target.
- Upstream sources are consumed unmodified, pinned to release tags.
- Licences: XGBoost is Apache-2.0, LightGBM is MIT. Ship their notices.

## Approaches considered

1. **Pure-Rust (or Zig) re-implementation of all three algorithms.** One
   shared core with three tree growers. Rejected: weeks of work, never exactly
   the real algorithms, and no faster in WASM than the originals.
2. **Compile the original C++ with `zig c++` to `wasm32-wasi`.** The owner's
   suggestion. Tried and failed: no `std::mutex`/`std::thread`, no
   `fstream`/`filesystem`, no C++ exception runtime.
3. **Compile the original C++ with Emscripten.** Chosen by the owner after the
   spikes. Exact by construction, little code to write, proven for both
   libraries.

## Spike results (facts the design rests on)

Throwaway code lives in `spike/`. It is reference only and is not the start of
the product.

| | XGBoost 3.5.0 (master) | LightGBM 4.7 (master) |
|---|---|---|
| Emscripten build | works, zero source changes | works, zero source changes |
| CMake flags | `USE_OPENMP=OFF BUILD_STATIC_LIB=ON` | `USE_OPENMP=OFF BUILD_STATIC_LIB=ON BUILD_CLI=OFF` |
| Compiler flags used in spike | `-fwasm-exceptions -msimd128 -mrelaxed-simd` | same |
| WASM vs native build of same source | predictions equal to 9 digits; model file differs in last float digits | byte-identical model file (bagging, GOSS, plain) |
| Speed vs native, 1 thread | about 1.4x slower with SIMD | 1.2x to 1.5x slower |
| 200k rows x 20 cols, 100 rounds | 1.9 s | 1.7 s |
| `.wasm` size, brotli | 561 KB | 483 KB |

LightGBM also needs `libnanoarrow_static.a` from its build tree at link time.
SIMD gave about 13% on XGBoost. Fixed memory instead of growable memory made
no difference.

Not yet tested: running in a real browser and Web Worker, XGBoost categorical
features, regression and multiclass, both libraries linked into one module,
memory ceiling on large data, comparison against the Python pip packages.

## Design

### Parts

```
fasttree/
  engine/      C++ shim + CMake/Emscripten build → fasttree.wasm + fasttree.js
    third_party/xgboost, third_party/lightgbm   (git submodules, release tags)
  web/         Vite + TypeScript + Preact static site
    src/worker/   Web Worker: owns the WASM module, data, tuner
    src/tuner/    TPE sampler, median pruner, search spaces, scheduler
    src/data/     CSV parsing, type detection, encoding, splits
    src/ui/       screens
  spike/       throwaway, reference only
```

### Engine shim (C++)

A thin C API over both libraries so the worker talks to one interface:

- create dataset from a row-major `float32` matrix + labels + list of
  categorical column indexes
- create booster for an engine (`xgboost` | `lightgbm`) with a params string
- train one boosting round
- evaluate on a held-out dataset, returning the metric value
- predict for a matrix
- save model to a string in the library's native format (XGBoost JSON,
  LightGBM text); load model from that string
- feature importance (gain)
- last error message; free handles

Each call maps directly onto the libraries' own C APIs (`XGBoosterUpdateOneIter`,
`LGBM_BoosterUpdateOneIter`, and so on). The shim holds no algorithm logic.
Errors come back as return codes plus message, never as traps.

Both libraries link into one `.wasm` so they share one libc and one heap.

### Data handling (TypeScript, in the worker)

- Parse CSV with a streaming parser (PapaParse) inside the worker.
- Detect column types: numeric, categorical (strings, or low-cardinality
  integers), and "skip" (unique-per-row IDs, free text, dates, constant
  columns). The person can override any detection.
- Detect task from the target column, in this order:
  1. exactly two distinct values (text or numeric) → binary classification
  2. text target with 3 to 50 distinct values → multiclass
  3. numeric target, all whole numbers, 3 to 10 distinct values → multiclass
  4. any other numeric target → regression
  5. text target with more than 50 distinct values → error, with a hint that
     this column looks like an ID or free text
- The detected task is shown beside the target picker as a selector, so the
  person can switch between regression and classification when both make
  sense (for example a 1–5 rating). Class labels are stored in the model file
  as the original text of the values.
- Missing values (empty cell, `NA`, `NaN`, `null`) become `NaN`; both
  libraries handle missing natively.
- Categorical columns are mapped to integer codes. The mapping is stored with
  the model. Both libraries are told which columns are categorical and use
  their own native categorical handling.
- Rows with a missing target are dropped, and the count is shown.

### Tuning (TypeScript, in the worker)

- **Validation.** 5-fold cross-validation under 2,000 rows; otherwise one
  80/20 hold-out split. Stratified for classification. Fixed seed.
- **Sampler.** TPE as in Optuna: first 10 trials per engine random, then
  split history into good (top 20%) and bad, model each with Parzen
  estimators, pick the candidate maximising good/bad density.
- **Pruner.** Median pruner: at each checkpoint round, stop a trial whose
  validation metric is worse than the median of earlier trials at that round.
  No pruning during the first 5 trials.
- **Trees per model.** Not searched. Up to 2,000 rounds with early stopping
  after 50 rounds without improvement.
- **Search spaces.**
  - XGBoost (`tree_method=hist`): `eta` 0.01–0.3 log, `max_depth` 3–10,
    `min_child_weight` 1–20 log, `subsample` 0.5–1, `colsample_bytree` 0.5–1,
    `lambda` 0.001–10 log, `alpha` 0.001–10 log, `gamma` 0–5.
  - LightGBM: `learning_rate` 0.01–0.3 log, `num_leaves` 8–255 log,
    `min_data_in_leaf` 5–100 log, `feature_fraction` 0.5–1,
    `bagging_fraction` 0.5–1 (`bagging_freq=1`), `lambda_l1` 0.001–10 log,
    `lambda_l2` 0.001–10 log.
- **First trial** of each engine uses the library's defaults, so a short
  budget still gives a sound model.
- **Time budget.** Quick 30 s, Balanced 2 min, Thorough 10 min. The budget
  covers tuning only. Engines alternate trials until each has 10; after that
  70% of trials go to the engine with the best score so far. A running trial
  is cut off when the budget ends, and its best round so far counts.
- **Both engines always get a result.** The first (defaults) trial of each
  engine may use at most a quarter of the budget; if it hits that limit it is
  cut off and its best round so far counts. So even on large data with the
  Quick budget, both engines appear on the leaderboard.
- **Refit runs after the budget**, shown as a "Finishing" state with its own
  progress. Refit time is roughly one trial's time, so total wall time can
  exceed the stated budget by that much. The effort labels say "about".
- **Stop button.** Stops tuning at the next boosting round, then refits the
  best parameters found so far for each engine that has at least one finished
  or cut-off trial. Stopping during the refit discards the run.
- **Final model.** Refit the best parameters of each engine on all rows, using
  the best round count from validation. The leaderboard shows validation
  scores, not scores of the refit model.
- **Tuning metric.** RMSE for regression, log loss for classification. Also
  shown: MAE and R² for regression; accuracy and AUC for binary; accuracy for
  multiclass.
- Datasets are built once per fold and reused by every trial.

### Worker protocol

The UI thread never touches WASM. Messages to the worker: load CSV, set
column roles, start training with a budget, cancel, predict with a CSV,
export model. Messages back: parse summary, progress (trial number, engine,
best score, time left), leaderboard updates, done, error. Cancel takes effect
between boosting rounds.

### Screens

One page, three steps that unlock in order.

```
┌─────────────────────────────────────────────────────┐
│ 1. Drop CSV here            housing.csv  20,640 rows│
├─────────────────────────────────────────────────────┤
│ 2. What to predict?   [ price ▼ ]  → regression     │
│ 3. Use columns:  ☑ rooms  ☑ age  ☑ city(cat)  ☐ id  │
│ 4. Effort:  ( ) quick  (•) balanced  ( ) thorough   │
│                               [ Train models ]      │
├─────────────────────────────────────────────────────┤
│ ████████░░░░ 64%  trial 23, best RMSE 0.412  [Stop] │
├─────────────────────────────────────────────────────┤
│ LightGBM 4.x   RMSE 0.412  ★ best    [Download]     │
│ XGBoost 3.x    RMSE 0.431            [Download]     │
│ Top columns: rooms ▇▇▇▇▇  city ▇▇▇  age ▇▇          │
├─────────────────────────────────────────────────────┤
│ Predict: drop new CSV here   [Download predictions] │
│ …or load a model file saved earlier                 │
└─────────────────────────────────────────────────────┘
```

An "Advanced" disclosure shows the search ranges and the chosen parameters.
It is closed by default.

### Model download

Two downloads per model:

- **fasttree model file** (`<name>.fasttree.json`): one JSON file holding the
  engine name and version, task, target name, class labels, feature column
  names and order, column types, category-to-code mappings, the chosen
  hyperparameters, validation scores, and the library's native model as a
  string. This is what the Predict step loads.
- **Raw model for Python**: the native XGBoost JSON or LightGBM text model on
  its own, loadable with `xgboost.Booster.load_model` /
  `lightgbm.Booster(model_file=…)`. A short note beside the button lists the
  column order and category codes the person must reproduce.

### Predict on a new CSV

- Uses the model just trained, or a `.fasttree.json` file the person loads.
- Columns are matched by name. Extra columns are ignored. A missing feature
  column is an error that names the column.
- A category value not seen in training is treated as missing, and the count
  is shown.
- Output: the input CSV plus prediction columns, as a download. Regression:
  `prediction`. Binary: `prediction` and `probability`. Multiclass:
  `prediction` and one probability column per class.

### Errors and limits

- Warn above 500,000 rows or 200 MB; refuse nothing, but say it may be slow or
  run out of memory.
- An out-of-memory failure in WASM is caught, reported in plain words, and the
  worker is restarted so the page stays usable.
- CSV problems (no header, ragged rows, single column, target with one value)
  are reported before training can start.

### Testing

- **Engine parity (Node).** Build the same shim natively and to WASM; train
  fixed synthetic datasets for regression, binary, and multiclass, with and
  without categorical columns. LightGBM model strings must be byte-identical;
  XGBoost predictions must agree to 1e-6.
- **Python load check.** Raw exported models load in the pip `xgboost` and
  `lightgbm` packages and reproduce the WASM predictions to 1e-6.
- **Tuner unit tests.** Seeded sampler and pruner; on a known function, TPE
  must beat random search over the same number of trials.
- **Data unit tests.** Type detection, missing values, category mapping,
  unseen categories, stratified splits.
- **Browser end-to-end (Playwright).** Load a small CSV, train on Quick,
  download the model, predict on a second CSV, check the output file.

### Build stages

Each stage leaves something that runs.

1. Engine: submodules, shim, Emscripten + native builds, parity tests in Node.
2. Data + tuner in TypeScript, driven from a Node script.
3. Worker + web UI: upload, columns, train, leaderboard.
4. Model download, load, predict on new CSV, Python load check.
5. Polish: limits, error messages, importance chart, Advanced panel, static
   deploy.

## Decided by the owner

- No-code browser app: pick columns, train, no code.
- Exact algorithms from the original sources.
- WASM target.
- XGBoost and LightGBM only; CatBoost dropped.
- No Rust, no Zig.
- After training: download the model, and predict on a new CSV.

## Calls made by the designer (not yet confirmed by the owner)

- Emscripten as the toolchain; SIMD on; single thread for now.
- Tuner in TypeScript in the worker rather than in C++: the per-round calls
  into WASM cost nothing measurable and TypeScript is far easier to test.
- One combined `.wasm` for both libraries.
- Vite + TypeScript + Preact; PapaParse for CSV.
- Time budgets of 30 s / 2 min / 10 min and the 70/30 engine split; budget
  covers tuning only, refit runs after; first trial capped at a quarter of the
  budget; Stop still produces a model.
- Browser targets (current desktop Chrome, Edge, Firefox, Safari) and leaving
  out relaxed SIMD.
- Task detection order and the task selector.
- Validation rule (5-fold under 2,000 rows, else 80/20).
- Search spaces and metric choices listed above.
- The `.fasttree.json` model file plus a separate raw model download.
- Unseen categories treated as missing at predict time.
- Engines shown under their real names with versions, since the code is the
  real code.
- Upstream pinned to the newest release tags, not master.

## Left to the builder

- Exact shim function signatures and how memory is passed across the WASM
  boundary.
- Which release tags to pin, and re-confirming the spike build on those tags.
- Thresholds for "low-cardinality integer is categorical" and "ID-like
  column".
- XGBoost categorical parameters (`enable_categorical`, `max_cat_to_onehot`)
  after testing them.
- Visual styling of the page.
- If both libraries cannot link into one module cleanly, fall back to two
  modules behind the same worker interface.
