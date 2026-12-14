# fasttree

**[Open fasttree](https://plutonium-guy.github.io/fasttree/)** · Guides: [predict a column in Excel or CSV](https://plutonium-guy.github.io/fasttree/guide/predict-excel-column.html), [train XGBoost and LightGBM online](https://plutonium-guy.github.io/fasttree/guide/train-xgboost-online.html), [forecast sales from a file](https://plutonium-guy.github.io/fasttree/guide/forecast-csv.html)

fasttree is a web page that builds a prediction model from a spreadsheet, with no coding and no
machine-learning knowledge needed. You drop in a CSV file, say which column you want to predict and
which columns may help, and press Train. The page then trains and tunes two well-known gradient
boosting libraries, XGBoost and LightGBM, shows how well each one did, and lets you download the
better model or use it straight away to fill in predictions for a new CSV file. It is meant for
people who have tabular data and a question about it (a price, a yes/no outcome, a category), but
no time or wish to write Python. Everything runs inside your browser tab: your data is never
uploaded anywhere, and the page works from any static web host.

## Using it

Open the hosted page (or your own build, see below) in a current desktop browser. The first time,
the page may reload once by itself. That is how it gets permission to use several processor cores.
The page also starts getting its training engine ready as soon as you open a file, so Train begins
sooner.

The page is a workbench: steps, models made and columns at the left, the data in a grid in the
middle, what to do with it at the right, and **Train** always in view (also Ctrl or Cmd with
Enter). The line across the top says what will happen, from rows to the final check; click a part
to change it. The side panels can be dragged wider or hidden, and on a phone the left one is
behind the menu button. **Undo** (Ctrl or Cmd with Z) takes back the last change, "Start over"
included. The sun button switches between the dark and the light look.

1. **Open your data.** Choose or drag in a CSV, Excel (`.xlsx`, first sheet) or Parquet file with
   column names in the first row, or take one of three made-up examples (house prices, flower
   types, café sales). The data and the models are kept in this browser's own storage, so
   reloading or closing the page does not lose them; **Start over** forgets them, after asking.

2. **Choose what to predict.** Two or three suggestions come first, such as "Forecast sales for
   the next week"; one click sets everything. Or click any column's name in the grid.
   - **How this was decided** shows what the page counted in the column, the rule that applied and
     every other way the column could be predicted, with the reason for each one that is not
     possible. Pick another to overrule the page.
   - **What is in this file** lists copies of rows, values far from all the others, half-empty
     columns, free text and dates: what the page did about each, or a button that does it.
   - **Worth a look** points out a column that gives the answer away, very few rows, a very rare
     answer or many empty answers. None of these stops training.
   - **Columns to learn from** are ticked at the left, where each can also be read as a number or
     as a category. Columns that look like IDs or hold one value start unticked. A date is used
     through its year, month, day and weekday. Numbers may be written like `1,234.5`, `$1,200`,
     `45%` or, with decimal commas, `1.234,5`.
   - **Keep rows where…** filters with conditions such as `city is Lyon`, or with SQL. It runs in
     [DuckDB](https://duckdb.org), fetched (about 8 MB compressed) when first used, inside the tab.
   - **New column** makes one from others: a ratio, a difference, a product, a sum, the length
     or number of words of a text, or whether a text holds a word. It is made again by itself for later files.
   - **Second file** adds the columns of another file by a column both have. Where the second file
     has several rows per match, they are counted and their numbers added up and averaged.
   - **Several labels per row** (`urgent; billing`) are recognised; or tick more yes/no columns to
     be answered at the same time.

3. **Forecast over time.** For a number in a file with dates. Say how many steps to look ahead and
   what to ask for: its **value**, whether it will be **higher or lower**, or **how far it will
   move**. Say whether the file holds several histories (one per shop, account…), whether a missing
   date counts as 0, which country's public holidays apply, and which columns are **known in
   advance** (a promotion, a planned price). The check is always on the latest fifth.

4. **Train.** By default the page searches for the best settings of both libraries for about 2
   minutes (or 30 seconds, or 10 minutes). You can choose XGBoost or LightGBM alone, or set depth,
   learning rate and rounds **by hand**. For the final check a fifth of the rows is set aside, at
   random or the latest by date. Optional: more weight for rare answers, and rules such as "a
   higher income never raises the answer". Every attempt is listed as it ends, with its settings
   and score; you can finish early with the best so far, or be notified at the end. While it runs
   the page says roughly when the search ends and how long the last step should take. For a very
   large file it tells you, before you start, that only a few settings can be tried in the time
   chosen. The option **Same result on every computer** makes the run use at most 4 cores, so the
   same file gives the same model on a small laptop and a big workstation. It may be slower on a
   big computer.

5. **Read the result.** The verdict comes first: **Good**, **Useful**, **Weak** or **No better than
   guessing**, why, and what to try next. Three tabs follow.
   - **Summary**: how often right or how far off on rows it had not seen, the range to expect on
     other rows (for small files also from training again on other splits), the same rows answered
     by a plain straight-line model and by the simplest guess, the chart of given against true
     answers, the cut-off slider, and the columns that mattered.
   - **Predict**: type one row and see the answer and why (exact SHAP values from the library), move
     one value and watch the answer change, or give it a whole file and download it with a
     `prediction` column (and chances, and if you like a `why` column). A forecasting model
     continues the history instead. The page says when the new data has moved away from the
     training data, and scores the model on a file that holds the answers.
   - **Details**: every model made from this file side by side, with a way back to each; the
     model's real trees, with the way one row takes; every attempt; money-based cut-offs, KS, Gini,
     lift, whether its chances come true, and groups compared; the settings searched and chosen.

   **Save the model** writes a `.fasttree.json` file that can be loaded here later, on any
   computer, without training. **Python code** gives a zip with the model and a `predict.py` that
   does everything the page does to a file before predicting. **Download a page for this model**
   writes one HTML file with a form for one row and the answer, to give to someone who never opens
   fasttree; it works offline and the row never leaves their computer. **Report** writes one HTML
   page that prints.

   When there is time left, the page also trains the winning settings a few more times with other
   random starts and averages the answers, if that scores at least as well. The saved model then
   holds several models. Python code and the one-file page handle that too.

A category value the model never saw in training is treated as missing, and the page says how
many there were. A missing feature column is an error that names the column.

## Real XGBoost and LightGBM

The models are trained by the libraries' own C++ code, not by a re-implementation:

- XGBoost **3.4.2** and LightGBM **4.7.0** are git submodules pinned to those release tags and are
  never edited. They are compiled with Emscripten to WebAssembly (`-fwasm-exceptions -msimd128`) and linked, together with a thin C shim, into two modules:
  `fasttree.wasm` (one thread, no OpenMP) and `fasttree-mt.wasm` (OpenMP over pthreads). The shim only maps its calls onto each library's public C API; all algorithm code
  is upstream code. The page shows the versions the module reports.
- Building XGBoost 3.4.2 with Emscripten needed two compiler flags on its own target, and no source
  changes: a forced `#include <exception>` (`span.h` relies on a transitive include that
  Emscripten's libc++ does not provide; fixed upstream after 3.4.2) and `-Wno-c++11-narrowing`
  for a `uint64`→`size_t` brace-initialisation in `quantile.cc` that is lossless within WebAssembly's
  memory limits. LightGBM compiled unchanged.

What has been measured:

- **Native vs WebAssembly parity** (`engine/test/parity.sh`). The same shim is built natively and
  to WebAssembly, and 12 fixed cases are trained on both (regression, binary and 3-class, each with
  and without a categorical column, for each library; 5,000 rows × 10 columns, 50 rounds). LightGBM
  model files are byte-identical in all 6 cases and its predictions exactly equal. XGBoost
  predictions agree to within 1.2 × 10⁻⁷ (the test's tolerance is 10⁻⁶). The native reference build
  uses `-ffp-contract=off`, because WebAssembly has no fused multiply-add and native compilers fuse
  by default; without it, regression results differed by up to about 4 × 10⁻⁶.
- **Python check** (`npm run python-check`). Raw models exported by the WebAssembly build for
  regression, binary and multiclass data with a categorical column load in the official Python
  packages and reproduce the browser's predictions: maximum absolute difference between 0 and
  7.5 × 10⁻⁹ across the 6 models (tolerance 10⁻⁶). PyPI has no `xgboost` 3.4.2 release, so the check
  uses `xgboost==3.4.1`, the nearest, with `lightgbm==4.7.0`.
- **Module size.** In `web/src/engine/gen/`, `fasttree.wasm` is about 5.9 MB and the threaded
  `fasttree-mt.wasm` about 6.6 MB, before compression; the JavaScript loaders are 86 KB and 111 KB.
  The page loads only one of them. Compressed sizes were last measured on an older build and are
  not repeated here.

## Limits

- **Cores.** Threads inside one model need a page that is "cross-origin isolated", which takes
  two server headers. GitHub Pages cannot send them, so `web/public/sw.js` (the service worker)
  adds them; that is why the first visit reloads once. When the page is isolated it loads the
  threaded engine (`fasttree-mt`), and the cores are shared two ways: whole trials run side by
  side in up to three helper workers, each with its own copy of the engine and the data, and the
  cores left over run threads inside each model. The threads per model depend on the size of the
  data (rows times columns): 1 below 250,000 values, up to 4 below 2 million, up to 8 above,
  because on small data threads mostly wait for each other. Large data gets fewer helpers so the
  copies fit in memory. Without isolation (another host, an old browser, a first visit before
  the reload) the page falls back to one thread per model and helpers only. **Same result on
  every computer** plans for at most 4 cores.
- **Kept in the browser.** Data up to 100 MB and the trained models are stored in IndexedDB on
  this computer only. On a shared computer, press **Start over** when done.
- **Offline.** After the first visit a service worker serves the page without a connection. The
  filter and the Parquet reader work offline once they have been used online.
- **Data size.** WebAssembly here has a 32-bit address space (at most 4 GB of memory). A few hundred
  thousand rows is comfortable. Above 500,000 rows or 200 MB the page warns that training may be slow
  or run out of memory, but does not refuse. If memory does run out, the page says so in plain words
  and restarts its worker so it stays usable.
- **Filtered rows are re-read.** The filter compares number columns after dropping currency signs,
  grouping commas and `%`, and text without regard to capitals. Cells are passed through unchanged,
  so a filtered file trains exactly like the same rows saved by hand. If DuckDB reads a file's
  columns differently from the rest of the page, the filter says so and is not offered for it.
- **Number formats.** A column is read with decimal commas only when its cells do not read as
  ordinary numbers: a column holding nothing but values like `1,234` is taken as one thousand two
  hundred and thirty-four. A model remembers how its training columns were read and reads later
  files the same way.
- **Dates.** Where nothing in a column settles the order (every day is 12 or less), slashes are
  read month first and dots or dashes day first. Times of day are not used.
- **Excel.** Only `.xlsx`/`.xlsm`, first sheet; formulas give their last saved result. Old `.xls`
  files must be saved again as `.xlsx` or CSV.
- **Several labels.** One model per label, all with the same settings and number of rounds, so
  training takes about as many times longer as there are labels (at most 30). Every label needs
  at least 5 rows with it and 5 without. With much data, the copies of it that training needs
  can pass 1.5 GB; then the page refuses and says so. A label is given from a chance of 50% on; the slider
  is for two-answer models only. The raw model download is a JSON list of library models, one
  per label.
- **Rare answers weighted up.** For two answers with at least 200 rows the chances are corrected
  back to true frequencies afterwards, and the cut-off moves with them (down to 0.1%; an answer
  rarer than that keeps leaning chances). For several categories or labels, and for small
  files, they lean towards rare answers. The log loss shown is the weighted one.
- **The latest rows set aside.** Needs 200 rows with a date over several dates, and every
  answer among the earlier rows. The search then validates on one hold-out (the latest fifth of
  the earlier rows) instead of five folds. Not for several labels. The model you keep is refit
  on all rows, the latest included.
- **The final check.** With fewer than 200 rows nothing is set aside, and the numbers come from
  the rows the settings were chosen on (the page says so). The mix of the two libraries and the
  correction of chances are chosen on validation rows, never on the rows set aside.
- **Comparing groups** works right after training, on the rows set aside, while the data is
  still on the page; and for any model, loaded ones included, on a predicted file that holds the
  answers. Not for forecasts or several labels. It shows gaps; it does not prove or disprove
  fairness. A score on a file that overlaps with the training rows flatters the model.
- **Moved data.** The stability index says the inputs changed, not that the answers are wrong;
  it needs 50 rows and is not computed for models saved by an earlier version. For a forecast
  it compares the newer history, turned into rows as in training, with the one learned from.
- **Rules** are for number columns of number and yes/no models, not for categories, several
  labels or forecasts.
- **Why an answer.** For categories the amounts are in the model's own score (log-odds), so the
  page shows direction and relative size, not units.
- **Forecasting.** One row per date in each series, evenly spaced (days, working days, weeks,
  months; times of day are not used). A missing date is filled with the value before it, or
  counts as 0 if you say so; one choice for the whole file. The holiday calendar covers
  nationwide holidays by their standing rules, for daily histories only: no regional holidays,
  no one-off days, none that follow a lunar calendar (Eid, Diwali, Lunar New Year); give those
  as a column known in advance. Up to 8 look-aheads get a model of their
  own (4 on large data); a step in between uses the next one up. The range is the 10th to 90th
  percentile of the misses on the held-back history at that distance, not a guarantee. A column
  known in advance needs its future values in the file, or the forecast says what it lacked.
  Earlier values enter as differences, so a model cannot learn that a value is high in absolute
  terms, only against its recent past. Classification over time is not
  offered. A forecast extends past patterns: it knows nothing of events that have not happened
  before, and for prices on a market it will rarely beat repeating the last value; the page
  says so when that is the case.
- **No GPU**, no distributed training, no ranking objectives. Text is used only through its length,
  its number of words and whether it holds a word (see "New column").
- **No CatBoost.** It was considered and dropped before a WebAssembly build was attempted; the
  project uses the two libraries that were shown to compile from unmodified source.
- **Browsers.** Built for current desktop Chrome and tested there with `npm run e2e`; before a
  release the same tests can be run in Firefox and in WebKit, Safari's engine (`npm run e2e:all`).
  The automatic build on GitHub runs the unit tests, a speed check and the parity test, not the
  browser tests. It needs WebAssembly SIMD and
  exception handling. The layout fits a phone, but training on one is not a target.
- **Joined files.** The join is not part of the model: later files to predict must already hold the
  joined columns.
- **Up or down.** A direction forecast looks at one distance ahead. Neighbouring weeks overlap, so
  the true range is wider than the one shown; the verdict stays at "No better than guessing" unless
  the model is clearly ahead.

## How tuning works

- **Kinds of answer.** A number: squared error (`reg:squarederror`, `regression`). Two answers:
  log loss (`binary:logistic`, `binary`). Several categories: multi-class log loss
  (`multi:softprob`, `multiclass`). Several labels: one two-answer model per label; a trial
  trains them all and is scored by their mean log loss.
- **Forecasts.** The history becomes ordinary rows: the values H+1, H+2, … steps back (H is the
  look-ahead) and averages over 3, 7, 14 and 28 steps ending H back, all as differences from the
  value H back; the last change; the other columns as they were H back; columns known in advance
  as on the day itself; the calendar of the date; and the series. The model predicts the change
  since H steps back, so a series that keeps rising can be followed beyond the values seen in
  training. The latest 20% of the dates are held back for the check and, of the rest, the latest
  20% choose the settings. The search runs for the longest look-ahead; each shorter one takes the
  better of those settings and the library's defaults. The check walks through the held-back
  part in up to 3 periods, refitting before each on the dates before it.
  Those same 20% also decide how much of the change the model expects is kept, in tenths, for each
  look-ahead. On a wandering series such as a price that can be none of it: the forecast then
  repeats the last known value with its usual range, and the page says so.
- **Rows set aside.** With 200 rows or more, 20% (stratified for classification) are set aside
  before the search and used once: every number, chart and table in the results comes from
  them. The search never sees them; the final models are then refit on all rows.
- **Corrected chances.** A logistic correction (Platt) is fitted on the validation predictions
  of the best trial and saved with the model: one for two answers, one per label for several
  labels, and for several categories one per category (one against the rest, the row then
  rescaled to add up to 1), kept only if it lowers the validation log loss.
- **The mix.** The two libraries' answers are averaged with the share, in tenths, that gives the
  lowest validation loss; the mix is offered when that beats both alone by more than 0.1%. For
  several categories or labels each gets a share of its own where that is better still.
- **Validation.** Of the remaining rows, under 2,000: 5-fold cross-validation; otherwise one 80/20 hold-out split.
  Splits are stratified for classification. The splits and the samplers are seeded (42), but
  because the search is limited by time, the number of settings tried, and so the final model, can
  differ between runs and between machines.
- **Search.** Each library's first trial uses its default settings, so even a short run gives a
  sound model; that first trial may use at most a quarter of the budget. The next trials are
  "warm" settings that tend to work, chosen by kind of answer (number or category) and by data size
  (under 5,000 rows, under 50,000, more; `web/src/tuner/warm.ts`). After those, settings are
  sampled at random; after 10 trials per library, a TPE sampler (as in Optuna) proposes settings
  that look like the best 20% so far. The libraries take turns until each has 10 trials; after
  that, 70% of trials go to the one that is ahead. Trials run side by side in up to three helper
  workers.
- **Large data.** Above 50,000 rows, early trials are scored on a quarter of the rows
  (`web/src/tuner/fidelity.ts`). Only the best quarter of those are repeated on all rows. That
  lets a short search look at more settings, but the early scores are rougher and the number of
  full trials is lower.
- **Rounds.** The number of trees is not searched: up to 2,000 rounds. A trial stops after
  `5 / learning rate` rounds without improvement, no fewer than 20 and no more than 100 (50 when
  no rate is set; `patience` in `web/src/tuner/trial.ts`), so a slow learner gets more patience.
  From the sixth trial on, a median pruner stops a trial that is
  worse than the median of earlier trials at the same round.
- **Searched ranges.** XGBoost (`tree_method=hist`): `eta`, `max_depth`, `min_child_weight`,
  `subsample`, `colsample_bytree`, `lambda`, `alpha`, `gamma`, `max_bin` (63 to 255). LightGBM: `learning_rate`,
  `num_leaves`, `min_data_in_leaf`, `feature_fraction`, `bagging_fraction`, `lambda_l1`,
  `lambda_l2`, and `max_bin` (63 or 255; it is set when the data is loaded, so a few values are
  tried). The results (under "Scores, every model and the settings used") list the exact ranges.
- **Final model.** After the budget, each library's best settings are refit on all rows with the
  best round count found in validation ("Finishing"). If there is time left (a quarter of the
  budget) and the data is not too large (under 1 million values), two more seeds of the winning
  settings are trained and averaged, and kept only if that scores at least as well on the
  validation rows. The leaderboard shows the validation loss
  the search aimed at, and the scores on the rows set aside.
  Tuning optimises RMSE for numbers and log loss for classes.

## The model files

**`<target>-<engine>.fasttree.json`** is what the Predict step loads. It is one JSON file with
`format: "fasttree-model"`, a `formatVersion` (1, or 2 when the file holds an average), the engine name and version, the task, the target name, class labels,
the feature columns in order with their types, the category-to-code mappings, the chosen settings,
the scores, and the library's own model as a string. Where they apply it also holds the correction
of chances, the cut-off, the rules, how each column was spread in training (for the moved-data
check), the second model of a mix with its share, and for a forecast one model per look-ahead. Version 2
adds `members`: several models of one library, each with a weight (weights add up to 1), averaged
in probability space; the first member is the main `nativeModel`. Version 1 files still load, as
do files saved by earlier versions. For Python, the raw download of an averaged model is a JSON
file `{"models": [{"engine", "weight", "model"}, ...]}`: run each model and add up
weight times output.

**Raw model for Python** is the library's native model on its own: `<target>.xgboost.json` (XGBoost
JSON) or `<target>.lightgbm.txt` (LightGBM text). The note "What Python needs to know" beside the
download lists what you must reproduce:

- the feature columns, in order;
- for each categorical column, the code of every category (codes start at 0);
- missing values, and categories the model never saw, are passed as `NaN`;
- for classification, the class labels in index order. Binary models output the probability of
  class 1, the second label; the note names it, as in `The "chance of yes" column is the model's
  probability of "yes".` Multiclass models output one probability per class.

XGBoost:

```python
import numpy as np
import xgboost as xgb

booster = xgb.Booster()
booster.load_model("price.xgboost.json")

# Columns in the order the note lists, here: size (numeric), rooms (numeric), city (categorical).
# The city column holds the category codes from the note; NaN for missing or unseen values.
X = np.array([[120.5, 3, 0], [80.0, 2, np.nan]], dtype=np.float64)
dm = xgb.DMatrix(X, missing=np.nan, feature_types=["q", "q", "c"], enable_categorical=True)
print(booster.predict(dm))
```

`feature_types` marks numeric columns `"q"` and categorical columns `"c"`; with
`enable_categorical=True` XGBoost uses its categorical splits on the codes.

LightGBM:

```python
import numpy as np
import lightgbm as lgb

booster = lgb.Booster(model_file="price.lightgbm.txt")

# Same matrix as above: categorical columns hold the codes from the note, NaN for missing.
X = np.array([[120.5, 3, 0], [80.0, 2, np.nan]], dtype=np.float64)
print(booster.predict(X))
```

LightGBM's model file already records which columns are categorical, so a plain numeric matrix is
enough.

What could come next is in [ROADMAP.md](ROADMAP.md).

## Building from source

Prerequisites: Emscripten 7.0.5 (for example from Homebrew), CMake 3.28 or newer, Ninja, Node 24,
and a native C++ compiler for the parity test. The Python check also needs
[uv](https://docs.astral.sh/uv/).

```sh
git submodule update --init --recursive   # XGBoost v3.4.2, LightGBM v4.7.0 and their submodules
engine/build.sh wasm                      # builds fasttree.wasm and, after it, fasttree-mt.wasm into
                                          # web/src/engine/gen/ (engine/build.sh wasm-mt: only the threaded one)
cd web
npm ci
npm run dev                               # development server
npm run build                             # static site in web/dist/
```

`web/dist/` is a plain static site with relative URLs: copy it to any web host, at the root or under
a sub-path. It needs no special headers: on a host that sends none (GitHub Pages), the service
worker adds them and the page reloads once; on a host that sends them itself, nothing more is
needed. Without them the page still works, on one thread per model. The test suite serves it under `/fasttree/`, as GitHub
Pages would.

Every push to `main` is built (Emscripten 7.0.5), unit-tested, checked against a speed baseline
and published to GitHub Pages by [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml);
a separate parity job (native against WebAssembly) must pass before the page is published. The
engine build is cached, so most runs take a couple of minutes. The speed check
(`npm run profile:check`) compares the cost of each training stage with
`web/scripts/profile-baseline.json`, by relative cost, so a slower runner does not fail it. After a
real speed-up or slowdown, refresh the baseline with `npm run profile:baseline`.

## Tests

| Command | What it checks |
|---|---|
| `cd web && npm test` | Unit tests (Vitest): CSV parsing, type and task detection, encoding, splits, sampler, pruner, metrics, tuner against the real engine, model files, prediction and its reasons, decimal commas and dates, data warnings, graph numbers, data checks and made columns, baselines, score ranges, the tree reader, the page's suggestions and undo, helper workers, several labels, weighted rare answers, the cut-off, forecasting (one and several series, steps in time), worker protocol, filter conditions, page state. |
| `cd web && npm run test:highmem` | Opt-in (about 14 s and 2.5 GB of memory, skipped by `npm test`): the engine wrapper with the heap filled past 2 GB. |
| `engine/test/parity.sh` | Builds the engine natively and to WebAssembly and compares 12 training cases (see above). Ends with `parity ok: 12 cases`. |
| `cd web && npm run profile:check` | Speed regression gate: trains a 20,000-row case, times each stage and fails when a stage costs clearly more than in `web/scripts/profile-baseline.json`. Also runs in CI. |
| `cd web && npm run quality` | Accuracy benchmark (not part of `npm test`): trains the real path on a few data sets with a fixed time (`QUALITY_BUDGET_MS`, 30 s by default) and prints held-out scores as JSON (`QUALITY_OUT=file` writes them). `Iris.csv` is in the repo; the other files are not and are read from `QUALITY_DATA_DIR` (default: the repo root). A data set whose file is missing is skipped. |
| `cd web && npm run python-check` | Exports raw models from the WebAssembly build and checks them in the Python `xgboost` and `lightgbm` packages. Creates `web/scripts/.venv` with uv. Then runs exported **Python code** projects and compares their answers with the page's. |
| `cd web && npm run e2e` | Browser end-to-end tests (Playwright) in Chrome (Chromium) against the production build served under `/fasttree/`: train, download, predict, reload a model file, Stop, a three-class target, the example data, the row filter (simple and SQL), graphs, a row typed by hand, the "why" column, a reload that keeps the session, Excel and Parquet files, decimal commas, the give-away warning, working offline, several labels in one column and several yes/no columns, weighting rare answers, the cut-off slider, the grid of true against given answers, a forecast with its check on held-back history and a saved forecasting model used on a newer file, bad files, the licence notices, no console errors, no requests to other origins, and a page that stays responsive while training. Run `npx playwright install chromium` once first. |
| `cd web && npm run e2e:all` | The same tests in Chrome, Firefox and WebKit, for a release. Run `npx playwright install` once first. |

## Project layout

```
engine/
  CMakeLists.txt      builds both libraries, the shim and the WebAssembly modules (plain and threaded)
  build.sh            engine/build.sh wasm | wasm-mt | native
  src/                the C shim (ft_api.h and its XGBoost and LightGBM halves)
  test/               native vs WebAssembly parity test
  third_party/        xgboost (v3.4.2) and lightgbm (v4.7.0) submodules
web/
  src/engine/         typed wrapper over the WebAssembly module (gen/ holds the build output)
  src/data/           CSV parsing, column and task detection, encoding, splits
  src/tuner/          seeded RNG, search spaces, warm starts, sampling ladder, TPE sampler, pruner,
                      metrics, trials, scheduler, helper workers, the finish (mix, seeds, correction)
  src/model/          .fasttree.json files, prediction, Python export, the one-file model page
  src/worker/         Web Worker and its message protocol (only the worker loads WebAssembly)
  src/filter/         the row filter: conditions to SQL, and the DuckDB session (loaded on demand)
  src/import/         Excel and Parquet files turned into CSV (loaded on demand)
  src/ui/             the page (Preact)
  tests/              unit tests
  e2e/                Playwright tests
  scripts/            Python check, speed gate (profile) and accuracy benchmark (quality)
  public/             files copied into the site as-is (third-party notices, the service worker
                      that works offline and adds the headers for threads, DuckDB's Parquet extension)
docs/superpowers/     the first design (specs/) and plan (plans/); history, see the notes at their top
spike/                the throwaway feasibility spike (reference only)
NOTICE                licences of all third-party code in the built site
```

## Licences

fasttree's own code is licensed under the Apache License 2.0; see [`LICENSE`](LICENSE).

The page ships compiled code from XGBoost (Apache License 2.0) and LightGBM (MIT License), the
third-party code they bundle (dmlc-core, Eigen, fmt, fast_double_parser, nanoarrow), the Emscripten
runtime, and the JavaScript libraries Preact and PapaParse (MIT). The row filter adds DuckDB and
DuckDB-Wasm (MIT) with the third-party code in DuckDB's source tree, Apache Arrow JS and
FlatBuffers (Apache License 2.0) and tslib (0BSD). Excel files are opened with fflate (MIT). The typeface is Atkinson Hyperlegible Next (SIL
Open Font License 1.1). Their licence texts are in
[`NOTICE`](NOTICE); the same file is published with the site as `THIRD_PARTY_NOTICES.txt` and linked
from the page footer.
