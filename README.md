# fasttree

fasttree is a web page that builds a prediction model from a spreadsheet, with no coding and no
machine-learning knowledge needed. You drop in a CSV file, say which column you want to predict and
which columns may help, and press Train. The page then trains and tunes two well-known gradient
boosting libraries, XGBoost and LightGBM, shows how well each one did, and lets you download the
better model or use it straight away to fill in predictions for a new CSV file. It is meant for
people who have tabular data and a question about it (a price, a yes/no outcome, a category), but
no time or wish to write Python. Everything runs inside your browser tab: your data is never
uploaded anywhere, and the page works from any static web host.

## Using it

Open the hosted page (or your own build, see below) in a current desktop browser.

1. **Your data.** Choose or drag in a CSV, Excel (`.xlsx`, first sheet) or Parquet file with
   column names in the first row. No file at hand? **Try it with example data** loads 500
   made-up home sales. The data and any model you train are kept in this browser's own storage,
   so reloading or closing the page does not lose them; **Start over** forgets them.
2. **What to predict.** The page shows the first rows of your data. Click the name of the column
   the model should learn to fill in (or pick it from the list). The page says in a sentence what
   it understood: a number, one of two answers, one of several categories, or several labels at
   once. Where another reading is possible you can switch to it.

   **How this was decided, and what happens when you train** unfolds the reasoning: what the page
   counted in the column (filled and empty cells, numbers or text, how many different values),
   the rule that applied, and every way the column could be predicted, with the reason for each
   one that is not possible. Pick another there to overrule the page: a number with up to 50
   different values can be made categories, and a number in a file with dates can be forecast
   over time. Below that, a step-by-step account of what pressing Train will do with your
   current choices: which rows are set aside, how the columns are prepared, what the search aims
   at and for how long, and how the result is checked.

   **Several labels per row** come in two shapes. A column whose cells list labels
   (`urgent; billing`, separated by `;`, `|` or `,`) is recognised as such: the model then says
   for each label whether a row has it, and an empty cell means none. Or, with a yes/no column
   chosen, open **Predict more yes/no columns at the same time** and tick the others: every
   ticked column gets its own answer.
3. **Train the model.** That is all that is needed: press the button. It searches for about 2
   minutes unless you change that, runs in the background, and the page stays responsive. You can
   **finish now with the best so far** at any time.

   **Forecast it over time.** When the column is a number and the file has a date column, the
   rows can be treated as a history (sales per day, revenue per month, one row per date): tick
   the box, say which column holds the dates, whether the file holds several histories (one per
   shop, product, account…), and how many steps to look ahead. The model then learns from
   earlier values of the column and is checked on the latest fifth of the history, which it never
   sees while learning. Columns whose future values you will really have (a planned price, a
   promotion, a holiday) can be ticked as **known in advance**: add rows after the end of the
   history with the date and those columns filled in and the value left empty. For daily
   amounts (sales, visits, payments) you can say that **a date missing from the file counts as
   0**, and pick a country whose **public holidays** the model is told of (United States, United
   Kingdom, Germany, France, Canada, Australia, India; worked out from the calendar on the page).

   **Which rows are set aside.** By default a fifth of the rows, picked at random, is kept away
   from training for the final check. In a file with a date column you can set aside **the
   latest fifth by date** instead: the model is then judged on a period after the one it learned
   from, as a loan or churn model is really used.

   **Rules the model must follow.** For a number column you can demand that a higher value never
   lowers, or never raises, the answer (a higher income must never look riskier). The libraries
   enforce it while they grow the trees.

   Before training the page points out what is **worth a look**: a column that gives the answer
   away almost exactly (often one that is only filled in once the answer is known), very few
   rows, an answer that is very rare, or many empty answers. None of these stops training.

   **Graphs of your data** shows any column you pick: how its values are spread, and how they go
   with the column you are predicting (a dot per row, or the average or share per group).

   Two things are folded away until you want them:
   - **Use only some of the rows.** Build a filter from conditions such as `city is Lyon` and
     `price is more than 100000`, joined by "all" or "any", or write the condition in SQL. The
     page shows how many rows the filter keeps before you use it, and your other choices are kept.
     The filter runs in [DuckDB](https://duckdb.org), which is fetched (about 8 MB compressed) only
     when you open the filter, and like everything else runs inside the tab.
   - **Choose the columns it learns from, and how long it searches.** Columns that look like IDs,
     that only count the rows, or that hold a single repeated value start unticked. A date column (`2024-03-09`, `09/03/2024`,
     `09.03.2024`) is used through four number columns made from it: year, month, day and
     weekday. For answers that are categories, **Pay more attention to rare answers** weights
     rows so that every answer counts the same in total: the model misses fewer rare ones, at the
     price of more false alarms. Each column is read as a number or a
     category; the page guesses which, and you can change it (a column can only be a number if its
     cells read as numbers). Numbers may be written like `1234.5`, `1,234.5`, `$1,200`, `-€5` or
     `45%` (read as 45). A column written with decimal commas (`3,5`, `1.234,5`, as in files that
     separate cells with `;`) is recognised and read correctly. The search takes Quick (about 30 seconds),
     Balanced (about 2 minutes) or Thorough (about 10 minutes).
   The page is laid out as a workbench: steps, columns and trained models at the left, the first
   100 rows in a grid in the middle, and the model's settings at the right with **Train** always
   in view (also Ctrl or Cmd with Enter). It is dark; the sun button switches to a light look.

4. **Your model is ready.** One sentence says how good the model is on rows it had not seen: how
   far off its guess was on average for a number, or how often it was right for a category. A
   strip of figures follows (how often right, what it finds, false alarms, AUC, KS, how many rows
   it was checked on); on a wide screen the results are laid out as a dashboard, the picture next
   to what drove the answers and the deeper checks. Below
   it, a picture of its guesses against the true values on those rows. For categories: per
   answer, how many of its rows were found and how often the model was right when it gave that
   answer, plus the grid of true against given answers (up to six answers). For two answers a
   slider sets **from which chance the second answer is given** (in whole percents, and in
   tenths of a percent below 1% and above 99%, for answers as rare as fraud), showing at once
   how many rows that finds and how many false alarms it costs; the choice is saved with the
   model.
   **Choose the cut-off by money** takes what a catch is worth and what a false alarm and a miss
   cost, and shows which cut-off would have earned most. **Scorecard numbers** gives KS, Gini and
   the rows in tenths by score with lift; **Do its chances come true?** sets the chances it gave
   against how often the answer was true. **Compare groups** takes any column (a region, an age
   band) and shows, per group, how often the model is right, whom it gives the answer to and whom
   it wrongly flags. Then a chart of the columns it paid most attention to. **Download a report**
   writes all of this, with the settings and the limits, as one HTML page that prints; it
   includes three of the rows the model was checked on (its lowest, a middle and its highest
   answer) with the columns that moved each answer most.
   After a change (a filter, other columns) and a second training, the earlier result is shown
   next to the new one. **Save the model to a file** writes a
   `.fasttree.json` file. **Scores, every model and the settings used** unfolds one row per
   library with its validation score (RMSE for numbers, log loss for classes, plus MAE and R², or
   accuracy and AUC), the number of settings tried, **Raw model for Python** (the library's own
   model file), and the ranges searched with the settings chosen. **Change something and train
   again** brings the choices back.
   For a forecast the picture is the held-back end of the history next to what the model would
   have forecast for it, and the sentence compares its misses with simply repeating the value
   from that many steps earlier. Below it, the held-back part period by period (for each the
   model had learned only from the dates before it) and the miss per number of steps ahead.
5. **Use the model.** A forecasting model gives the next steps after the end of a history: the
   data on screen, or a newer file with the same columns. You get a chart per series and a file
   with the date, the forecast and the range it usually lands in. For other models: **Try one by hand**: type the values of one row and the answer appears at
   once, with **why**: which columns moved it and by how much (exact SHAP values computed by the
   library itself). For a whole file, choose a CSV, Excel or Parquet file with the same feature
   columns (order does not matter, extra
   columns are ignored, the target column may be missing). If the file does hold the target
   column (at least 30 rows with an answer), the page also **scores the model on it** and lets
   you compare groups of its rows; this works for a model loaded from a file too, so a model can
   be checked months later on rows whose outcome has become known. The page compares the file with the
   rows the model learned from and says when a column has moved (population stability index), a
   sign that the answers deserve less trust. You get the same file back with a
   `prediction` column added, plus `probability` for yes/no targets or one `probability_<class>`
   column per class. For a yes/no target the page says whose chance it is, as in
   `The "probability" column is the chance of "yes".` Tick the box to also get a `why` column
   naming the three columns that moved each answer most. A several-labels model writes the
   labels it gives each row in `prediction` and one `probability_<label>` column per label (or,
   for several yes/no columns, `prediction_<column>` and `probability_<column>` for each). Instead of training first, you can **load
   the model file** you saved earlier, on any computer; that link is always at the bottom of the
   page.

A category value the model never saw in training is treated as missing, and the page says how
many there were. A missing feature column is an error that names the column.

## Real XGBoost and LightGBM

The models are trained by the libraries' own C++ code, not by a re-implementation:

- XGBoost **3.4.2** and LightGBM **4.7.0** are git submodules pinned to those release tags and are
  never edited. They are compiled with Emscripten to WebAssembly (`-fwasm-exceptions -msimd128`,
  single-threaded, no OpenMP) and linked, together with a thin C shim, into one module,
  `fasttree.wasm`. The shim only maps its calls onto each library's public C API; all algorithm code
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
- **Module size.** `fasttree.wasm` is 5,947,662 bytes (about 5.9 MB) raw, 954,560 bytes with
  brotli (quality 11) and 1,458,400 bytes with gzip -9. Its JavaScript loader is 86 KB.

## Limits

- **Cores.** Each library runs single-threaded (threads would need special server headers), so
  the page uses more processor cores by running whole trials side by side in up to three helper
  workers, each with its own copy of the engine and the data. The search tries more settings in
  the same time; one model is not trained faster. Large data gets fewer helpers so the copies fit
  in memory.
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
  at least 5 rows with it and 5 without. A label is given from a chance of 50% on; the slider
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
- **No GPU**, no distributed training, no ranking objectives, and no text feature engineering.
- **No CatBoost.** It was considered and dropped before a WebAssembly build was attempted; the
  project uses the two libraries that were shown to compile from unmodified source.
- **Browsers.** Built for and tested in current desktop Chrome. Edge, Firefox and Safari should work but are no longer tested. They need WebAssembly SIMD and
  exception handling. One build serves all of them. Mobile browsers are not a target.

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
  sound model; that first trial may use at most a quarter of the budget. The next trials sample
  settings at random; after 10 trials per library, a TPE sampler (as in Optuna) proposes settings
  that look like the best 20% so far. The libraries take turns until each has 10 trials; after
  that, 70% of trials go to the one that is ahead.
- **Rounds.** The number of trees is not searched: up to 2,000 rounds with early stopping after
  50 rounds without improvement. From the sixth trial on, a median pruner stops a trial that is
  worse than the median of earlier trials at the same round.
- **Searched ranges.** XGBoost (`tree_method=hist`): `eta`, `max_depth`, `min_child_weight`,
  `subsample`, `colsample_bytree`, `lambda`, `alpha`, `gamma`. LightGBM: `learning_rate`,
  `num_leaves`, `min_data_in_leaf`, `feature_fraction`, `bagging_fraction`, `lambda_l1`,
  `lambda_l2`. The results (under "Scores, every model and the settings used") list the exact ranges.
- **Final model.** After the budget, each library's best settings are refit on all rows with the
  best round count found in validation ("Finishing"). The leaderboard shows the validation loss
  the search aimed at, and the scores on the rows set aside.
  Tuning optimises RMSE for numbers and log loss for classes.

## The model files

**`<target>-<engine>.fasttree.json`** is what the Predict step loads. It is one JSON file with
`format: "fasttree-model"`, the engine name and version, the task, the target name, class labels,
the feature columns in order with their types, the category-to-code mappings, the chosen settings,
the scores, and the library's own model as a string. Where they apply it also holds the correction
of chances, the cut-off, the rules, how each column was spread in training (for the moved-data
check), the second model of a mix with its share, and for a forecast one model per look-ahead.
Files saved by earlier versions still load.

**Raw model for Python** is the library's native model on its own: `<target>.xgboost.json` (XGBoost
JSON) or `<target>.lightgbm.txt` (LightGBM text). The note "What Python needs to know" beside the
download lists what you must reproduce:

- the feature columns, in order;
- for each categorical column, the code of every category (codes start at 0);
- missing values, and categories the model never saw, are passed as `NaN`;
- for classification, the class labels in index order. Binary models output the probability of
  class 1, the second label; the note names it, as in `The "probability" column is the chance of
  "yes".` Multiclass models output one probability per class.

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

## Building from source

Prerequisites: Emscripten 7.0.4 (for example from Homebrew), CMake 3.28 or newer, Ninja, Node 24,
and a native C++ compiler for the parity test. The Python check also needs
[uv](https://docs.astral.sh/uv/).

```sh
git submodule update --init --recursive   # XGBoost v3.4.2, LightGBM v4.7.0 and their submodules
engine/build.sh wasm                      # builds fasttree.wasm into web/src/engine/gen/
cd web
npm ci
npm run dev                               # development server
npm run build                             # static site in web/dist/
```

`web/dist/` is a plain static site with relative URLs: copy it to any web host, at the root or under
a sub-path. It needs no special headers. The test suite serves it under `/fasttree/`, as GitHub
Pages would.

Every push to `main` is built, unit-tested and published to GitHub Pages by
[`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) (the engine build is cached, so
most runs take a couple of minutes).

## Tests

| Command | What it checks |
|---|---|
| `cd web && npm test` | Unit tests (Vitest): CSV parsing, type and task detection, encoding, splits, sampler, pruner, metrics, tuner against the real engine, model files, prediction and its reasons, decimal commas and dates, data warnings, graph numbers, helper workers, several labels, weighted rare answers, the cut-off, forecasting (one and several series, steps in time), worker protocol, filter conditions, page state. |
| `cd web && npm run test:highmem` | Opt-in (about 14 s and 2.5 GB of memory, skipped by `npm test`): the engine wrapper with the heap filled past 2 GB. |
| `engine/test/parity.sh` | Builds the engine natively and to WebAssembly and compares 12 training cases (see above). Ends with `parity ok: 12 cases`. |
| `cd web && npm run python-check` | Exports raw models from the WebAssembly build and checks them in the Python `xgboost` and `lightgbm` packages. Creates `web/scripts/.venv` with uv. Ends with `python check ok: 6 models`. |
| `cd web && npm run e2e` | Browser end-to-end tests (Playwright) in Chrome (Chromium) against the production build served under `/fasttree/`: train, download, predict, reload a model file, Stop, a three-class target, the example data, the row filter (simple and SQL), graphs, a row typed by hand, the "why" column, a reload that keeps the session, Excel and Parquet files, decimal commas, the give-away warning, working offline, several labels in one column and several yes/no columns, weighting rare answers, the cut-off slider, the grid of true against given answers, a forecast with its check on held-back history and a saved forecasting model used on a newer file, bad files, the licence notices, no console errors, no requests to other origins, and a page that stays responsive while training. Run `npx playwright install chromium` once first. |

## Project layout

```
engine/
  CMakeLists.txt      builds both libraries, the shim and the WebAssembly module
  build.sh            engine/build.sh wasm | native
  src/                the C shim (ft_api.h and its XGBoost and LightGBM halves)
  test/               native vs WebAssembly parity test
  third_party/        xgboost (v3.4.2) and lightgbm (v4.7.0) submodules
web/
  src/engine/         typed wrapper over the WebAssembly module (gen/ holds the build output)
  src/data/           CSV parsing, column and task detection, encoding, splits
  src/tuner/          seeded RNG, search spaces, TPE sampler, pruner, metrics, trials, scheduler
  src/model/          .fasttree.json files and prediction
  src/worker/         Web Worker and its message protocol (only the worker loads WebAssembly)
  src/filter/         the row filter: conditions to SQL, and the DuckDB session (loaded on demand)
  src/import/         Excel and Parquet files turned into CSV (loaded on demand)
  src/ui/             the page (Preact)
  tests/              unit tests
  e2e/                Playwright tests
  scripts/            Python check
  public/             files copied into the site as-is (third-party notices, the service worker,
                      DuckDB's Parquet extension)
docs/                 design document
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
