# Future scope

What fasttree could do next. Nothing here is built yet or promised. The order within each part is
the suggested order of work. What the page does today, and its limits, are in the
[README](README.md).

Two rules hold for everything below: the data never leaves the computer, and the page stays usable
by someone who does not code.

## Next: gaps in what is already there

| What | Why | Size |
|---|---|---|
| Save a join with the model | A file to predict must already hold the joined columns. The page could ask for the second file again and join it itself, here and in the exported Python code. | Medium |
| Full check of the light look and of screen readers | The newest screens were mostly looked at in the dark look. | Small |
| Honest range for forecasts of direction | Neighbouring periods overlap, so the range shown is too narrow. Resampling whole blocks of time would fix it. | Small |
| Choose the Excel sheet | Only the first sheet is read. | Small |
| Times of day | Hourly data cannot be forecast, and the hour of a timestamp is not used. | Medium |
| More made columns | Days between two dates, number ranges, "if this then that", rolling averages. | Medium |

## Later: better models

- **Classification over time.** Forecast a category, not only a number or up and down: will this
  customer leave next month?
- **Text columns.** Only length, word count and "contains a word" are used today. Counting the
  words that matter would need no new library.
- **Suggested columns.** Try ratios and differences automatically, and keep one only if it helps on
  rows that were held back.
- **Forecast several steps as one path**, with ranges that hold for the whole path and not only for
  each date.
- **Ranges for single answers** ("between 280,000 and 340,000") for ordinary number models too,
  checked on held-back rows.
- **Finding odd rows** without a column to predict: unusual payments, broken sensors.
- **Grouping similar rows** without a column to predict, such as kinds of customers.

## Later: using a model

- **A page for one model.** Export a single HTML file with a form that answers for one row, to hand
  to a colleague who never opens fasttree.
- **Export to ONNX or plain SQL**, so a model can run in a database or another program.
- **Check over time.** Open a saved model with a new file that holds the answers, and keep a
  history of its score over the months.
- **A project file** that holds the data choices, all models and the history, to move between
  computers. Today these stay in one browser.

## Later: size and speed

- **Faster training on many cores.** Threads inside one model need two server headers that GitHub
  Pages cannot set; another host could.
- **Bigger files.** WebAssembly is limited to 4 GB here. 64-bit memory would lift that as browsers
  support it.
- **Training on a sample first**, then on all rows with the best settings, for large files.
- **GPU training** through WebGPU. This is research: the browser builds used here run on the
  processor only.

## Further out

- **Other languages** for the page.
- **A desktop app** with the same screens, for large files and no browser limits.
- **More libraries**, such as CatBoost, if one compiles to WebAssembly from unmodified source.
- **Plain-language questions** ("which homes are priced too low?") answered by a small model that
  runs in the tab. It would be a large download, so only on request.

## Not planned

- **Accounts, uploads or a server.** They would break the promise that data stays on the computer.
- **Trading advice.** On daily Bitcoin prices the page found nothing better than repeating the last
  price. More settings will not change that; it needs other data.
- **Image or sound models.** Tree models are the wrong tool for them.
