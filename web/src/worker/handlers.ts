import { CsvError, parseCsv, type Table } from '../data/csv';
import { describeColumn } from '../data/describe';
import { detectColumns, detectTask, parseNumber, sizeWarning } from '../data/detect';
import { withSeen } from '../data/drift';
import { DataError, buildSchema, encodeTraining, madeFor, monotoneOf, subset, withBalance, type Encoded, type Schema } from '../data/encode';
import { askedOf, dayNumber, describingTable, isoDate, readHistory, rowsBetween, rowsKnownBefore, stepRows, stepsFor, timeSplit, type ForecastSpec } from '../data/forecast';
import { compareGroups } from '../data/groups';
import { checkData } from '../data/checks';
import { NO_RECIPE, applyRecipe, sourcesOf } from '../data/recipe';
import { baselines, type Baselines } from '../tuner/baseline';
import { perRow, rangeOf, repeatedRange, type ScoreRange } from '../tuner/range';
import { datePartName, type Reading } from '../data/reading';
import { TEST_MIN_ROWS, describeSplitError, makeSplits, testSplit, timeTestSplit } from '../data/split';
import { finish, testTruth, type Candidate } from '../tuner/finish';
import { finishForecast } from '../tuner/forecastFit';
import { Rng } from '../tuner/rng';
import { surprisesOf, type Surprises } from '../tuner/surprises';
import { EngineError, isMemoryError, type Engine } from '../engine/types';
import { ModelFileError, buildModelFile, parseModelFile, type ModelFile } from '../model/modelFile';
import { forecastNext, formatValue, predictOne, predictTable, thresholdOf, whatIf, type Truth } from '../model/predict';
import { fileColumns, writtenCells } from '../data/reading';
import { dataWarnings } from '../data/warnings';
import { RemoteHelper, finishThreads, helperCount, planCores, splitTask, threadsEach, threadsFor, type Helper, type HelperPort } from '../tuner/helper';
import { BUDGETS, tune, type EngineResult, type TuneProgress } from '../tuner/tune';
import type { Task } from '../types';
import type { Example, Request, Response } from './protocol';

/** Rows sent to the page so the person can see their data. */
const PREVIEW_ROWS = 100;

export interface HandlerDeps {
  loadEngine(): Promise<Engine>;
  now(): number;
  yieldToEvents(): Promise<void>;
  /** Starts one more worker for the search; absent where workers cannot start workers. */
  createHelper?(): HelperPort;
  /** Processor cores the browser reports. */
  cores?: number;
  /** Tests only: replaces the effort's time budget. */
  budgetMs?: number;
}

export type Post = (r: Response) => void;

const SEED = 42;
/** Copies of the feature matrix held per label while searching (two libraries, training and validation rows, the libraries' own copies), and the room there is for them. */
const LABEL_COPIES = 8;
const LABEL_MEMORY = 1.5 * 1024 * 1024 * 1024;
export const MEMORY_MESSAGE = "This data is too large for the browser's memory. Try fewer rows or columns.";
const NO_MODEL_PREFIX = 'No model could be trained.';
/** Look-aheads of a forecast that get a model of their own, and the size of data from which fewer do. */
const MAX_STEP_MODELS = 8;
/** A file of at most this many rows is trained on again in other splits, to show how much the score moves. */
const REPEAT_ROWS = 1000;
const HEAVY_CELLS = 1_000_000;
/** A quarter of the search time may go on extra seeds of the winning settings. */
const seedBudget = (effort: keyof typeof BUDGETS, override?: number): number => (override ?? BUDGETS[effort]) / 4;

/** The finished models' answers for the rows set aside, kept to compare groups of those rows. */
interface Checked { source: Int32Array; y: Float32Array; preds: Float64Array[]; task: Task; numOutputs: number }

/** The same for the last predicted file that held the answers: its own rows, and the model that answered. */
interface FileChecked { table: Table; truth: Truth; model: ModelFile }

/** A problem with the request itself (wrong order, unknown name): reported, not fatal. */
class RequestError extends Error {}

class Cancelled extends Error {}

/** Training run state. `phase` is the last reported progress phase; a tuning-phase cancel only acts while it is 'tuning'. */
interface Run { phase: TuneProgress['phase']; cancelled: boolean; discard: boolean; }

/** Three of the rows set aside (the lowest, a middle and the highest answer), each with the reasons for it. */
function examplesOf(engine: Engine, m: ModelFile, t: Table, c: Checked): Example[] {
  const pred = c.preds[0];
  if (!pred || c.source.length < 3) return [];
  const k = c.numOutputs;
  // What a row is ordered by: its number, its chance of the second answer, or how sure the model is of its pick.
  const key = (i: number): number => {
    if (k === 1) return pred[i]!;
    let best = 0;
    for (let j = 0; j < k; j++) best = Math.max(best, pred[i * k + j]!);
    return best;
  };
  const order = Array.from(c.source, (_, i) => i).sort((a, b) => key(a) - key(b));
  const picks: [string, number][] = c.task === 'regression'
    ? [['The lowest answer', order[0]!], ['A middle answer', order[order.length >> 1]!], ['The highest answer', order[order.length - 1]!]]
    : c.task === 'binary'
      ? [['The lowest chance', order[0]!], ['A middle chance', order[order.length >> 1]!], ['The highest chance', order[order.length - 1]!]]
      : [['Where it was least sure', order[0]!], ['A middling case', order[order.length >> 1]!], ['Where it was most sure', order[order.length - 1]!]];
  const target = t.columns[t.headers.indexOf(m.schema.target)];
  return picks.map(([title, i]) => {
    const row = c.source[i]!;
    const values: Record<string, string> = {};
    for (const f of m.schema.features) {
      const col = t.headers.indexOf(f.name);
      // As the file wrote it: the model reads decimal commas itself.
      values[f.name] = col < 0 ? '' : (t.raw?.[f.name]?.[row] ?? t.columns[col]![row] ?? '');
    }
    // The reasons come from the finished model, which has since learned from this row too; the answer
    // shown is the one given before that, the one the check counted.
    const now = predictOne(engine, m, values);
    const sc = m.schema;
    let prediction: string;
    let probability: number | null = null;
    if (c.task === 'regression') prediction = formatValue(pred[i]!);
    else if (c.task === 'binary') {
      const yes = pred[i]! >= thresholdOf(sc);
      prediction = sc.classLabels[yes ? 1 : 0] ?? '';
      probability = yes ? pred[i]! : 1 - pred[i]!;
    } else {
      let best = 0;
      for (let j = 1; j < k; j++) if (pred[i * k + j]! > pred[i * k + best]!) best = j;
      prediction = sc.classLabels[best] ?? '';
      probability = pred[i * k + best]!;
    }
    // Reasons speak for or against the finished model's own answer: where the two differ, they would mislead.
    if (c.task !== 'regression' && now.prediction !== prediction) return null;
    const { cut: _cut, ...rest } = now;
    return { title, actual: (target?.[row] ?? '').trim(), answer: { ...rest, prediction, probability } };
  }).filter((x): x is Example => x !== null);
}

function numClassOf(task: Task, schema: Schema): number {
  if (task === 'multiclass' || task === 'multilabel') return schema.classLabels.length;
  return task === 'binary' ? 2 : 1;
}

/**
 * The worker's state and message handling, free of `self`/`postMessage` so it runs in Node.
 * `handle` is re-entrant only for `cancel`; any other request during training is refused.
 * After a fatal error the instance must be discarded (the worker is restarted).
 */
export class Handlers {
  private enginePromise: Promise<Engine> | null = null;
  private table: Table | null = null;
  private trained: ModelFile[] = [];
  private loaded: ModelFile | null = null;
  private run: Run | null = null;
  private check: Checked | null = null;
  private fileCheck: FileChecked | null = null;
  /** The row numbers of the last whole file read (null: each is its place plus 2), for a filtered copy of it. */
  private sourceRows: Uint32Array | null = null;

  constructor(private readonly deps: HandlerDeps) {}

  async handle(req: Request, post: Post): Promise<void> {
    if (req.type === 'cancel') {
      // The UI says which phase it saw. A stop meant for the search that arrives once the worker
      // is already finishing is ignored, so the run completes; only a stop during finishing discards.
      const run = this.run;
      if (run) {
        if (req.phase === 'finishing') run.discard = true;
        else if (run.phase === 'tuning') run.cancelled = true;
      }
      return;
    }
    if (this.run) {
      post({ type: 'error', message: 'training is in progress', fatal: false });
      return;
    }
    let schema: Schema | null = null;
    try {
      switch (req.type) {
        case 'loadCsv': {
          const t = await parseCsv(req.file, req.hints);
          const recipe = req.recipe ?? NO_RECIPE;
          if (!req.fileRows) this.sourceRows = t.fileRow ?? null;
          else if (req.fileRows.length === t.rows) {
            // A filtered copy: its rows by their number in the whole file, as read when it was loaded.
            const whole = this.sourceRows;
            t.fileRow = Uint32Array.from(req.fileRows, (i) => whole?.[i] ?? i + 2);
          }
          const removed = applyRecipe(t, recipe);
          if (t.rows === 0) throw new CsvError('No rows are left after leaving those out.');
          this.table = t;
          this.check = null;
          // The columns made by the person are shown with the file's own.
          const own = [...fileColumns(t), ...(t.made ?? []).map((m) => t.headers.indexOf(m.name))];
          const columns = detectColumns(t);
          const written = own.map((c) => writtenCells(t, c));
          const preview: string[][] = [];
          for (let r = 0; r < Math.min(PREVIEW_ROWS, t.rows); r++) preview.push(written.map((c) => c[r] ?? ''));
          post({
            type: 'csvLoaded', headers: own.map((c) => t.headers[c]!), rows: t.rows, columns,
            warning: sizeWarning(t.rows, req.file.size), preview, reading: t.reading ?? { decimalComma: [], dates: {} },
            checks: checkData(t, columns, recipe, removed), removed,
          });
          // Fetch and compile the engine while the person looks at the file, so Train does not wait for it.
          // `engine()` keeps the one promise, so training reuses this load; a failure is retried then.
          void this.engine().catch(() => undefined);
          return;
        }
        case 'detectTask': {
          const t = this.requireTable();
          const i = t.headers.indexOf(req.target);
          const col = t.columns[i];
          if (i < 0 || !col) throw new RequestError(`The column "${req.target}" is not in the loaded CSV.`);
          const detection = detectTask(col);
          post({ type: 'taskDetected', detection, warnings: dataWarnings(t, detectColumns(t), req.target, detection) });
          return;
        }
        case 'describe': {
          post({ type: 'described', id: req.id, summary: describeColumn(this.requireTable(), req.column, req.target, req.task) });
          return;
        }
        case 'train': {
          // Set synchronously, before any await, so a cancel that follows at once is seen.
          const run: Run = { phase: 'tuning', cancelled: false, discard: false };
          this.run = run;
          const helpers: Helper[] = [];
          try {
            const t = this.requireTable();
            this.check = null;
            const ctl = { now: this.deps.now, yieldToEvents: this.deps.yieldToEvents, stopped: () => run.discard };
            let last: TuneProgress | null = null;
            const onStep = (note: string) => {
              if (last) post({ type: 'progress', progress: { ...last, phase: 'finishing', note } });
            };
            /** What the search runs on, and what to do with what it finds. */
            let dev: Encoded;
            let dropped: number;
            let complete: (engine: Engine, results: EngineResult[]) => Promise<Candidate[]>;
            let kept: { all: Encoded; test: Int32Array } | null = null;
            /** Every row and those set aside, for the simple answers the model is held against. */
            let whole: Encoded | null = null;
            let test: Int32Array | null = null;
            if (req.forecast) {
              const what = req.forecast.what;
              if (req.task !== (what === 'direction' ? 'binary' : 'regression')) throw new RequestError('Only a number can be forecast.');
              // Learn from rows built out of the history; the latest dates are held back twice over:
              // one part to choose settings on, the very latest to check the finished forecast.
              const history = readHistory(t, req.target, req.forecast, req.features);
              const longest = stepRows(history, history.spec.horizon);
              const split = timeSplit(longest.moments, history.spec.horizon);
              const rows = askedOf(history, longest);
              const built = buildSchema(describingTable(history, rows), req.target, req.task, history.features);
              const made = madeFor(t, [req.target, ...history.spec.carried, ...(history.spec.known ?? [])]);
              const described: Schema = { ...built, forecast: history.spec, ...readingOf(t, req.target, history.spec, made.flatMap(sourcesOf)), ...(made.length > 0 ? { made } : {}) };
              const e = encodeTraining(rows, described);
              // How the rows it learns from are spread, to compare a later history with.
              // The year only ever grows, so a later history always differs in it: not a sign that anything moved.
              const year = datePartName(history.spec.date, 'year');
              // A series that keeps growing always moves: its own latest part says how much is usual.
              const spread = withSeen(described, e, rowsBetween(longest.moments, split.testFrom, Infinity));
              const s: Schema = { ...spread, features: spread.features.map((f) => (f.name === year ? described.features.find((d) => d.name === f.name)! : f)) };
              schema = s;
              const before = rowsBetween(longest.moments, -Infinity, split.testFrom);
              const train: number[] = [];
              const valid: number[] = [];
              // Rows dated just before the validation part are left out of learning: their values
              // came after the first validation forecast had to be made.
              const known = new Set(rowsKnownBefore(longest.moments, split.validFrom));
              before.forEach((row, i) => {
                if (longest.moments[row]!.day >= split.validFrom) valid.push(i);
                else if (known.has(row)) train.push(i);
              });
              dev = { ...subset(e, before), folds: [{ train: Int32Array.from(train), valid: Int32Array.from(valid) }] };
              if (what) {
                // One model for the one date asked about, checked like any other on rows it never saw: the latest.
                const early = rowsKnownBefore(longest.moments, split.testFrom);
                const place = new Map(Array.from(early, (row, i) => [row, i] as const));
                const at = (rowsOfDev: number[]) => Int32Array.from(rowsOfDev.flatMap((i) => place.get(before[i]!) ?? []));
                dev = { ...subset(e, early), folds: [{ train: at(train), valid: at(valid) }] };
                test = rowsBetween(longest.moments, split.testFrom, Infinity);
                whole = e;
                if (what === 'direction' && [dev.folds![0]!.train, dev.folds![0]!.valid].some((ix) => new Set(Array.from(ix, (i) => dev.y[i])).size < 2)) {
                  throw new DataError(`“${req.target}” only ever moves one way ${history.spec.horizon} ${history.spec.horizon === 1 ? 'step' : 'steps'} ahead in part of this history, so there is no direction to learn. Forecast the value itself instead.`);
                }
              }
              // Dates counted as 0 are moments without a row of the file behind them.
              dropped = Math.max(0, t.rows + (history.spec.fill === 'zero' ? history.filled : 0) - longest.moments.length - history.future);
              const heavy = e.rows * e.cols > HEAVY_CELLS;
              const checkRows = test;
              // No seed averaging: a forecast's model file holds one model per look-ahead, not a list to average.
              if (what && checkRows) complete = (engine, results) => finish(engine, results, {
                all: e, dev, test: checkRows, task: req.task, numClass: numClassOf(req.task, s), schema: s, seed: SEED, ctl, onStep, latest: { column: history.spec.date, from: isoDate(split.testFrom) },
              });
              else complete = (engine, results) => finishForecast(engine, results, {
                history, schema: s, rows: { e, moments: longest.moments }, split, dev, steps: stepsFor(history.spec.horizon, heavy ? 4 : MAX_STEP_MODELS), heavy, seed: SEED, ctl, onStep,
              });
            } else {
              const built = buildSchema(t, req.target, req.task, req.features, req.labelColumns);
              const balance = req.balance === true && req.task !== 'regression';
              let s: Schema = balance ? { ...built, balanced: true } : built;
              const rules = req.task === 'regression' || req.task === 'binary' ? monotoneOf(s, req.monotone) : null;
              if (rules) s = { ...s, monotone: rules.kept };
              const plain = encodeTraining(t, s);
              let all = balance ? withBalance(plain, s) : plain;
              if (rules) all = { ...all, monotone: rules.list };
              s = withSeen(s, all);
              schema = s;
              const final = s;
              // A fifth of the rows is set aside now and looked at once, when the models are finished.
              let split: { dev: Int32Array; test: Int32Array } | null;
              let latest: { column: string; from: string } | undefined;
              if (req.testBy !== undefined && req.task !== 'multilabel') {
                // The latest rows by date are set aside, and the search validates on the latest of the rest:
                // the model is judged on a time it has not seen, as it will be used.
                const order = t.reading?.dates[req.testBy];
                const dates = t.columns[t.headers.indexOf(req.testBy)];
                if (!order || !dates || !all.source) throw new RequestError(`"${req.testBy}" is not a date column of the loaded data.`);
                const days = Float64Array.from(all.source, (r) => dayNumber(dates[r] ?? '', order) ?? NaN);
                const byTime = timeTestSplit(days);
                if (!byTime) throw new DataError(`Too few rows have a date in “${req.testBy}” to set the latest ones aside (it takes ${TEST_MIN_ROWS} dated rows over several dates). Set rows aside at random instead.`);
                const part = subset(all, byTime.dev);
                if (req.task !== 'regression') {
                  const seen = new Set(Array.from(byTime.fold.train, (i) => part.y[i]!));
                  const need = numClassOf(req.task, s);
                  if (seen.size < need) throw new DataError(`The earlier rows by “${req.testBy}” do not hold every answer of “${req.target}”, so nothing can be learned about the missing ones. Set rows aside at random instead.`);
                }
                dev = { ...part, folds: [byTime.fold] };
                split = byTime;
                latest = { column: req.testBy, from: isoDate(byTime.from) };
              } else {
                split = testSplit(all.y, splitTask(req.task), new Rng(SEED + 1));
                const part = split ? subset(all, split.dev) : all;
                dev = { ...part, folds: makeSplits(part.y, splitTask(req.task), new Rng(SEED)) };
              }
              dropped = all.droppedRows;
              if (split) kept = { all, test: split.test };
              const every = all;
              whole = all;
              const aside = split ? split.test : null;
              test = aside;
              complete = (engine, results) => finish(engine, results, {
                all: every, dev, test: aside, task: req.task, numClass: numClassOf(req.task, final), schema: final, seed: SEED, seedBudgetMs: seedBudget(req.effort, this.deps.budgetMs), ctl, onStep, ...(latest ? { latest } : {}),
              });
            }
            const s = schema;
            // Every label trains on its own copy of the rows, in both libraries at once.
            if (dev.labels && dev.x.byteLength * dev.labels.length * LABEL_COPIES > LABEL_MEMORY) {
              throw new DataError(`${dev.labels.length} labels on this much data need more memory than the browser gives a page. Predict fewer labels at once, or use fewer rows or columns.`);
            }
            const engine = await this.engine();
            const numClass = numClassOf(req.task, s);
            const create = this.deps.createHelper;
            // Repeatable: planned for at most 4 cores, so the same data gives the same split of work on any machine with 4 or more.
            const repeatable = req.repeatable === true;
            const cores = repeatable ? planCores(this.deps.cores ?? 1) : (this.deps.cores ?? 1);
            const cells = dev.rows * dev.cols;
            // Several labels: every label has its own copy of the rows in training.
            const n = create ? helperCount(cores, dev.x.byteLength * (dev.labels?.length ?? 1)) : 0;
            // Threads (where the page allows them) share out the cores the trial workers leave.
            const threaded = (engine.maxThreads?.() ?? 1) > 1;
            const each = threaded ? threadsFor(cells, threadsEach(cores, 1 + n)) : 1;
            engine.setThreads?.(each);
            for (let i = 0; i < n; i++) {
              helpers.push(new RemoteHelper(create!(), { type: 'init', e: dev, task: req.task, numClass, seed: SEED, ...(each > 1 ? { threads: each } : {}) }));
            }
            const results = await tune(engine, dev, req.task, numClass, {
              helpers,
              effort: req.effort,
              seed: SEED,
              now: this.deps.now,
              cancelled: () => run.cancelled,
              discard: () => run.discard,
              onProgress: (p) => {
                run.phase = p.phase;
                last = p;
                post({ type: 'progress', progress: p });
              },
              yieldToEvents: this.deps.yieldToEvents,
              ...(req.engines && req.engines.length > 0 ? { engines: req.engines } : {}),
              ...(req.hand ? { hand: req.hand } : {}),
              ...(this.deps.budgetMs !== undefined ? { budgetMs: this.deps.budgetMs } : {}),
            });
            // The helpers hold copies of the data that are no longer needed.
            for (const h of helpers) h.dispose();
            helpers.length = 0;
            // The final models train one at a time: they may have every thread.
            engine.setThreads?.(repeatable ? finishThreads(cells, engine.maxThreads?.() ?? 1) : threadsFor(cells, engine.maxThreads?.() ?? 1));
            run.phase = 'finishing';
            const candidates = await complete(engine, results);
            // Side notes about the best model: a problem here must not cost the model itself.
            let simple: Baselines | null = null;
            let range: ScoreRange | null = null;
            const top = candidates[0];
            if (whole && top) {
              try {
                simple = baselines(whole, dev, test, req.task, numClass);
                if (req.task !== 'multilabel') {
                  const aside = test;
                  const all = whole;
                  if (!aside || (all.rows <= REPEAT_ROWS && req.testBy === undefined && !req.forecast)) {
                    onStep('Checking again on other splits of the rows');
                    const parts = [{ engine: top.result.engine, params: top.result.params, rounds: top.result.rounds }, ...(top.blend ? [{ engine: top.blend.engine, params: top.blend.params, rounds: top.blend.rounds }] : [])];
                    range = await repeatedRange(engine, all, req.task, numClass, parts, top.blend ? { weight: top.blend.weight, ...(top.blend.weights ? { weights: top.blend.weights } : {}) } : null, SEED, ctl);
                  } else if (top.testPred) {
                    range = rangeOf(req.task, perRow(req.task, testTruth(all, aside), top.testPred, req.task === 'multiclass' ? numClass : 1));
                  }
                }
              } catch (err) {
                if (run.discard || isMemoryError(err)) throw err;
              }
            }
            const createdAt = new Date().toISOString();
            this.trained = candidates.map((c) => buildModelFile(c.result, c.schema, createdAt, c.blend, c.seeds));
            if (kept && kept.all.source && req.task !== 'multilabel' && candidates.every((c) => c.testPred)) {
              this.check = {
                source: Int32Array.from(kept.test, (r) => kept!.all.source![r]!), y: testTruth(kept.all, kept.test),
                preds: candidates.map((c) => c.testPred!), task: req.task, numOutputs: req.task === 'multiclass' ? numClass : 1,
              };
            }
            // A few of those rows, with the reasons for the best model's answers: for the report.
            let examples: Example[] = [];
            if (this.check && this.trained[0]) {
              try {
                examples = examplesOf(engine, this.trained[0], t, this.check);
              } catch {
                examples = []; // the report goes without them
              }
            }
            // The rows set aside it got most wrong: worth checking for typing mistakes.
            let surprises: Surprises | null = null;
            if (this.check && this.trained[0] && !req.forecast) {
              try {
                const c = this.check;
                surprises = surprisesOf(t, this.trained[0].schema, c.source, c.y, c.preds[0]!, c.numOutputs, candidates[0]!.result.importance);
              } catch {
                surprises = null; // a side note: the results go without it
              }
            }
            post({
              type: 'trained',
              results: candidates.map((c) => ({
                engine: c.result.engine,
                version: c.result.version,
                scores: c.result.scores,
                trials: c.result.trials,
                importance: c.schema.features.map((f, i) => ({ name: f.name, gain: c.result.importance[i] ?? 0 })),
                params: c.result.params,
                rounds: c.result.rounds,
                check: c.result.check,
                checkedOn: c.checkedOn,
                ...(c === candidates[0] && examples.length > 0 ? { examples } : {}),
                ...(c === candidates[0] && surprises ? { surprises } : {}),
                ...(c === candidates[0] && simple ? { baselines: simple } : {}),
                ...(c === candidates[0] && range ? { range } : {}),
                ...(c.blend ? { blend: { engine: c.blend.engine, version: c.blend.engineVersion, weight: c.blend.weight, ...(c.blend.weights ? { weights: c.blend.weights } : {}) } } : {}),
              })),
              droppedRows: dropped,
              models: this.trained,
              // Only when the worker acted on a Stop; a Stop it ignored (already finishing) is not early.
              ...(run.cancelled ? { stoppedEarly: true } : {}),
            });
          } catch (e) {
            if (e instanceof Error && e.message === 'cancelled') throw new Cancelled();
            throw e;
          } finally {
            for (const h of helpers) h.dispose();
            // Predicting a file later may use every thread again.
            this.enginePromise?.then((e) => e.setThreads?.(e.maxThreads?.() ?? 1)).catch(() => undefined);
            this.run = null;
          }
          return;
        }
        case 'loadModel': {
          const m = parseModelFile(req.text);
          this.loaded = m;
          post({ type: 'modelLoaded', engine: m.engine, version: m.engineVersion, target: m.schema.target, features: m.schema.features.map((f) => f.name), schema: m.schema });
          return;
        }
        case 'restoreModels': {
          this.trained = req.models;
          return;
        }
        case 'forecast': {
          const m = this.modelFor(req.modelIndex);
          const t = req.file ? await parseCsv(req.file, m.schema.reading ?? {}, true) : this.requireTable();
          const engine = await this.engine();
          post({ type: 'predicted', result: forecastNext(engine, m, t) });
          return;
        }
        case 'compare': {
          if (req.on === 'file') {
            const f = this.fileCheck;
            if (!f) throw new RequestError('Predict on a file that also holds the answers first.');
            const col = f.table.columns[f.table.headers.indexOf(req.column)];
            if (!col) throw new RequestError(`The column "${req.column}" is not in that file.`);
            const cells = Array.from(f.truth.source, (r) => col[r] ?? '');
            const s = f.model.schema;
            post({ type: 'compared', id: req.id, on: 'file', summary: compareGroups(req.column, cells, f.truth.y, f.truth.pred, f.truth.task, f.truth.task === 'multiclass' ? f.truth.numOutputs : 1, thresholdOf(s), s.task === 'binary' ? (s.classLabels[1] ?? null) : null) });
            return;
          }
          const t = this.requireTable();
          const c = this.check;
          const m = this.trained[req.modelIndex];
          const pred = c?.preds[req.modelIndex];
          if (!c || !m || !pred) throw new RequestError('Groups can be compared right after training, on the rows that were set aside. Train again to compare.');
          const col = t.columns[t.headers.indexOf(req.column)];
          if (!col) throw new RequestError(`The column "${req.column}" is not in the loaded data.`);
          const cells = Array.from(c.source, (r) => col[r] ?? '');
          post({ type: 'compared', id: req.id, summary: compareGroups(req.column, cells, c.y, pred, c.task, c.numOutputs, thresholdOf(m.schema), c.task === 'binary' ? (m.schema.classLabels[1] ?? null) : null) });
          return;
        }
        case 'whatIf': {
          const m = this.modelFor(req.modelIndex);
          const engine = await this.engine();
          // The column's own range, where the data the model learned from is at hand.
          let range: [number, number] | null = null;
          const col = this.table?.columns[this.table.headers.indexOf(req.column)];
          if (col) {
            let lo = Infinity, hi = -Infinity;
            for (const cell of col) {
              const v = parseNumber(cell);
              if (v < lo) lo = v;
              if (v > hi) hi = v;
            }
            if (hi > lo) range = [lo, hi];
          }
          post({ type: 'whatIfDone', id: req.id, curve: whatIf(engine, m, req.values, req.column, range) });
          return;
        }
        case 'predictOne': {
          const m = this.modelFor(req.modelIndex);
          const engine = await this.engine();
          post({ type: 'predictedOne', id: req.id, answer: predictOne(engine, m, req.values) });
          return;
        }
        case 'predict': {
          const m = this.modelFor(req.modelIndex);
          // Read the file the way the model's training file was read.
          const t = await parseCsv(req.file, m.schema.reading ?? {}, true);
          const engine = await this.engine();
          this.fileCheck = null;
          post({ type: 'predicted', result: predictTable(engine, m, t, { reasons: req.reasons === true, onTruth: (truth) => { this.fileCheck = truth ? { table: t, truth, model: m } : null; } }) });
          return;
        }
      }
    } catch (e) {
      if (e instanceof Cancelled) {
        post({ type: 'cancelled' });
        return;
      }
      const r = toErrorResponse(e, schema);
      // A failed side question (a graph, a row typed by hand) must not end whatever else is going on.
      post(r.type === 'error' && !r.fatal && (req.type === 'predictOne' || req.type === 'whatIf' || req.type === 'describe' || req.type === 'compare') ? { ...r, aside: true } : r);
    }
  }

  private modelFor(index: number | 'loaded'): ModelFile {
    const m = index === 'loaded' ? this.loaded : this.trained[index];
    if (!m) {
      throw new RequestError(index === 'loaded' ? 'Load a model file first.' : 'There is no trained model with that number. Train models first.');
    }
    return m;
  }

  private requireTable(): Table {
    if (!this.table) throw new RequestError('Load a CSV file first.');
    return this.table;
  }

  /** Loaded on first need and reused; a failed load is retried next time. */
  private engine(): Promise<Engine> {
    if (!this.enginePromise) {
      const p = this.deps.loadEngine();
      this.enginePromise = p;
      p.catch(() => {
        if (this.enginePromise === p) this.enginePromise = null;
      });
    }
    return this.enginePromise;
  }
}

/** How a later history file must be read for this forecasting model: its dates and decimal commas. */
function readingOf(t: Table, target: string, spec: ForecastSpec, sources: string[]): { reading: Reading } {
  const others = [...spec.carried, ...(spec.known ?? []), ...sources];
  const used = new Set([target, ...others]);
  const dates: Reading['dates'] = { [spec.date]: spec.order };
  for (const name of others) {
    const source = t.derived?.[name];
    const order = source === undefined ? undefined : t.reading?.dates[source];
    if (source !== undefined && order) dates[source] = order;
  }
  return { reading: { decimalComma: (t.reading?.decimalComma ?? []).filter((name) => used.has(name)), dates } };
}

function toErrorResponse(e: unknown, schema: Schema | null): Response {
  const message = e instanceof Error ? e.message : String(e);
  if (isMemoryError(e)) {
    return { type: 'error', message: MEMORY_MESSAGE, fatal: true };
  }
  if (e instanceof DataError) {
    // A several-labels split error is about the rarest label, already named in the message.
    return { type: 'error', message: schema && schema.task !== 'multilabel' ? describeSplitError(e, schema.classLabels) : message, fatal: false };
  }
  // The libraries speak in their own terms ("model buffer is empty"): put those in a sentence that
  // says what still holds and what to do. Messages already written for people pass as they are.
  if (e instanceof EngineError && !/^[A-Z].*[.!?]$/s.test(message)) {
    return { type: 'error', message: `The training library stopped with an error (“${message}”). Your file and choices are still here: press Train to try again.`, fatal: false };
  }
  if (e instanceof CsvError || e instanceof ModelFileError || e instanceof EngineError || e instanceof RequestError) {
    return { type: 'error', message, fatal: false };
  }
  // tune's own report that every trial failed: the data or settings, not a crash.
  if (e instanceof Error && message.startsWith(NO_MODEL_PREFIX)) return { type: 'error', message, fatal: false };
  return { type: 'error', message: `Something went wrong in the training worker (${message}). The worker has been restarted; load your CSV again.`, fatal: true };
}
