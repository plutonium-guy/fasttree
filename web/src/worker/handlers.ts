import { CsvError, parseCsv, type Table } from '../data/csv';
import { describeColumn } from '../data/describe';
import { detectColumns, detectTask, sizeWarning } from '../data/detect';
import { withSeen } from '../data/drift';
import { DataError, buildSchema, encodeTraining, monotoneOf, subset, withBalance, type Encoded, type Schema } from '../data/encode';
import { describingTable, readHistory, rowsBetween, rowsKnownBefore, stepRows, stepsFor, timeSplit, type ForecastSpec } from '../data/forecast';
import { compareGroups } from '../data/groups';
import type { Reading } from '../data/reading';
import { describeSplitError, makeSplits, testSplit } from '../data/split';
import { finish, testTruth, type Candidate } from '../tuner/finish';
import { finishForecast } from '../tuner/forecastFit';
import { Rng } from '../tuner/rng';
import { EngineError, isMemoryError, type Engine } from '../engine/types';
import { ModelFileError, buildModelFile, parseModelFile, type ModelFile } from '../model/modelFile';
import { forecastNext, predictOne, predictTable, thresholdOf } from '../model/predict';
import { fileColumns, writtenCells } from '../data/reading';
import { dataWarnings } from '../data/warnings';
import { RemoteHelper, helperCount, splitTask, type Helper, type HelperPort } from '../tuner/helper';
import { tune, type EngineResult, type TuneProgress } from '../tuner/tune';
import type { Task } from '../types';
import type { Request, Response } from './protocol';

/** Rows sent to the page so the person can see their data. */
const PREVIEW_ROWS = 6;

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
const HEAVY_CELLS = 1_000_000;

/** The finished models' answers for the rows set aside, kept to compare groups of those rows. */
interface Checked { source: Int32Array; y: Float32Array; preds: Float64Array[]; task: Task; numOutputs: number }

/** A problem with the request itself (wrong order, unknown name): reported, not fatal. */
class RequestError extends Error {}

class Cancelled extends Error {}

/** Training run state. `phase` is the last reported progress phase; a tuning-phase cancel only acts while it is 'tuning'. */
interface Run { phase: TuneProgress['phase']; cancelled: boolean; discard: boolean; }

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
          this.table = t;
          this.check = null;
          const own = fileColumns(t);
          const written = own.map((c) => writtenCells(t, c));
          const preview: string[][] = [];
          for (let r = 0; r < Math.min(PREVIEW_ROWS, t.rows); r++) preview.push(written.map((c) => c[r] ?? ''));
          post({
            type: 'csvLoaded', headers: own.map((c) => t.headers[c]!), rows: t.rows, columns: detectColumns(t),
            warning: sizeWarning(t.rows, req.file.size), preview, reading: t.reading ?? { decimalComma: [], dates: {} },
          });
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
            if (req.forecast) {
              if (req.task !== 'regression') throw new RequestError('Only a number can be forecast.');
              // Learn from rows built out of the history; the latest dates are held back twice over:
              // one part to choose settings on, the very latest to check the finished forecast.
              const history = readHistory(t, req.target, req.forecast, req.features);
              const longest = stepRows(history, history.spec.horizon);
              const split = timeSplit(longest.moments, history.spec.horizon);
              const built = buildSchema(describingTable(history, longest.table), req.target, 'regression', history.features);
              const s: Schema = { ...built, forecast: history.spec, ...readingOf(t, req.target, history.spec) };
              schema = s;
              const e = encodeTraining(longest.table, s);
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
              dropped = Math.max(0, t.rows - longest.moments.length - history.future);
              const heavy = e.rows * e.cols > HEAVY_CELLS;
              complete = (engine, results) => finishForecast(engine, results, {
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
              const split = testSplit(all.y, splitTask(req.task), new Rng(SEED + 1));
              const part = split ? subset(all, split.dev) : all;
              dev = { ...part, folds: makeSplits(part.y, splitTask(req.task), new Rng(SEED)) };
              dropped = all.droppedRows;
              if (split) kept = { all, test: split.test };
              const whole = all;
              complete = (engine, results) => finish(engine, results, {
                all: whole, dev, test: split ? split.test : null, task: req.task, numClass: numClassOf(req.task, final), schema: final, seed: SEED, ctl, onStep,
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
            if (create) {
              // Several labels: every label has its own copy of the rows in training.
              const n = helperCount(this.deps.cores ?? 1, dev.x.byteLength * (dev.labels?.length ?? 1));
              for (let i = 0; i < n; i++) {
                helpers.push(new RemoteHelper(create(), { type: 'init', e: dev, task: req.task, numClass, seed: SEED }));
              }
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
              ...(this.deps.budgetMs !== undefined ? { budgetMs: this.deps.budgetMs } : {}),
            });
            // The helpers hold copies of the data that are no longer needed.
            for (const h of helpers) h.dispose();
            helpers.length = 0;
            run.phase = 'finishing';
            const candidates = await complete(engine, results);
            const createdAt = new Date().toISOString();
            this.trained = candidates.map((c) => buildModelFile(c.result, c.schema, createdAt, c.blend));
            if (kept && kept.all.source && req.task !== 'multilabel' && candidates.every((c) => c.testPred)) {
              this.check = {
                source: Int32Array.from(kept.test, (r) => kept!.all.source![r]!), y: testTruth(kept.all, kept.test),
                preds: candidates.map((c) => c.testPred!), task: req.task, numOutputs: req.task === 'multiclass' ? numClass : 1,
              };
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
                ...(c.blend ? { blend: { engine: c.blend.engine, version: c.blend.engineVersion, weight: c.blend.weight } } : {}),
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
          post({ type: 'predicted', result: predictTable(engine, m, t, { reasons: req.reasons === true }) });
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
      post(r.type === 'error' && !r.fatal && (req.type === 'predictOne' || req.type === 'describe' || req.type === 'compare') ? { ...r, aside: true } : r);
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
function readingOf(t: Table, target: string, spec: ForecastSpec): { reading: Reading } {
  const others = [...spec.carried, ...(spec.known ?? [])];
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
  if (e instanceof CsvError || e instanceof ModelFileError || e instanceof EngineError || e instanceof RequestError) {
    return { type: 'error', message, fatal: false };
  }
  // tune's own report that every trial failed: the data or settings, not a crash.
  if (e instanceof Error && message.startsWith(NO_MODEL_PREFIX)) return { type: 'error', message, fatal: false };
  return { type: 'error', message: `Something went wrong in the training worker (${message}). The worker has been restarted; load your CSV again.`, fatal: true };
}
