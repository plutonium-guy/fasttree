import { CsvError, parseCsv, type Table } from '../data/csv';
import { describeColumn } from '../data/describe';
import { detectColumns, detectTask, sizeWarning } from '../data/detect';
import { DataError, buildSchema, encodeTraining, withBalance, type Encoded, type Schema } from '../data/encode';
import { trainingTable, type TrainingTable } from '../data/forecast';
import type { Reading } from '../data/reading';
import { backtest } from '../tuner/backtest';
import { describeSplitError } from '../data/split';
import { EngineError, isMemoryError, type Engine } from '../engine/types';
import { ModelFileError, buildModelFile, parseModelFile, type ModelFile } from '../model/modelFile';
import { forecastNext, predictOne, predictTable } from '../model/predict';
import { fileColumns, writtenCells } from '../data/reading';
import { dataWarnings } from '../data/warnings';
import { RemoteHelper, helperCount, type Helper, type HelperPort } from '../tuner/helper';
import { tune, type TuneProgress } from '../tuner/tune';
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
            let encoded: Encoded;
            let history: TrainingTable | null = null;
            if (req.forecast) {
              if (req.task !== 'regression') throw new RequestError('Only a number can be forecast.');
              // Learn from rows built out of the history, and check on its latest part.
              history = trainingTable(t, req.target, req.forecast, req.features);
              const built = buildSchema(history.table, req.target, 'regression', history.features);
              schema = { ...built, forecast: history.spec, ...readingOf(t, req.target, history) };
              encoded = { ...encodeTraining(history.table, schema), droppedRows: history.dropped, folds: [history.fold] };
            } else {
              const built = buildSchema(t, req.target, req.task, req.features, req.labelColumns);
              const balance = req.balance === true && req.task !== 'regression';
              schema = balance ? { ...built, balanced: true } : built;
              const plain = encodeTraining(t, schema);
              encoded = balance ? withBalance(plain, schema) : plain;
            }
            // Every label trains on its own copy of the rows, in both libraries at once.
            if (encoded.labels && encoded.x.byteLength * encoded.labels.length * LABEL_COPIES > LABEL_MEMORY) {
              throw new DataError(`${encoded.labels.length} labels on this much data need more memory than the browser gives a page. Predict fewer labels at once, or use fewer rows or columns.`);
            }
            const engine = await this.engine();
            const numClass = numClassOf(req.task, schema);
            const create = this.deps.createHelper;
            if (create) {
              // Several labels: every label has its own copy of the rows in training.
              const n = helperCount(this.deps.cores ?? 1, encoded.x.byteLength * (encoded.labels?.length ?? 1));
              for (let i = 0; i < n; i++) {
                helpers.push(new RemoteHelper(create(), { type: 'init', e: encoded, task: req.task, numClass, seed: SEED }));
              }
            }
            const results = await tune(engine, encoded, req.task, numClass, {
              helpers,
              effort: req.effort,
              seed: SEED,
              now: this.deps.now,
              cancelled: () => run.cancelled,
              discard: () => run.discard,
              onProgress: (p) => {
                run.phase = p.phase;
                post({ type: 'progress', progress: p });
              },
              yieldToEvents: this.deps.yieldToEvents,
              ...(this.deps.budgetMs !== undefined ? { budgetMs: this.deps.budgetMs } : {}),
            });
            const s = schema;
            const createdAt = new Date().toISOString();
            const schemas = results.map(() => s);
            if (history && s.forecast) {
              // Forecast the held-back end of the history once more, keeping every row with its date.
              for (const [i, r] of results.entries()) {
                const b = await backtest(engine, r.engine, encoded, history.fold, r.params, r.rounds, SEED, history, {
                  now: this.deps.now, yieldToEvents: this.deps.yieldToEvents, stopped: () => run.discard,
                });
                r.check = b.check;
                // The search's own numbers are about the change; these are about the value itself.
                r.scores = { tuning: r.scores.tuning, mae: b.check.mae };
                schemas[i] = { ...s, forecast: { ...s.forecast, ...(b.band ? { band: b.band } : {}), ...(Object.keys(b.bands).length > 0 ? { bands: b.bands } : {}) } };
              }
            }
            this.trained = results.map((r, i) => buildModelFile(r, schemas[i]!, createdAt));
            post({
              type: 'trained',
              results: results.map((r) => ({
                engine: r.engine,
                version: r.version,
                scores: r.scores,
                trials: r.trials,
                importance: s.features.map((f, i) => ({ name: f.name, gain: r.importance[i] ?? 0 })),
                params: r.params,
                rounds: r.rounds,
                check: r.check,
              })),
              droppedRows: encoded.droppedRows,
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
      post(r.type === 'error' && !r.fatal && (req.type === 'predictOne' || req.type === 'describe') ? { ...r, aside: true } : r);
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
function readingOf(t: Table, target: string, h: TrainingTable): { reading: Reading } {
  const used = new Set([target, ...h.spec.carried]);
  const dates: Reading['dates'] = { [h.spec.date]: h.spec.order };
  for (const name of h.spec.carried) {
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
