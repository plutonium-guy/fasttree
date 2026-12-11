import { CsvError, parseCsv, type Table } from '../data/csv';
import { detectColumns, detectTask, sizeWarning } from '../data/detect';
import { DataError, buildSchema, encodeTraining, type Schema } from '../data/encode';
import { describeSplitError } from '../data/split';
import { EngineError, isMemoryError, type Engine } from '../engine/types';
import { ModelFileError, buildModelFile, parseModelFile, type ModelFile } from '../model/modelFile';
import { predictTable } from '../model/predict';
import { tune, type TuneProgress } from '../tuner/tune';
import type { Task } from '../types';
import type { Request, Response } from './protocol';

/** Rows sent to the page so the person can see their data. */
const PREVIEW_ROWS = 6;

export interface HandlerDeps {
  loadEngine(): Promise<Engine>;
  now(): number;
  yieldToEvents(): Promise<void>;
  /** Tests only: replaces the effort's time budget. */
  budgetMs?: number;
}

export type Post = (r: Response) => void;

const SEED = 42;
export const MEMORY_MESSAGE = "This data is too large for the browser's memory. Try fewer rows or columns.";
const NO_MODEL_PREFIX = 'No model could be trained.';

/** A problem with the request itself (wrong order, unknown name): reported, not fatal. */
class RequestError extends Error {}

class Cancelled extends Error {}

/** Training run state. `phase` is the last reported progress phase; a tuning-phase cancel only acts while it is 'tuning'. */
interface Run { phase: TuneProgress['phase']; cancelled: boolean; discard: boolean; }

function numClassOf(task: Task, schema: Schema): number {
  if (task === 'multiclass') return schema.classLabels.length;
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
          const t = await parseCsv(req.file);
          this.table = t;
          const preview: string[][] = [];
          for (let r = 0; r < Math.min(PREVIEW_ROWS, t.rows); r++) preview.push(t.columns.map((c) => c[r] ?? ''));
          post({ type: 'csvLoaded', headers: t.headers, rows: t.rows, columns: detectColumns(t), warning: sizeWarning(t.rows, req.file.size), preview });
          return;
        }
        case 'detectTask': {
          const t = this.requireTable();
          const i = t.headers.indexOf(req.target);
          const col = t.columns[i];
          if (i < 0 || !col) throw new RequestError(`The column "${req.target}" is not in the loaded CSV.`);
          post({ type: 'taskDetected', detection: detectTask(col) });
          return;
        }
        case 'train': {
          // Set synchronously, before any await, so a cancel that follows at once is seen.
          const run: Run = { phase: 'tuning', cancelled: false, discard: false };
          this.run = run;
          try {
            const t = this.requireTable();
            schema = buildSchema(t, req.target, req.task, req.features);
            const encoded = encodeTraining(t, schema);
            const engine = await this.engine();
            const results = await tune(engine, encoded, req.task, numClassOf(req.task, schema), {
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
            this.trained = results.map((r) => buildModelFile(r, s, createdAt));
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
            this.run = null;
          }
          return;
        }
        case 'loadModel': {
          const m = parseModelFile(req.text);
          this.loaded = m;
          post({ type: 'modelLoaded', engine: m.engine, version: m.engineVersion, target: m.schema.target, features: m.schema.features.map((f) => f.name) });
          return;
        }
        case 'predict': {
          const m = req.modelIndex === 'loaded' ? this.loaded : this.trained[req.modelIndex];
          if (!m) {
            throw new RequestError(req.modelIndex === 'loaded' ? 'Load a model file first.' : 'There is no trained model with that number. Train models first.');
          }
          const t = await parseCsv(req.file);
          const engine = await this.engine();
          post({ type: 'predicted', result: predictTable(engine, m, t) });
          return;
        }
      }
    } catch (e) {
      if (e instanceof Cancelled) {
        post({ type: 'cancelled' });
        return;
      }
      post(toErrorResponse(e, schema));
    }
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

function toErrorResponse(e: unknown, schema: Schema | null): Response {
  const message = e instanceof Error ? e.message : String(e);
  if (isMemoryError(e)) {
    return { type: 'error', message: MEMORY_MESSAGE, fatal: true };
  }
  if (e instanceof DataError) {
    return { type: 'error', message: schema ? describeSplitError(e, schema.classLabels) : message, fatal: false };
  }
  if (e instanceof CsvError || e instanceof ModelFileError || e instanceof EngineError || e instanceof RequestError) {
    return { type: 'error', message, fatal: false };
  }
  // tune's own report that every trial failed: the data or settings, not a crash.
  if (e instanceof Error && message.startsWith(NO_MODEL_PREFIX)) return { type: 'error', message, fatal: false };
  return { type: 'error', message: `Something went wrong in the training worker (${message}). The worker has been restarted; load your CSV again.`, fatal: true };
}
