// Extra hands for the search. Whole trials run side by side: each helper is another worker with its
// own copy of the engine and the data. Where the page may use threads (see public/sw.js), the cores
// left over are shared out as threads inside each trial too (`threadsFor`). The tuner decides what
// to try; a helper only runs what it is given.
import { targetsOf, type Encoded } from '../data/encode';
import { makeSplits } from '../data/split';
import { EngineError, isMemoryError, type Booster, type Dataset, type Engine } from '../engine/types';
import type { EngineName, Task } from '../types';
import { Rng } from './rng';
import { engineParams, snapBins, type Params } from './spaces';
import type { FinishedTrial } from './tpe';
import { SAMPLE_SHARE } from './fidelity';
import { YIELD_INTERVAL_MS, prepareData, runTrial, type PreparedData, type TrialOutcome } from './trial';

export interface Refit { version: string; modelText: string; importance: number[] }

/** What the tuner asks of a helper. Both calls reject with EngineError when the library refuses the job. */
export interface Helper {
  /** `msLeft` is the time this trial may still take. `onRound` is called now and then with the round reached. */
  runTrial(name: EngineName, params: Params, history: FinishedTrial[], msLeft: number, onRound: (round: number) => void, rough?: boolean): Promise<TrialOutcome>;
  /** Trains `params` for `rounds` rounds on all rows. Rejects with 'cancelled' after `stop`. */
  refit(name: EngineName, params: Params, rounds: number): Promise<Refit>;
  /** Ends the job in hand at its next round: a trial returns what it has, a refit is abandoned. */
  stop(): void;
  dispose(): void;
}

export type HelperRequest =
  | { type: 'init'; e: Encoded; task: Task; numClass: number; seed: number;
      /** Threads for the helper's engine; absent or 1: the single-threaded engine. */
      threads?: number }
  | { type: 'trial'; id: number; name: EngineName; params: Params; history: FinishedTrial[]; msLeft: number;
      /** Train on the sampled rows only (see `SAMPLE_SHARE`). */
      rough?: boolean }
  | { type: 'refit'; id: number; name: EngineName; params: Params; rounds: number }
  | { type: 'stop' };

export type HelperResponse =
  | { type: 'round'; id: number; round: number }
  | { type: 'trialDone'; id: number; outcome: TrialOutcome }
  | { type: 'refitDone'; id: number; refit: Refit }
  /** `engine` is true when the library refused the job; otherwise the helper itself is broken. */
  | { type: 'failed'; id: number; message: string; engine: boolean };

/** Rounds between `round` messages. */
const ROUND_EVERY = 10;

/** Trains all rows with fixed settings: the same steps wherever it runs. `stopped` is checked before each round and after each yield. */
export async function refitModel(
  engine: Engine, name: EngineName, e: Encoded, task: Task, numClass: number, params: Params, rounds: number, seed: number,
  ctl: { now(): number; yieldToEvents(): Promise<void>; stopped(): boolean },
): Promise<Refit> {
  let data: Dataset | null = null;
  let booster: Booster | null = null;
  const texts: string[] = [];
  const importance = new Array<number>(e.cols).fill(0);
  try {
    if (ctl.stopped()) throw new Error('cancelled');
    let lastYield = ctl.now();
    const targets = targetsOf(e);
    // Several labels: one model per label, each with the same settings and rounds.
    for (const t of targets) {
      // The final model is binned the way the winning trial was.
      const bins = name === 'lightgbm' && params.max_bin !== undefined ? snapBins(params.max_bin) : 0;
      if (bins) engine.setMaxBin?.(bins);
      try {
        data = engine.createDataset(name, e.x, e.rows, e.cols, t.y, e.catIdx, undefined, t.weights);
      } finally {
        if (bins) engine.setMaxBin?.(0);
      }
      booster = engine.createBooster(name, data, engineParams(name, task, numClass, params, seed, e.monotone));
      for (let r = 0; r < rounds; r++) {
        if (ctl.stopped()) throw new Error('cancelled');
        booster.update();
        if (ctl.now() - lastYield >= YIELD_INTERVAL_MS) {
          await ctl.yieldToEvents();
          lastYield = ctl.now();
          if (ctl.stopped()) throw new Error('cancelled');
        }
      }
      texts.push(booster.save());
      booster.importanceGain(e.cols).forEach((g, i) => { importance[i]! += g / targets.length; });
      booster.free();
      booster = null;
      data.free();
      data = null;
    }
    const modelText = task === 'multilabel' ? JSON.stringify(texts) : texts[0]!;
    return { version: engine.version(name), modelText, importance };
  } finally {
    booster?.free();
    data?.free();
  }
}

/** How the rows are split: several labels are split like two answers, on the rarest label. */
export const splitTask = (task: Task): Task => (task === 'multilabel' ? 'binary' : task);

export interface HelperDeps {
  loadEngine(threads?: number): Promise<Engine>;
  now(): number;
  yieldToEvents(): Promise<void>;
}

/** The helper worker's logic, free of `self` so it runs in tests. Jobs run one at a time, in order. */
export class HelperCore {
  private state: { engine: Engine; e: Encoded; task: Task; numClass: number; seed: number } | null = null;
  private prepared = new Map<string, PreparedData>();
  /** Jobs are numbered as they arrive; a stop ends every job that arrived before it, started or not. */
  private received = 0;
  private stoppedUpTo = 0;
  private queue: Promise<void> = Promise.resolve();

  constructor(private readonly deps: HelperDeps, private readonly post: (r: HelperResponse) => void) {}

  handle(req: HelperRequest): void {
    if (req.type === 'stop') {
      this.stoppedUpTo = this.received;
      return;
    }
    const number = ++this.received;
    this.queue = this.queue.then(() => this.job(req, number));
  }

  private async job(req: Exclude<HelperRequest, { type: 'stop' }>, number: number): Promise<void> {
    const stopped = () => number <= this.stoppedUpTo;
    const id = req.type === 'init' ? -1 : req.id;
    try {
      if (req.type === 'init') {
        this.state = { engine: await this.deps.loadEngine(req.threads), e: req.e, task: req.task, numClass: req.numClass, seed: req.seed };
        return;
      }
      const s = this.state;
      if (!s) throw new Error('the helper has no data');
      const { now, yieldToEvents } = this.deps;
      if (req.type === 'refit') {
        const refit = await refitModel(s.engine, req.name, s.e, s.task, s.numClass, req.params, req.rounds, s.seed, {
          now, yieldToEvents, stopped,
        });
        this.post({ type: 'refitDone', id, refit });
        return;
      }
      const key = req.rough ? `${req.name}:rough` : req.name;
      let data = this.prepared.get(key);
      if (!data) {
        // The same seed gives the same folds as in the tuner's own worker.
        data = prepareData(s.engine, req.name, s.e, s.e.folds ?? makeSplits(s.e.y, splitTask(s.task), new Rng(s.seed)), s.task, s.numClass, req.rough ? SAMPLE_SHARE : 1);
        this.prepared.set(key, data);
      }
      const outcome = await runTrial(s.engine, req.name, data, req.params, req.history, {
        deadline: now() + req.msLeft,
        now,
        cancelled: stopped,
        yieldToEvents,
        seed: s.seed,
        onRound: (round) => {
          if (round % ROUND_EVERY === 0) this.post({ type: 'round', id, round });
        },
      });
      this.post({ type: 'trialDone', id, outcome });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.post({ type: 'failed', id, message, engine: err instanceof EngineError && !isMemoryError(err) });
    }
  }
}

/** The side of a helper worker the tuner's worker holds. */
export interface HelperPort {
  postMessage(r: HelperRequest): void;
  onmessage: ((ev: { data: HelperResponse }) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  terminate(): void;
}

interface Waiting {
  resolve(v: never): void;
  reject(e: Error): void;
  onRound?: (round: number) => void;
}

/** A helper in another worker. Once it has failed, every later call rejects. */
export class RemoteHelper implements Helper {
  private nextId = 1;
  private waiting = new Map<number, Waiting>();
  private broken: Error | null = null;

  constructor(private readonly port: HelperPort, init: Extract<HelperRequest, { type: 'init' }>) {
    port.onmessage = (ev) => this.onMessage(ev.data);
    port.onerror = () => this.fail(new Error('a helper worker stopped unexpectedly'));
    port.postMessage(init);
  }

  runTrial(name: EngineName, params: Params, history: FinishedTrial[], msLeft: number, onRound: (round: number) => void, rough = false): Promise<TrialOutcome> {
    return this.ask<TrialOutcome>((id) => ({ type: 'trial', id, name, params, history, msLeft, ...(rough ? { rough } : {}) }), onRound);
  }

  refit(name: EngineName, params: Params, rounds: number): Promise<Refit> {
    return this.ask<Refit>((id) => ({ type: 'refit', id, name, params, rounds }));
  }

  stop(): void {
    if (!this.broken) this.port.postMessage({ type: 'stop' });
  }

  dispose(): void {
    this.fail(new Error('the helper was closed'));
    this.port.onmessage = null;
    this.port.onerror = null;
    this.port.terminate();
  }

  private ask<T>(make: (id: number) => HelperRequest, onRound?: (round: number) => void): Promise<T> {
    if (this.broken) return Promise.reject(this.broken);
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.waiting.set(id, { resolve: resolve as (v: never) => void, reject, ...(onRound ? { onRound } : {}) });
      this.port.postMessage(make(id));
    });
  }

  private onMessage(r: HelperResponse): void {
    const w = this.waiting.get(r.id);
    if (r.type === 'round') {
      w?.onRound?.(r.round);
      return;
    }
    if (r.type === 'failed' && !r.engine && r.message !== 'cancelled') {
      // Out of memory or a failed start: this helper cannot be trusted with another job.
      this.fail(new Error(r.message));
      return;
    }
    if (!w) return;
    this.waiting.delete(r.id);
    if (r.type === 'trialDone') w.resolve(r.outcome as never);
    else if (r.type === 'refitDone') w.resolve(r.refit as never);
    else w.reject(r.engine ? new EngineError(r.message) : new Error(r.message));
  }

  private fail(e: Error): void {
    if (!this.broken) this.broken = e;
    const all = [...this.waiting.values()];
    this.waiting.clear();
    for (const w of all) w.reject(e);
  }
}

/**
 * Threads worth giving one model on `cells` values (rows times columns), at most `available`.
 * On small data the threads mostly wait for each other: measured in Node on 12 cores, LightGBM on
 * 75,000 values ran a round 1.6 times slower on 4 threads than on 1, while on 10 million values
 * 8 threads were 5 times faster.
 */
export function threadsFor(cells: number, available: number): number {
  const most = cells < 250_000 ? 1 : cells < 2_000_000 ? 4 : 8;
  return Math.max(1, Math.min(most, Math.floor(available)));
}

/** From this many cores up, a run plans as if the machine had exactly this many, so results match across such machines. */
export const REPEATABLE_CORES = 4;

/** The cores a run plans its workers and threads for: the real count below `REPEATABLE_CORES`, else `REPEATABLE_CORES`. */
export function planCores(cores: number): number {
  const c = Math.floor(cores);
  return c >= REPEATABLE_CORES ? REPEATABLE_CORES : Math.max(1, c);
}

/** Threads for the final models (refit, scoring): never more than `REPEATABLE_CORES`, whatever the machine. */
export function finishThreads(cells: number, maxThreads: number): number {
  return threadsFor(cells, Math.min(REPEATABLE_CORES, maxThreads));
}

/** Threads each of `workers` trial workers may use: every core but one, shared out. */
export function threadsEach(cores: number, workers: number): number {
  return Math.max(1, Math.floor((Math.floor(cores) - 1) / Math.max(1, workers)));
}

/** Memory one more copy of the data needs while training, as a multiple of the feature matrix. */
const COPIES = 15; // 14, plus the second set of LightGBM bins
const HELPER_MEMORY = 1.5 * 1024 * 1024 * 1024;
const MAX_HELPERS = 3;

/**
 * How many helpers to start: one core is left for the page and one runs the tuner itself.
 * Large data gets fewer, so the copies fit in memory.
 */
export function helperCount(cores: number, matrixBytes: number): number {
  const byCores = Math.min(MAX_HELPERS, Math.floor(cores) - 2);
  const byMemory = Math.floor(HELPER_MEMORY / Math.max(1, matrixBytes * COPIES));
  return Math.max(0, Math.min(byCores, byMemory));
}
