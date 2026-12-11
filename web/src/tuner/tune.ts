import { EngineError, isMemoryError, type Booster, type Dataset, type Engine } from '../engine/types';
import type { EngineName, Task } from '../types';
import type { Encoded } from '../data/encode';
import { makeSplits } from '../data/split';
import type { Scores } from './metrics';
import { Rng } from './rng';
import { DEFAULTS, SPACES, engineParams, type Params } from './spaces';
import { suggest, type FinishedTrial } from './tpe';
import { YIELD_INTERVAL_MS, prepareData, runTrial, type PreparedData, type TrialOutcome } from './trial';

export const BUDGETS = { quick: 30_000, balanced: 120_000, thorough: 600_000 } as const;
export type Effort = keyof typeof BUDGETS;
export interface TuneProgress { phase: 'tuning' | 'finishing'; trial: number; engine: EngineName; bestByEngine: Partial<Record<EngineName, number>>; msLeft: number; }
export interface EngineResult { engine: EngineName; version: string; params: Params; rounds: number; scores: Scores; trials: number; modelText: string; importance: number[]; }
export interface TuneOptions {
  effort: Effort;
  seed: number;
  now(): number;
  /** Tuning phase only: stop trials at the next round and go on to the refit. Not consulted while finishing. */
  cancelled(): boolean;
  /** Finishing phase only: free everything and reject with 'cancelled'. Not consulted while tuning. */
  discard(): boolean;
  onProgress(p: TuneProgress): void;
  yieldToEvents(): Promise<void>;
  /** Replaces BUDGETS[effort] when set (tests). */
  budgetMs?: number;
}

const ENGINES: EngineName[] = ['xgboost', 'lightgbm'];
/** Trials per engine that alternate before the 70/30 split starts. */
const WARMUP = 10;
const BLOCK = 10;
const LEADER_SLOTS = 7;
const PROGRESS_EVERY = 10; // pruner checkpoint interval

interface EngineState {
  name: EngineName;
  rng: Rng;
  history: FinishedTrial[];
  started: number;
  best: TrialOutcome | null;
  /** The first trial (default settings) failed with an engine error. */
  firstFailed: boolean;
}

/** Tunes both engines within the time budget, then refits each one's best trial on all rows. Sorted best first. */
export async function tune(engine: Engine, e: Encoded, task: Task, numClass: number, opts: TuneOptions): Promise<EngineResult[]> {
  const budget = opts.budgetMs ?? BUDGETS[opts.effort];
  const start = opts.now();
  const deadline = start + budget;
  const folds = makeSplits(e.y, task, new Rng(opts.seed));
  const states: EngineState[] = ENGINES.map((name, i) => ({
    name, rng: new Rng(opts.seed + i), history: [], started: 0, best: null, firstFailed: false,
  }));
  const bestByEngine = () => {
    const out: Partial<Record<EngineName, number>> = {};
    for (const s of states) if (s.best) out[s.name] = s.best.value;
    return out;
  };
  let lastError = '';
  let trial = 0;
  let stopped = false;

  const prepared: PreparedData[] = [];
  try {
    for (const s of states) prepared.push(prepareData(engine, s.name, e, folds, task, numClass));
    let leader: EngineState = states[0]!;
    for (;;) {
      if (opts.cancelled()) {
        stopped = true;
        break;
      }
      // An engine without any trial always gets its first one, so both engines appear in the result.
      const pending = states.find((s) => s.started === 0);
      const pastDeadline = opts.now() >= deadline; // one clock read per decision
      if (pastDeadline && !pending) break;
      let s: EngineState;
      if (pastDeadline) s = pending!;
      else if (trial < WARMUP * states.length) s = states[trial % states.length]!;
      else {
        const slot = (trial - WARMUP * states.length) % BLOCK;
        if (slot === 0) leader = pickLeader(states);
        s = slot < LEADER_SLOTS ? leader : states.find((x) => x !== leader)!;
      }
      await opts.yieldToEvents();
      if (opts.cancelled()) {
        stopped = true;
        break;
      }
      // The yield may have crossed the deadline: only a first trial may still start then.
      if (s.started > 0 && opts.now() >= deadline) continue;

      trial++;
      const first = s.started === 0;
      s.started++;
      const trialStart = opts.now();
      const progress = () => opts.onProgress({
        phase: 'tuning', trial, engine: s.name, bestByEngine: bestByEngine(), msLeft: Math.max(0, deadline - opts.now()),
      });
      progress();
      const params = first ? { ...DEFAULTS[s.name] } : suggest(SPACES[s.name], s.history, s.rng);
      let out: TrialOutcome;
      try {
        out = await runTrial(engine, s.name, prepared[states.indexOf(s)]!, params, s.history, {
          deadline: first ? trialStart + budget / 4 : deadline,
          now: opts.now,
          cancelled: opts.cancelled,
          yieldToEvents: opts.yieldToEvents,
          seed: opts.seed,
          onRound: (round) => {
            if (round % PROGRESS_EVERY === 0) progress();
          },
        });
      } catch (err) {
        // A full heap is not a bad setting: the engine is unusable, so stop and let the worker restart.
        if (!(err instanceof EngineError) || isMemoryError(err)) throw err;
        lastError = err.message;
        if (first) s.firstFailed = true;
        // Both libraries failed on their default settings and nothing has worked: more trials will not help.
        if (states.every((x) => x.firstFailed && !x.best)) break;
        continue;
      }
      s.history.push({ params: out.params, value: out.value, curve: out.curve });
      if (!s.best || out.value < s.best.value) s.best = out;
    }
  } finally {
    for (const p of prepared) p.free();
  }

  const done = states.filter((s) => s.best);
  if (done.length === 0) {
    if (stopped) throw new Error('cancelled');
    throw new Error(`No model could be trained.${lastError ? ` Last engine error: ${lastError}` : ''}`);
  }
  const results: EngineResult[] = [];
  for (const s of done) {
    const best = s.best!;
    if (results.length > 0 && opts.discard()) throw new Error('cancelled'); // between engines
    opts.onProgress({ phase: 'finishing', trial, engine: s.name, bestByEngine: bestByEngine(), msLeft: 0 });
    await opts.yieldToEvents();
    results.push(await refit(engine, s, best, e, task, numClass, opts));
  }
  return results.sort((a, b) => a.scores.tuning - b.scores.tuning);
}

/** Lower best value leads; an engine without a successful trial never leads. Ties go to the first engine. */
function pickLeader(states: EngineState[]): EngineState {
  let leader = states[0]!;
  for (const s of states.slice(1)) {
    if (s.best && (!leader.best || s.best.value < leader.best.value)) leader = s;
  }
  return leader;
}

/** Trains the best trial's params on all rows; checks discard() before each round and after each yield. */
async function refit(engine: Engine, s: EngineState, best: TrialOutcome, e: Encoded, task: Task, numClass: number,
                     opts: TuneOptions): Promise<EngineResult> {
  let data: Dataset | null = null;
  let booster: Booster | null = null;
  try {
    if (opts.discard()) throw new Error('cancelled');
    let lastYield = opts.now();
    data = engine.createDataset(s.name, e.x, e.rows, e.cols, e.y, e.catIdx);
    booster = engine.createBooster(s.name, data, engineParams(s.name, task, numClass, best.params, opts.seed));
    for (let r = 0; r < best.bestRound; r++) {
      if (opts.discard()) throw new Error('cancelled');
      booster.update();
      if (opts.now() - lastYield >= YIELD_INTERVAL_MS) {
        await opts.yieldToEvents();
        lastYield = opts.now();
        if (opts.discard()) throw new Error('cancelled');
      }
    }
    return {
      engine: s.name,
      version: engine.version(s.name),
      params: best.params,
      rounds: best.bestRound,
      scores: best.scores,
      trials: s.started,
      modelText: booster.save(),
      importance: Array.from(booster.importanceGain(e.cols)),
    };
  } finally {
    booster?.free();
    data?.free();
  }
}
