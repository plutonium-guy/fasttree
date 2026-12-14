import { EngineError, isMemoryError, type Engine } from '../engine/types';
import type { EngineName, Task } from '../types';
import type { Encoded } from '../data/encode';
import { makeSplits } from '../data/split';
import { refitModel, splitTask, type Helper, type Refit } from './helper';
import type { HoldoutCheck, Scores } from './metrics';
import { Rng } from './rng';
import { DEFAULTS, SPACES, engineParams, snapParams, type Params } from './spaces';
import { LADDER_MIN_ROWS, SAMPLE_SHARE, worthPromoting } from './fidelity';
import { warmStarts } from './warm';
import { suggest, type FinishedTrial } from './tpe';
import { prepareData, runTrial, type PreparedData, type TrialOutcome } from './trial';

export const BUDGETS = { quick: 30_000, balanced: 120_000, thorough: 600_000 } as const;
export type Effort = keyof typeof BUDGETS;
/** Settings tried once, with how they did. */
export interface Attempt { n: number; engine: EngineName; params: Params; value: number; rounds: number;
  /** `done`: ran to its end; `pruned`: given up early as hopeless; `cut`: out of time. */
  state: TrialOutcome['state'];
  /** Scored on a sample of the rows, so its value is not comparable with the others. */
  rough?: boolean }
/** Settings chosen by hand: one model per library, no search. */
export interface HandSettings { depth: number; rate: number; rounds: number }
export interface TuneProgress {
  /** Attempts finished since the last message. */
  finished?: Attempt[];
  phase: 'tuning' | 'finishing'; trial: number;
  /** Finishing: what is being done, in a few words. */
  note?: string; engine: EngineName; bestByEngine: Partial<Record<EngineName, number>>; msLeft: number;
  /** Workers training at once: this one plus its helpers. */
  workers?: number; }
export interface EngineResult { engine: EngineName; version: string; params: Params; rounds: number; scores: Scores; check: HoldoutCheck; trials: number; modelText: string; importance: number[];
  /** The best trial's answers for its validation rows (see `TrialOutcome.oof`). */
  oof?: Float64Array[]; }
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
  /** Workers that run trials at the same time as this one. They are not disposed of here. */
  helpers?: Helper[];
  /** The libraries to use; both when absent. */
  engines?: EngineName[];
  /** Train these settings instead of searching. */
  hand?: HandSettings;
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
  /** Known-good settings still to try, right after the defaults. */
  warm: Params[];
  /** Large data: trials scored on sampled rows (`history` then holds full runs only). */
  rough: FinishedTrial[];
  /** Rough trials that did well and now get a full run. */
  promote: Params[];
}

/** Somewhere a trial can run: this worker (`helper` null) or a helper worker. */
interface Slot { helper: Helper | null }

/**
 * Tunes both engines within the time budget, then refits each one's best trial on all rows. Sorted best first.
 * With `opts.helpers`, trials also run on the helpers at the same time; without, one after another.
 */
export async function tune(engine: Engine, e: Encoded, task: Task, numClass: number, opts: TuneOptions): Promise<EngineResult[]> {
  const budget = opts.budgetMs ?? BUDGETS[opts.effort];
  const start = opts.now();
  const deadline = start + budget;
  const folds = e.folds ?? makeSplits(e.y, splitTask(task), new Rng(opts.seed));
  const states: EngineState[] = ENGINES.filter((name) => !opts.engines || opts.engines.includes(name)).map((name, i) => ({
    name, rng: new Rng(opts.seed + i), history: [], started: 0, best: null, firstFailed: false, warm: opts.hand ? [] : warmStarts(name, task, e.rows), rough: [], promote: [],
  }));
  const bestByEngine = () => {
    const out: Partial<Record<EngineName, number>> = {};
    for (const s of states) if (s.best) out[s.name] = s.best.value;
    return out;
  };
  let helpers = opts.hand ? [] : [...(opts.helpers ?? [])];
  let lastError = '';
  let trial = 0;
  let stopped = false;
  /** An error that ends the whole run (not a setting the library refused). */
  let fatal: { error: unknown } | null = null;

  let finished: Attempt[] = [];
  const report = (p: TuneProgress): void => {
    opts.onProgress(finished.length > 0 ? { ...p, finished } : p);
    finished = [];
  };
  const free: Slot[] = [{ helper: null }, ...helpers.map((helper) => ({ helper }))];
  const running = new Set<Promise<void>>();
  const prepared: PreparedData[] = [];
  const roughPrepared: PreparedData[] = [];
  // Big data: most trials train on a sample first; only the promising ones are repeated on all rows.
  const ladder = !opts.hand && e.rows > LADDER_MIN_ROWS;

  const launch = (s: EngineState, slot: Slot): void => {
    trial++;
    const n = trial;
    const first = s.started === 0;
    s.started++;
    const trialStart = opts.now();
    const progress = () => report({
      phase: 'tuning', trial, engine: s.name, bestByEngine: bestByEngine(), msLeft: Math.max(0, deadline - opts.now()),
      workers: 1 + helpers.length,
    });
    progress();
    // The defaults and anything that did well on the sample run on all rows; the rest are tried on the sample first.
    const promoted = ladder && !first ? s.promote.shift() : undefined;
    const rough = ladder && !first && !s.firstFailed && !promoted;
    const params = snapParams(s.name, opts.hand ? handParams(s.name, opts.hand) : first ? { ...DEFAULTS[s.name] } : promoted ?? (s.warm.length > 0 ? s.warm.shift()! : suggest(SPACES[s.name], rough ? s.rough : s.history, s.rng)));
    const trialDeadline = opts.hand ? Infinity : first ? trialStart + budget / 4 : deadline;
    const onRound = (round: number) => {
      if (round % PROGRESS_EVERY === 0) progress();
    };
    const helper = opts.hand ? null : slot.helper;
    const job = helper
      ? helper.runTrial(s.name, params, rough ? s.rough : s.history, Math.max(0, trialDeadline - opts.now()), onRound, rough)
      : runTrial(engine, s.name, (rough ? roughPrepared : prepared)[states.indexOf(s)]!, params, rough ? s.rough : s.history, {
          deadline: trialDeadline, now: opts.now, cancelled: opts.cancelled, yieldToEvents: opts.yieldToEvents, seed: opts.seed, onRound, ...(opts.hand ? { rounds: opts.hand.rounds } : {}),
        });
    let keepSlot = true;
    const p: Promise<void> = job.then(
      (out) => {
        finished.push({ n, engine: s.name, params: out.params, value: out.value, rounds: out.bestRound, state: out.state, ...(rough ? { rough } : {}) });
        const entry = { params: out.params, value: out.value, curve: out.curve };
        if (rough) {
          s.rough.push(entry);
          if (out.state === 'done' && worthPromoting(s.rough, out.value)) s.promote.push(out.params);
          return;
        }
        s.history.push(entry);
        if (!s.best || out.value < s.best.value) s.best = out;
      },
      (err: unknown) => {
        if (err instanceof EngineError && !isMemoryError(err)) {
          // The library refused these settings: note it and go on.
          lastError = err.message;
          if (first) s.firstFailed = true;
        } else if (helper) {
          // The helper itself broke (most likely out of memory): go on without it, and give the trial back.
          keepSlot = false;
          helpers = helpers.filter((h) => h !== helper);
          helper.dispose();
          if (first) s.started--;
        } else {
          // A full heap here is not a bad setting: the engine is unusable, so stop and let the worker restart.
          fatal = { error: err };
        }
      },
    ).then(() => {
      running.delete(p);
      if (keepSlot) free.push(slot);
    });
    running.add(p);
  };

  try {
    for (const s of states) {
      prepared.push(prepareData(engine, s.name, e, folds, task, numClass));
      if (ladder) roughPrepared.push(prepareData(engine, s.name, e, folds, task, numClass, SAMPLE_SHARE));
    }
    let leader: EngineState = states[0]!;
    for (;;) {
      if (fatal) break;
      if (opts.cancelled()) {
        stopped = true;
        break;
      }
      // Both libraries failed on their default settings and nothing has worked: more trials will not help.
      const hopeless = states.every((x) => x.firstFailed && !x.best);
      if (hopeless && running.size === 0) break;
      const slot = free[0];
      if (!slot || hopeless) {
        await Promise.race(running);
        continue;
      }
      // An engine without any trial always gets its first one, so both engines appear in the result.
      const pending = states.find((s) => s.started === 0);
      const pastDeadline = opts.hand !== undefined || opts.now() >= deadline; // one clock read per decision
      if (pastDeadline && !pending) {
        if (running.size === 0) break;
        await Promise.race(running);
        continue;
      }
      let s: EngineState;
      if (pastDeadline) s = pending!;
      else if (trial < WARMUP * states.length) s = states[trial % states.length]!;
      else {
        const slotInBlock = (trial - WARMUP * states.length) % BLOCK;
        if (slotInBlock === 0) leader = pickLeader(states);
        s = slotInBlock < LEADER_SLOTS ? leader : (states.find((x) => x !== leader) ?? leader);
      }
      if (!slot.helper) {
        await opts.yieldToEvents();
        if (fatal) break;
        if (opts.cancelled()) {
          stopped = true;
          break;
        }
        // The yield may have crossed the deadline: only a first trial may still start then.
        if (s.started > 0 && opts.now() >= deadline) continue;
      }
      free.splice(free.indexOf(slot), 1);
      launch(s, slot);
    }
    // Trials still running elsewhere are cut short; what they found so far still counts.
    if (running.size > 0) {
      for (const h of helpers) h.stop();
      await Promise.all(running);
    }
  } finally {
    for (const p of [...prepared, ...roughPrepared]) p.free();
  }
  if (fatal) throw (fatal as { error: unknown }).error;

  const done = states.filter((s) => s.best);
  if (done.length === 0) {
    if (stopped) throw new Error('cancelled');
    throw new Error(`No model could be trained.${lastError ? ` Last engine error: ${lastError}` : ''}`);
  }
  const results: EngineResult[] = [];
  // With a helper, the second engine's final training runs there while the first runs here.
  const spare = done.length > 1 ? helpers[0] : undefined;
  let elsewhere: Promise<EngineResult | null> | null = null;
  if (spare) {
    const s = done[1]!;
    const best = s.best!;
    elsewhere = spare.refit(s.name, best.params, best.bestRound).then(
      (r) => toResult(s, best, r),
      () => null, // done here instead, below
    );
  }
  try {
    for (const s of done) {
      const best = s.best!;
      if (results.length > 0 && opts.discard()) throw new Error('cancelled'); // between engines
      if (elsewhere && s === done[1]) {
        const r = await watchDiscard(elsewhere, opts);
        if (r) {
          results.push(r);
          continue;
        }
      }
      report({ phase: 'finishing', trial, engine: s.name, bestByEngine: bestByEngine(), msLeft: 0, workers: 1 + helpers.length });
      await opts.yieldToEvents();
      results.push(await refit(engine, s, best, e, task, numClass, opts));
    }
  } catch (err) {
    spare?.stop();
    throw err;
  }
  return results.sort((a, b) => a.scores.tuning - b.scores.tuning);
}

/** Hand-picked settings in each library's own words; everything else stays at its default. */
export function handParams(engine: EngineName, h: HandSettings): Params {
  return engine === 'xgboost'
    ? { ...DEFAULTS.xgboost, eta: h.rate, max_depth: h.depth }
    : { ...DEFAULTS.lightgbm, learning_rate: h.rate, max_depth: h.depth, num_leaves: Math.min(255, 2 ** h.depth) };
}

/** Waits for work running elsewhere, giving up with 'cancelled' as soon as the run is discarded. */
async function watchDiscard<T>(work: Promise<T>, opts: TuneOptions): Promise<T> {
  let finished = false;
  const done = work.then((v) => {
    finished = true;
    return v;
  });
  while (!finished) {
    if (opts.discard()) throw new Error('cancelled');
    await Promise.race([done, opts.yieldToEvents()]);
  }
  return done;
}

function toResult(s: EngineState, best: TrialOutcome, r: Refit): EngineResult {
  return {
    engine: s.name, version: r.version, params: best.params, rounds: best.bestRound, scores: best.scores, check: best.check,
    trials: s.started, modelText: r.modelText, importance: r.importance, ...(best.oof ? { oof: best.oof } : {}),
  };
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
  const r = await refitModel(engine, s.name, e, task, numClass, best.params, best.bestRound, opts.seed, {
    now: opts.now, yieldToEvents: opts.yieldToEvents, stopped: opts.discard,
  });
  return toResult(s, best, r);
}
