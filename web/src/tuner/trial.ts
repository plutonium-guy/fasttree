import { EngineError, type Booster, type Dataset, type Engine } from '../engine/types';
import type { EngineName, Task } from '../types';
import { pick, takeRows, targetsOf, type Encoded } from '../data/encode';
import type { Fold } from '../data/split';
import { computeScores, holdoutCheck, type CheckSet, type HoldoutCheck, type Scores } from './metrics';
import { shouldPrune } from './pruner';
import { engineParams, snapBins, type Params } from './spaces';
import type { FinishedTrial } from './tpe';

/** LightGBM's own bin count: the folds built without asking for one. */
const DEFAULT_BINS = 255;
const MAX_ROUNDS = 2000;
/** Rounds without a better score before a trial stops: a slow learner needs longer to show progress. */
export function patience(params: Params): number {
  const rate = params.eta ?? params.learning_rate;
  if (rate === undefined || !(rate > 0)) return 50;
  return Math.min(100, Math.max(20, Math.round(5 / rate)));
}
const DEFAULT_SEED = 42;
/** Training time between yields to the event loop, so a stop message is seen promptly. */
export const YIELD_INTERVAL_MS = 50;

export interface TrialOutcome { params: Params; value: number; bestRound: number; curve: number[]; scores: Scores; check: HoldoutCheck; state: 'done' | 'pruned' | 'cut';
  /**
   * What the trial gave for its validation rows, one array per entry of `PreparedData.folds`.
   * Only on a trial that beats every earlier one it was told about: the best trial's are kept.
   */
  oof?: Float64Array[]; }
export interface TrialControl {
  deadline: number;
  now(): number;
  cancelled(): boolean;
  /** Awaited after a round once YIELD_INTERVAL_MS have passed since the last yield. */
  yieldToEvents(): Promise<void>;
  onRound?(round: number, value: number): void;
  /** Seed passed to the engine params. Default 42. */
  seed?: number;
  /** Train exactly this many rounds: no early stop, no pruning. */
  rounds?: number;
}
export type FoldSet = { train: Dataset; valid: Dataset; yValid: Float32Array; label: number }[];
export interface PreparedData {
  task: Task;
  numClass: number;
  cols: number;
  catIdx: number[];
  monotone?: number[];
  /** One entry per fold; for several labels, one per fold and label (`label` says which). Binned the library's default way. */
  folds: FoldSet;
  /**
   * The same folds binned into at most `maxBin` bins (LightGBM only; built on first ask and kept until `free`).
   * Without `maxBin`, or when it is the default, the folds above.
   */
  foldsFor(maxBin?: number): FoldSet;
  free(): void;
}

/** Fewest training rows a fold keeps when it is sampled down. */
const MIN_SAMPLE_ROWS = 3000;

/** Evenly spaced rows of `train`, in their order (so a time order survives); all of them when sampling would not drop any. */
export function sampleRows(train: Int32Array, fraction: number): Int32Array {
  const n = Math.min(train.length, Math.max(MIN_SAMPLE_ROWS, Math.round(train.length * fraction)));
  if (n >= train.length) return train;
  const out = new Int32Array(n);
  for (let i = 0; i < n; i++) out[i] = train[Math.floor((i * train.length) / n)]!;
  return out;
}

/**
 * Builds each fold's train/valid datasets once; every trial of this engine reuses them.
 * An engine that takes an uploaded matrix gets the rows once and picks each fold's rows itself, and
 * keeps only the bins of the training rows: no copy of the rows per fold on this side.
 * With `sample` below 1, each fold trains on only that share of its rows (validation rows stay whole), for quick rough scores.
 */
export function prepareData(engine: Engine, name: EngineName, e: Encoded, folds: Fold[], task: Task, numClass: number, sample = 1): PreparedData {
  const created: Dataset[] = [];
  const free = () => {
    while (created.length) created.pop()!.free();
  };
  const build = (): FoldSet => {
    const matrix = engine.uploadMatrix && engine.createDatasetRows ? engine.uploadMatrix(e.x, e.rows, e.cols) : null;
    try {
      const targets = targetsOf(e);
      return folds.flatMap((f) => {
        const trainIdx = sample < 1 ? sampleRows(f.train, sample) : f.train;
        const make = matrix
          ? (idx: Int32Array, y: Float32Array, ref: Dataset | undefined, w: Float32Array | undefined) =>
            engine.createDatasetRows!(name, matrix, idx, y, e.catIdx, ref, w, ref === undefined)
          : (() => {
            const tr = takeRows(e, trainIdx);
            const va = takeRows(e, f.valid);
            return (idx: Int32Array, y: Float32Array, ref: Dataset | undefined, w: Float32Array | undefined) => {
              const rows = idx === trainIdx ? tr : va;
              return engine.createDataset(name, rows.x, rows.rows, e.cols, y, e.catIdx, ref, w);
            };
          })();
        return targets.map((t, label) => {
          const w = t.weights;
          const train = make(trainIdx, pick(t.y, trainIdx), undefined, w && pick(w, trainIdx));
          created.push(train);
          // Weighted rows count the same way in the validation metric, so the search aims at what was asked for.
          const yValid = pick(t.y, f.valid);
          const valid = make(f.valid, yValid, train, w && pick(w, f.valid));
          created.push(valid);
          return { train, valid, yValid, label };
        });
      });
    } finally {
      matrix?.free();
    }
  };
  const byBins = new Map<number, FoldSet>();
  try {
    const base = build();
    const foldsFor = (maxBin?: number): FoldSet => {
      if (maxBin === undefined || maxBin === DEFAULT_BINS || name !== 'lightgbm' || !engine.setMaxBin) return base;
      let set = byBins.get(maxBin);
      if (!set) {
        engine.setMaxBin(maxBin);
        try {
          set = build();
        } finally {
          engine.setMaxBin(0);
        }
        byBins.set(maxBin, set);
      }
      return set;
    };
    return { task, numClass, cols: e.cols, catIdx: e.catIdx, ...(e.monotone ? { monotone: e.monotone } : {}), folds: base, foldsFor, free };
  } catch (err) {
    free();
    throw err;
  }
}

/**
 * Trains one booster per fold in lockstep, one round at a time. The trial value is the
 * best fold-mean validation metric over rounds (lower is better).
 * Throws EngineError if the engine fails or reports a non-finite metric.
 */
export async function runTrial(engine: Engine, name: EngineName, data: PreparedData, params: Params,
                               history: FinishedTrial[], ctl: TrialControl): Promise<TrialOutcome> {
  const boosters: Booster[] = [];
  try {
    const p = engineParams(name, data.task, data.numClass, params, ctl.seed ?? DEFAULT_SEED, data.monotone);
    const folds = data.foldsFor(name === 'lightgbm' && params.max_bin !== undefined ? snapBins(params.max_bin) : undefined);
    for (const f of folds) {
      const b = engine.createBooster(name, f.train, p);
      boosters.push(b);
      b.setValid(f.valid);
    }
    const curve: number[] = [];
    let value = Infinity;
    let bestRound = 0;
    let state: TrialOutcome['state'] = 'done';
    let lastYield = ctl.now();
    const most = ctl.rounds ?? MAX_ROUNDS;
    const stopAfter = patience(params);
    for (let round = 1; round <= most; round++) {
      let sum = 0;
      for (const b of boosters) {
        b.update();
        sum += b.evalValid();
      }
      const mean = sum / boosters.length;
      if (!Number.isFinite(mean)) throw new EngineError(`${name} reported a non-finite validation metric at round ${round}.`);
      curve.push(mean);
      if (mean < value || ctl.rounds !== undefined) {
        value = mean;
        bestRound = round;
      }
      ctl.onRound?.(round, mean);
      if (round - bestRound >= stopAfter) break;
      if (ctl.rounds === undefined && shouldPrune(history, round, mean)) {
        state = 'pruned';
        break;
      }
      if (ctl.now() - lastYield >= YIELD_INTERVAL_MS) {
        await ctl.yieldToEvents();
        lastYield = ctl.now();
      }
      if (round < most && (ctl.now() >= ctl.deadline || ctl.cancelled())) {
        state = 'cut';
        break;
      }
    }
    const { oof, ...rest } = averageScores(data, folds, boosters, bestRound, value);
    const leads = history.every((h) => value < h.value);
    return { params, value, bestRound, curve, ...rest, state, ...(leads ? { oof } : {}) };
  } finally {
    for (const b of boosters) b.free();
  }
}

function averageScores(data: PreparedData, folds: FoldSet, boosters: Booster[], bestRound: number, tuning: number): { scores: Scores; check: HoldoutCheck; oof: Float64Array[] } {
  const sums: Record<string, number> = {};
  const counts: Record<string, number> = {};
  const sets: CheckSet[] = [];
  let numOutputs = 1;
  folds.forEach((f, i) => {
    const b = boosters[i]!;
    const pred = b.predict(f.valid, bestRound);
    numOutputs = b.numOutputs();
    sets.push({ y: f.yValid, pred, label: f.label });
    const s = computeScores(data.task, f.yValid, pred, numOutputs);
    for (const [k, v] of Object.entries(s)) {
      if (v === undefined) continue;
      sums[k] = (sums[k] ?? 0) + v;
      counts[k] = (counts[k] ?? 0) + 1;
    }
  });
  const out: Scores = { tuning };
  for (const k of Object.keys(sums) as (keyof Omit<Scores, 'tuning'>)[]) out[k] = sums[k]! / counts[k]!;
  return { scores: out, check: holdoutCheck(data.task, sets, data.task === 'multilabel' ? data.numClass : numOutputs), oof: sets.map((s) => s.pred) };
}

/** The true answers (and weights) of each entry of `PreparedData.folds`, in the same order. */
export function validTargets(e: Encoded, folds: Fold[]): { y: Float32Array; weights?: Float32Array; label: number }[] {
  const targets = targetsOf(e);
  return folds.flatMap((f) => targets.map((t, label) => ({ y: pick(t.y, f.valid), ...(t.weights ? { weights: pick(t.weights, f.valid) } : {}), label })));
}
