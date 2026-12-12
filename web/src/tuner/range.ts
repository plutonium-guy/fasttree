// How far a score can be trusted: the band it would likely fall in on other rows like these, and,
// for small files, how much it changes when the rows are split another way.
import { pick, subset, type Encoded } from '../data/encode';
import { makeSplits } from '../data/split';
import type { Engine } from '../engine/types';
import { mix, mixEach, openText } from '../model/open';
import type { EngineName, Task } from '../types';
import { refitModel, splitTask } from './helper';
import { Rng } from './rng';
import type { Params } from './spaces';

export interface ScoreRange {
  metric: 'accuracy' | 'mae';
  value: number;
  low: number;
  high: number;
  rows: number;
  /** Small files: the model was trained and checked again on other splits of the rows. */
  repeats?: { times: number; low: number; high: number };
}

const Z = 1.96;
const REPEATS = 10;
/** Time the repeats may take in all, in ms. */
const REPEAT_MS = 8000;

/** One miss per row: how far off a number is, or 1 for a right answer and 0 for a wrong one. */
export function perRow(task: Task, y: ArrayLike<number>, pred: ArrayLike<number>, outputs: number): number[] {
  return Array.from(y, (truth, r) => {
    if (task === 'regression') return Math.abs(truth - pred[r]!);
    if (task === 'binary') return (pred[r]! >= 0.5 ? 1 : 0) === Math.round(truth) ? 1 : 0;
    let best = 0;
    for (let k = 1; k < outputs; k++) if (pred[r * outputs + k]! > pred[r * outputs + best]!) best = k;
    return best === Math.round(truth) ? 1 : 0;
  });
}

/** The band of 95 in 100: Wilson's for a share, the usual one for an average. */
export function rangeOf(task: Task, values: number[], centre?: number): ScoreRange {
  const n = values.length;
  const mean = values.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const v = centre ?? mean;
  if (task === 'regression') {
    let sq = 0;
    for (const x of values) sq += (x - mean) ** 2;
    const half = n > 1 ? (Z * Math.sqrt(sq / (n - 1))) / Math.sqrt(n) : 0;
    return { metric: 'mae', value: v, low: Math.max(0, v - half), high: v + half, rows: n };
  }
  const z2 = Z * Z;
  const mid = (v + z2 / (2 * n)) / (1 + z2 / n);
  const half = (Z * Math.sqrt((v * (1 - v)) / n + z2 / (4 * n * n))) / (1 + z2 / n);
  return { metric: 'accuracy', value: v, low: Math.max(0, mid - half), high: Math.min(1, mid + half), rows: n };
}

export interface Part { engine: EngineName; params: Params; rounds: number }

/** Trains the chosen settings again on other splits of a small file, and measures each time. */
export async function repeatedRange(
  engine: Engine, dev: Encoded, task: Task, numClass: number, parts: Part[], shares: { weight: number; weights?: number[] } | null, seed: number,
  ctl: { now(): number; yieldToEvents(): Promise<void>; stopped(): boolean },
): Promise<ScoreRange | null> {
  const outputs = task === 'multiclass' ? numClass : 1;
  const start = ctl.now();
  const scores: number[] = [];
  let first: number[] = [];
  for (let t = 0; t < REPEATS; t++) {
    if (t >= 2 && (ctl.now() - start) * ((t + 1) / t) > REPEAT_MS) break;
    const misses: number[] = [];
    for (const f of makeSplits(dev.y, splitTask(task), new Rng(seed + 100 + t))) {
      const train = subset(dev, f.train);
      const ask = subset(dev, f.valid);
      const raws: Float64Array[] = [];
      for (const p of parts) {
        const fitted = await refitModel(engine, p.engine, train, task, numClass, p.params, p.rounds, seed, ctl);
        const m = openText(engine, p.engine, fitted.modelText, task, numClass);
        try {
          raws.push(m.ask(ask).raw);
        } finally {
          m.free();
        }
      }
      const [a, b] = raws;
      const pred = !b || !shares ? a! : shares.weights ? mixEach(a!, b, shares.weights, 1, true) : mix(a!, b, shares.weight);
      misses.push(...perRow(task, pick(dev.y, f.valid), pred, outputs));
    }
    if (t === 0) first = misses;
    scores.push(misses.reduce((a, b) => a + b, 0) / Math.max(1, misses.length));
  }
  if (scores.length === 0) return null;
  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  return { ...rangeOf(task, first, mean), repeats: { times: scores.length, low: Math.min(...scores), high: Math.max(...scores) } };
}
