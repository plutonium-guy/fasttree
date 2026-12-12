import type { Task } from '../types';

export interface Scores { tuning: number; mae?: number; r2?: number; accuracy?: number; auc?: number; }

/**
 * For a two-answer model, what each cut-off would have given on rows it did not train on.
 * Entry i is for the cut-off `at[i]`: the second answer is given from that chance on. Without
 * `at` (results of an older version) entry i is for (i + 1) / 100.
 */
export interface CutCurve {
  at?: number[];
  /** Rows whose true answer is the second one, and the first one. */
  pos: number;
  neg: number;
  /** Second-answer rows caught, and first-answer rows wrongly called the second, per cut-off. */
  tp: number[];
  fp: number[];
}
export const CUT_STEPS = 99;
/** Whole percents, and tenths of a percent below 1% and above 99% for answers that are very rare. */
export const CUT_POINTS: number[] = [
  ...Array.from({ length: 9 }, (_, i) => (i + 1) / 1000),
  ...Array.from({ length: CUT_STEPS }, (_, i) => (i + 1) / 100),
  ...Array.from({ length: 9 }, (_, i) => (991 + i) / 1000),
];
const HUNDREDTHS: number[] = Array.from({ length: CUT_STEPS }, (_, i) => (i + 1) / 100);

/** The cut-offs a curve holds numbers for. */
export const cutPoints = (cut?: CutCurve): number[] => cut?.at ?? (cut ? HUNDREDTHS : CUT_POINTS);

/** The entry of the curve nearest to a cut-off. */
export function cutIndex(points: number[], threshold: number): number {
  let best = 0;
  for (let i = 1; i < points.length; i++) if (Math.abs(points[i]! - threshold) < Math.abs(points[best]! - threshold) - 1e-12) best = i;
  return best;
}

/** A cut-off as the page keeps it: one of `CUT_POINTS`. */
export const snapCut = (v: number): number => CUT_POINTS[cutIndex(CUT_POINTS, v)]!;

/** A cut-off in words: whole percents, with a decimal only near the ends. */
export const cutText = (v: number): string => `${Number((v * 100).toFixed(1))}%`;

/**
 * The model's answers next to the true ones, on rows it did not train on. Numbers: a sample of
 * (actual, predicted) pairs. Classes: `counts[actual][predicted]` over all those rows (two
 * answers: at a cut-off of 0.5, with `cut` for every other one). Several labels: one such
 * two-by-two table per label.
 */
export type HoldoutCheck =
  | { kind: 'points'; actual: number[]; predicted: number[] }
  | { kind: 'table'; counts: number[][]; cut?: CutCurve;
      /** Two answers, where there were enough rows: the numbers a credit team asks for, and stated chances against what happened. */
      card?: Scorecard; reliability?: ReliabilityBin[] }
  | { kind: 'labels'; tables: number[][][] }
  /**
   * Forecasting: the latest part of the history, never trained on, next to what the model would
   * have forecast for it `horizon` steps earlier. `when`/`actual`/`predicted` are one series
   * (`series` names it when there are several); `mae` and `naiveMae` cover all of them.
   * `naiveMae`: how far off it is to repeat the value from `horizon` steps before.
   */
  | { kind: 'backtest'; series: string | null; when: string[]; actual: number[]; predicted: number[]; mae: number; naiveMae: number; ahead: string;
      /** Held-back rows the numbers rest on, and dates missing inside the histories. Absent in older results. */
      rows?: number; gaps?: number;
      /** Dates that were missing and filled with the value before them. */
      filled?: number;
      /** They were counted as 0 instead. */
      zero?: boolean;
      /** The held-back part cut into consecutive periods, each forecast by a model that had learned only from the dates before it. */
      periods?: { from: string; to: string; rows: number; mae: number; naiveMae: number }[];
      /** How far off it is per number of steps ahead, for the look-aheads that have a model of their own. */
      steps?: { ahead: number; rows: number; mae: number; naiveMae: number }[];
      /** The part of the model's expected change that is kept at the longest look-ahead (0..1), when not all of it. */
      keep?: number };

/** Rows in tenths by the chance the model gave, highest first. */
export interface Scorecard {
  /** Largest gap between the share of second answers and of first answers found above a cut-off (0..1). */
  ks: number;
  /** 2 x AUC - 1. */
  gini: number;
  deciles: { rows: number; hits: number; from: number; to: number }[];
}
/** Rows whose stated chance fell in one tenth of the scale: how many, the mean stated chance, and how often the second answer was true. */
export interface ReliabilityBin { rows: number; stated: number; rate: number }

/** Pairs kept for the picture; more would only overdraw. */
export const CHECK_POINTS = 400;

export interface CheckSet { y: Float32Array; pred: Float64Array; /** Several labels: which label this set is for. */ label?: number }

/** The two-by-two table a cut-off gives: `[actual][predicted]`. */
export function tableAt(cut: CutCurve, threshold: number): number[][] {
  const i = cutIndex(cutPoints(cut), threshold);
  const tp = cut.tp[i] ?? 0;
  const fp = cut.fp[i] ?? 0;
  return [[cut.neg - fp, fp], [cut.pos - tp, tp]];
}

export function cutCurve(sets: CheckSet[]): CutCurve {
  const at = CUT_POINTS;
  // Rows by how many cut-offs they pass, then summed from the top down.
  const posAt = new Array<number>(at.length + 1).fill(0);
  const negAt = new Array<number>(at.length + 1).fill(0);
  let pos = 0;
  let neg = 0;
  for (const s of sets) {
    for (let r = 0; r < s.y.length; r++) {
      const p = s.pred[r]! + 1e-9;
      let lo = 0;
      let hi = at.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (at[mid]! <= p) lo = mid + 1;
        else hi = mid;
      }
      if (s.y[r] === 1) { pos++; posAt[lo]!++; } else { neg++; negAt[lo]!++; }
    }
  }
  const tp = new Array<number>(at.length).fill(0);
  const fp = new Array<number>(at.length).fill(0);
  let t = 0;
  let f = 0;
  for (let i = at.length; i >= 1; i--) {
    t += posAt[i]!;
    f += negAt[i]!;
    tp[i - 1] = t;
    fp[i - 1] = f;
  }
  return { at: [...at], pos, neg, tp, fp };
}

function twoByTwo(sets: CheckSet[]): number[][] {
  const counts = [[0, 0], [0, 0]];
  for (const s of sets) {
    for (let r = 0; r < s.y.length; r++) counts[s.y[r] === 1 ? 1 : 0]![s.pred[r]! >= 0.5 ? 1 : 0]!++;
  }
  return counts;
}

/** Builds the check from each validation set's true values and predictions (as `computeScores` takes them). */
export function holdoutCheck(task: Task, sets: CheckSet[], numOutputs: number): HoldoutCheck {
  if (task === 'multilabel') {
    const labels = Math.max(0, ...sets.map((s) => (s.label ?? 0) + 1));
    return { kind: 'labels', tables: Array.from({ length: labels }, (_, l) => twoByTwo(sets.filter((s) => (s.label ?? 0) === l))) };
  }
  if (task === 'binary') return { kind: 'table', counts: twoByTwo(sets), cut: cutCurve(sets) };
  if (task === 'regression') {
    let total = 0;
    for (const s of sets) total += s.y.length;
    const step = Math.max(1, Math.ceil(total / CHECK_POINTS));
    const actual: number[] = [];
    const predicted: number[] = [];
    let i = 0;
    for (const s of sets) {
      for (let r = 0; r < s.y.length; r++, i++) {
        if (i % step !== 0) continue;
        actual.push(s.y[r]!);
        predicted.push(s.pred[r]!);
      }
    }
    return { kind: 'points', actual, predicted };
  }
  const k = numOutputs;
  const counts = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  for (const s of sets) {
    for (let r = 0; r < s.y.length; r++) {
      let best = 0;
      for (let c = 1; c < k; c++) if (s.pred[r * k + c]! > s.pred[r * k + best]!) best = c;
      const row = counts[Math.round(s.y[r]!)];
      if (row) row[best] = (row[best] ?? 0) + 1;
    }
  }
  return { kind: 'table', counts };
}

/**
 * Display scores for one validation set. `pred` holds rows * numOutputs values:
 * the prediction for regression, P(class 1) for binary (and for one label of a several-labels
 * task), class probabilities for multiclass.
 */
export function computeScores(task: Task, y: Float32Array, pred: Float64Array, numOutputs: number): Omit<Scores, 'tuning'> {
  if (task === 'regression') return { mae: mae(y, pred), r2: r2(y, pred) };
  if (task === 'binary' || task === 'multilabel') {
    let correct = 0;
    for (let i = 0; i < y.length; i++) if ((pred[i]! >= 0.5 ? 1 : 0) === y[i]) correct++;
    const out: Omit<Scores, 'tuning'> = { accuracy: correct / y.length };
    const a = auc(y, pred);
    if (a !== undefined) out.auc = a;
    return out;
  }
  let correct = 0;
  for (let i = 0; i < y.length; i++) {
    let best = 0;
    for (let k = 1; k < numOutputs; k++) if (pred[i * numOutputs + k]! > pred[i * numOutputs + best]!) best = k;
    if (best === y[i]) correct++;
  }
  return { accuracy: correct / y.length };
}

function mae(y: Float32Array, p: Float64Array): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) s += Math.abs(y[i]! - p[i]!);
  return s / y.length;
}

function r2(y: Float32Array, p: Float64Array): number {
  let mean = 0;
  for (const v of y) mean += v;
  mean /= y.length;
  let sse = 0;
  let sst = 0;
  for (let i = 0; i < y.length; i++) {
    sse += (y[i]! - p[i]!) ** 2;
    sst += (y[i]! - mean) ** 2;
  }
  if (sst === 0) return sse === 0 ? 1 : 0;
  return 1 - sse / sst;
}

/** Rank-based AUC (Mann-Whitney); tied scores share the average rank. Undefined if a class is absent. */
export function auc(y: Float32Array, p: Float64Array): number | undefined {
  const n = y.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => p[a]! - p[b]!);
  let pos = 0;
  let rankSum = 0;
  for (let i = 0; i < n; ) {
    let j = i;
    while (j + 1 < n && p[order[j + 1]!] === p[order[i]!]) j++;
    const rank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) {
      if (y[order[k]!] === 1) {
        pos++;
        rankSum += rank;
      }
    }
    i = j + 1;
  }
  const neg = n - pos;
  if (pos === 0 || neg === 0) return undefined;
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

const EPS = 1e-15;

/**
 * The measure the search minimises (RMSE for numbers, log loss otherwise), computed here so that
 * a mix of two models can be compared with each of them. `pred` as in `computeScores`.
 */
export function lossOf(task: Task, y: Float32Array, pred: Float64Array, numOutputs: number, weights?: Float32Array): number {
  let sum = 0;
  let total = 0;
  for (let i = 0; i < y.length; i++) {
    const w = weights ? weights[i]! : 1;
    total += w;
    if (task === 'regression') sum += w * (y[i]! - pred[i]!) ** 2;
    else if (task === 'multiclass') sum -= w * Math.log(Math.min(1, Math.max(EPS, pred[i * numOutputs + Math.round(y[i]!)] ?? 0)));
    else {
      const p = Math.min(1 - EPS, Math.max(EPS, pred[i]!));
      sum -= w * (y[i] === 1 ? Math.log(p) : Math.log(1 - p));
    }
  }
  if (total === 0) return Infinity;
  return task === 'regression' ? Math.sqrt(sum / total) : sum / total;
}

/** A chance corrected so that it matches how often the answer turns out true: sigmoid(a * logit(p) + b). */
export interface Calibration { a: number; b: number }

const CAL_MIN_ROWS = 100;
const CAL_MIN_CLASS = 10;
const logit = (p: number): number => {
  const q = Math.min(1 - 1e-6, Math.max(1e-6, p));
  return Math.log(q / (1 - q));
};

/** One correction for two answers; one per category or label otherwise (null where none could be fitted). */
export type Correction = Calibration | (Calibration | null)[];

/**
 * A model's own answers with its correction applied. Several categories: each category's chance
 * is corrected on its own and the row is made to add up to 1 again.
 */
export function correct(raw: Float64Array, task: Task, numOutputs: number, c: Correction | undefined | null): Float64Array {
  if (!c || task === 'regression') return raw;
  if (!Array.isArray(c)) return task === 'binary' ? raw.map((p) => calibrate(p, c)) : raw;
  if (c.length !== numOutputs || numOutputs < 1) return raw;
  const out = new Float64Array(raw.length);
  for (let r = 0; r < raw.length / numOutputs; r++) {
    let sum = 0;
    for (let k = 0; k < numOutputs; k++) {
      const v = calibrate(raw[r * numOutputs + k]!, c[k]);
      out[r * numOutputs + k] = v;
      sum += v;
    }
    if (task === 'multiclass' && sum > 0) for (let k = 0; k < numOutputs; k++) out[r * numOutputs + k]! /= sum;
  }
  return out;
}

export function calibrate(p: number, c: Calibration | undefined | null): number {
  if (!c) return p;
  return 1 / (1 + Math.exp(-(c.a * logit(p) + c.b)));
}

/**
 * Fits the correction on chances given to rows the model did not train on (every row counts the
 * same, whatever its training weight). Null when there are too few rows to say, or no sound fit.
 */
export function fitCalibration(y: ArrayLike<number>, p: ArrayLike<number>): Calibration | null {
  const n = y.length;
  let pos = 0;
  for (let i = 0; i < n; i++) if (y[i] === 1) pos++;
  if (n < CAL_MIN_ROWS || pos < CAL_MIN_CLASS || n - pos < CAL_MIN_CLASS) return null;
  const x = Float64Array.from({ length: n }, (_, i) => logit(p[i]!));
  const loss = (a: number, b: number): number => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const z = a * x[i]! + b;
      // log(1 + e^z) - y z, written to stay finite.
      s += (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z))) - (y[i] === 1 ? z : 0);
    }
    return s;
  };
  let a = 1;
  let b = 0;
  let at = loss(a, b);
  for (let iter = 0; iter < 50; iter++) {
    let ga = 0, gb = 0, haa = 1e-9, hab = 0, hbb = 1e-9;
    for (let i = 0; i < n; i++) {
      const q = 1 / (1 + Math.exp(-(a * x[i]! + b)));
      const d = q - (y[i] === 1 ? 1 : 0);
      const w = q * (1 - q);
      ga += d * x[i]!; gb += d;
      haa += w * x[i]! * x[i]!; hab += w * x[i]!; hbb += w;
    }
    const det = haa * hbb - hab * hab;
    if (!(Math.abs(det) > 1e-12)) break;
    const da = (hbb * ga - hab * gb) / det;
    const db = (haa * gb - hab * ga) / det;
    let step = 1;
    let next = loss(a - da, b - db);
    while (!(next <= at) && step > 1e-4) {
      step /= 2;
      next = loss(a - step * da, b - step * db);
    }
    if (!(next <= at)) break;
    a -= step * da;
    b -= step * db;
    const gain = at - next;
    at = next;
    if (gain < 1e-10 * n) break;
  }
  // A falling curve would turn the model's ranking upside down: not a correction.
  if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0.05 || a > 20 || Math.abs(b) > 20) return null;
  return { a: Number(a.toPrecision(8)), b: Number(b.toPrecision(8)) };
}

const CARD_MIN_ROWS = 100;

/** KS, Gini and tenths by score, from chances given to rows the model did not train on. */
export function scorecard(y: Float32Array, p: Float64Array): Scorecard | undefined {
  const n = y.length;
  const a = auc(y, p);
  if (n < CARD_MIN_ROWS || a === undefined) return undefined;
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => p[j]! - p[i]!);
  let pos = 0;
  for (const v of y) if (v === 1) pos++;
  const neg = n - pos;
  let tp = 0, fp = 0, ks = 0;
  for (let i = 0; i < n; ) {
    let j = i;
    while (j < n && p[order[j]!] === p[order[i]!]) {
      if (y[order[j]!] === 1) tp++; else fp++;
      j++;
    }
    ks = Math.max(ks, Math.abs(tp / pos - fp / neg));
    i = j;
  }
  const deciles: Scorecard['deciles'] = [];
  for (let d = 0; d < 10; d++) {
    const from = Math.round((d * n) / 10);
    const to = Math.round(((d + 1) * n) / 10);
    if (to <= from) continue;
    let hits = 0;
    for (let i = from; i < to; i++) if (y[order[i]!] === 1) hits++;
    deciles.push({ rows: to - from, hits, from: p[order[to - 1]!]!, to: p[order[from]!]! });
  }
  return { ks, gini: 2 * a - 1, deciles };
}

/** Stated chance against what happened, per tenth of the scale; empty tenths are left out. */
export function reliability(y: Float32Array, p: Float64Array): ReliabilityBin[] | undefined {
  if (y.length < CARD_MIN_ROWS) return undefined;
  const rows = new Array<number>(10).fill(0);
  const stated = new Array<number>(10).fill(0);
  const hits = new Array<number>(10).fill(0);
  for (let i = 0; i < y.length; i++) {
    const b = Math.min(9, Math.max(0, Math.floor(p[i]! * 10)));
    rows[b]!++;
    stated[b]! += p[i]!;
    if (y[i] === 1) hits[b]!++;
  }
  return rows.flatMap((n, b) => (n === 0 ? [] : [{ rows: n, stated: stated[b]! / n, rate: hits[b]! / n }]));
}
