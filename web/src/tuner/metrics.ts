import type { Task } from '../types';

export interface Scores { tuning: number; mae?: number; r2?: number; accuracy?: number; auc?: number; }

/**
 * For a two-answer model, what each cut-off would have given on rows it did not train on.
 * Entry i is for the cut-off (i + 1) / 100: the second answer is given from that chance on.
 */
export interface CutCurve {
  /** Rows whose true answer is the second one, and the first one. */
  pos: number;
  neg: number;
  /** Second-answer rows caught, and first-answer rows wrongly called the second, per cut-off. */
  tp: number[];
  fp: number[];
}
export const CUT_STEPS = 99;

/**
 * The model's answers next to the true ones, on rows it did not train on. Numbers: a sample of
 * (actual, predicted) pairs. Classes: `counts[actual][predicted]` over all those rows (two
 * answers: at a cut-off of 0.5, with `cut` for every other one). Several labels: one such
 * two-by-two table per label.
 */
export type HoldoutCheck =
  | { kind: 'points'; actual: number[]; predicted: number[] }
  | { kind: 'table'; counts: number[][]; cut?: CutCurve }
  | { kind: 'labels'; tables: number[][][] }
  /**
   * Forecasting: the latest part of the history, never trained on, next to what the model would
   * have forecast for it `horizon` steps earlier. `when`/`actual`/`predicted` are one series
   * (`series` names it when there are several); `mae` and `naiveMae` cover all of them.
   * `naiveMae`: how far off it is to repeat the value from `horizon` steps before.
   */
  | { kind: 'backtest'; series: string | null; when: string[]; actual: number[]; predicted: number[]; mae: number; naiveMae: number; ahead: string;
      /** Held-back rows the numbers rest on, and dates missing inside the histories. Absent in older results. */
      rows?: number; gaps?: number };

/** Pairs kept for the picture; more would only overdraw. */
export const CHECK_POINTS = 400;

export interface CheckSet { y: Float32Array; pred: Float64Array; /** Several labels: which label this set is for. */ label?: number }

/** The two-by-two table a cut-off gives: `[actual][predicted]`. */
export function tableAt(cut: CutCurve, threshold: number): number[][] {
  const i = Math.min(CUT_STEPS - 1, Math.max(0, Math.round(threshold * 100) - 1));
  const tp = cut.tp[i] ?? 0;
  const fp = cut.fp[i] ?? 0;
  return [[cut.neg - fp, fp], [cut.pos - tp, tp]];
}

function cutCurve(sets: CheckSet[]): CutCurve {
  // Rows per whole-percent chance, then summed from the top down.
  const posAt = new Array<number>(CUT_STEPS + 2).fill(0);
  const negAt = new Array<number>(CUT_STEPS + 2).fill(0);
  let pos = 0;
  let neg = 0;
  for (const s of sets) {
    for (let r = 0; r < s.y.length; r++) {
      // The highest cut-off (in hundredths) this row still passes.
      const step = Math.min(CUT_STEPS + 1, Math.max(0, Math.floor(s.pred[r]! * 100 + 1e-9)));
      if (s.y[r] === 1) { pos++; posAt[step]!++; } else { neg++; negAt[step]!++; }
    }
  }
  const tp = new Array<number>(CUT_STEPS).fill(0);
  const fp = new Array<number>(CUT_STEPS).fill(0);
  let t = posAt[CUT_STEPS + 1]!;
  let f = negAt[CUT_STEPS + 1]!;
  for (let i = CUT_STEPS; i >= 1; i--) {
    t += posAt[i]!;
    f += negAt[i]!;
    tp[i - 1] = t;
    fp[i - 1] = f;
  }
  return { pos, neg, tp, fp };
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
function auc(y: Float32Array, p: Float64Array): number | undefined {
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
