import type { Task } from '../types';

export interface Scores { tuning: number; mae?: number; r2?: number; accuracy?: number; auc?: number; }

/**
 * Display scores for one validation set. `pred` holds rows * numOutputs values:
 * the prediction for regression, P(class 1) for binary, class probabilities for multiclass.
 */
export function computeScores(task: Task, y: Float32Array, pred: Float64Array, numOutputs: number): Omit<Scores, 'tuning'> {
  if (task === 'regression') return { mae: mae(y, pred), r2: r2(y, pred) };
  if (task === 'binary') {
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
