// What a model has to beat: an answer that ignores every column, and a plain linear model.
// Both learn from the rows the search used and are scored on the same rows as the model.
import { subset, type Encoded } from '../data/encode';
import type { Task } from '../types';
import { computeScores } from './metrics';

export interface BaselineScores { mae?: number; accuracy?: number; auc?: number }
export interface Baselines {
  /** The same answer for every row: the middle value, or the most common answer. */
  simple: BaselineScores;
  /** A ridge regression on the same columns (numbers scaled, categories as yes/no columns). */
  linear?: BaselineScores;
}

/** Most yes/no columns made of one category column, and most columns in all. */
const MAX_LEVELS = 30;
const MAX_COLUMNS = 300;
/** Upper limit of the work for one linear model: rows * columns². */
const MAX_WORK = 4e8;

interface Expander { width: number; fill(out: Float64Array, x: Float32Array, at: number): void }

/** Turns a row of the feature matrix into numbers a linear model can use. The last column is the constant 1. */
function expander(e: Encoded): Expander {
  const parts: { c: number; mean: number; scale: number; levels: number[] | null; gaps: boolean }[] = [];
  const cats = new Set(e.catIdx);
  let width = 1;
  for (let c = 0; c < e.cols; c++) {
    if (cats.has(c)) {
      const counts = new Map<number, number>();
      for (let r = 0; r < e.rows; r++) {
        const v = e.x[r * e.cols + c]!;
        if (!Number.isNaN(v)) counts.set(v, (counts.get(v) ?? 0) + 1);
      }
      const levels = [...counts].sort((a, b) => b[1] - a[1]).slice(0, MAX_LEVELS).map(([v]) => v);
      if (width + levels.length > MAX_COLUMNS) continue;
      parts.push({ c, mean: 0, scale: 1, levels, gaps: false });
      width += levels.length;
      continue;
    }
    let n = 0, sum = 0, sq = 0;
    for (let r = 0; r < e.rows; r++) {
      const v = e.x[r * e.cols + c]!;
      if (Number.isNaN(v)) continue;
      n++;
      sum += v;
    }
    const mean = n > 0 ? sum / n : 0;
    for (let r = 0; r < e.rows; r++) {
      const v = e.x[r * e.cols + c]!;
      if (!Number.isNaN(v)) sq += (v - mean) ** 2;
    }
    const scale = Math.sqrt(sq / Math.max(1, n));
    if (!(scale > 0) || !Number.isFinite(scale)) continue;
    const gaps = n < e.rows;
    if (width + (gaps ? 2 : 1) > MAX_COLUMNS) continue;
    parts.push({ c, mean, scale, levels: null, gaps });
    width += gaps ? 2 : 1;
  }
  return {
    width,
    fill(out, x, at) {
      let k = 0;
      for (const p of parts) {
        const v = x[at + p.c]!;
        if (p.levels) {
          for (const level of p.levels) out[k++] = v === level ? 1 : 0;
        } else {
          out[k++] = Number.isNaN(v) ? 0 : Math.max(-10, Math.min(10, (v - p.mean) / p.scale));
          if (p.gaps) out[k++] = Number.isNaN(v) ? 1 : 0;
        }
      }
      out[k] = 1;
    },
  };
}

/** Solves A X = B for a symmetric positive definite A (overwritten); B has `m` columns. Null when it cannot. */
function solve(a: Float64Array, n: number, b: Float64Array, m: number): Float64Array | null {
  for (let j = 0; j < n; j++) {
    let d = a[j * n + j]!;
    for (let k = 0; k < j; k++) d -= a[j * n + k]! ** 2;
    if (!(d > 1e-12)) return null;
    const root = Math.sqrt(d);
    a[j * n + j] = root;
    for (let i = j + 1; i < n; i++) {
      let s = a[i * n + j]!;
      for (let k = 0; k < j; k++) s -= a[i * n + k]! * a[j * n + k]!;
      a[i * n + j] = s / root;
    }
  }
  const x = Float64Array.from(b);
  for (let c = 0; c < m; c++) {
    for (let i = 0; i < n; i++) {
      let s = x[i * m + c]!;
      for (let k = 0; k < i; k++) s -= a[i * n + k]! * x[k * m + c]!;
      x[i * m + c] = s / a[i * n + i]!;
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = x[i * m + c]!;
      for (let k = i + 1; k < n; k++) s -= a[k * n + i]! * x[k * m + c]!;
      x[i * m + c] = s / a[i * n + i]!;
    }
  }
  return x;
}

/** Outputs of a linear model fitted on `train`, for the rows of `ask`: rows * outputs. */
function linear(train: Encoded, ask: Encoded, outputs: number, truth: (r: number, k: number) => number): Float64Array | null {
  const ex = expander(train);
  const p = ex.width;
  if (p < 2) return null;
  const most = Math.max(500, Math.floor(MAX_WORK / (p * p)));
  const step = Math.max(1, Math.ceil(train.rows / most));
  const a = new Float64Array(p * p);
  const b = new Float64Array(p * outputs);
  const row = new Float64Array(p);
  for (let r = 0; r < train.rows; r += step) {
    ex.fill(row, train.x, r * train.cols);
    for (let i = 0; i < p; i++) {
      const v = row[i]!;
      if (v === 0) continue;
      for (let j = 0; j <= i; j++) a[i * p + j]! += v * row[j]!;
      for (let k = 0; k < outputs; k++) b[i * outputs + k]! += v * truth(r, k);
    }
  }
  // A light pull towards 0 keeps look-alike columns from fighting each other; the constant is left free.
  for (let i = 0; i < p; i++) a[i * p + i]! += i === p - 1 ? 1e-9 : 1;
  const w = solve(a, p, b, outputs);
  if (!w) return null;
  const out = new Float64Array(ask.rows * outputs);
  for (let r = 0; r < ask.rows; r++) {
    ex.fill(row, ask.x, r * ask.cols);
    for (let k = 0; k < outputs; k++) {
      let s = 0;
      for (let i = 0; i < p; i++) s += row[i]! * w[i * outputs + k]!;
      out[r * outputs + k] = s;
    }
  }
  return out.every(Number.isFinite) ? out : null;
}

const argmax = (v: Float64Array, r: number, k: number): number => {
  let best = 0;
  for (let j = 1; j < k; j++) if (v[r * k + j]! > v[r * k + best]!) best = j;
  return best;
};

function median(y: Float32Array): number {
  const s = Float32Array.from(y).sort();
  return s.length === 0 ? 0 : s[(s.length - 1) >> 1]!;
}

/** Both baselines, learned on `train` and scored on `ask`. */
export function baselineOn(train: Encoded, ask: Encoded, task: Task, numClass: number): Baselines {
  const n = ask.rows;
  if (task === 'regression') {
    const mid = median(train.y);
    const pred = linear(train, ask, 1, (r) => train.y[r]!);
    const mae = (f: (r: number) => number): number => {
      let s = 0;
      for (let r = 0; r < n; r++) s += Math.abs(ask.y[r]! - f(r));
      return s / Math.max(1, n);
    };
    return { simple: { mae: mae(() => mid) }, ...(pred ? { linear: { mae: mae((r) => pred[r]!) } } : {}) };
  }
  if (task === 'multilabel') {
    const truth = train.labels ?? [];
    const asked = ask.labels ?? [];
    const k = truth.length;
    const pred = k > 0 ? linear(train, ask, k, (r, j) => truth[j]!.y[r]!) : null;
    let simple = 0;
    let right = 0;
    truth.forEach((l, j) => {
      let yes = 0;
      for (const v of l.y) yes += v;
      const most = yes * 2 > l.y.length ? 1 : 0;
      for (let r = 0; r < n; r++) {
        if (asked[j]!.y[r] === most) simple++;
        if (pred && asked[j]!.y[r] === (pred[r * k + j]! >= 0.5 ? 1 : 0)) right++;
      }
    });
    const cells = Math.max(1, n * k);
    return { simple: { accuracy: simple / cells }, ...(pred ? { linear: { accuracy: right / cells } } : {}) };
  }
  const classes = task === 'binary' ? 2 : numClass;
  const counts = new Array<number>(classes).fill(0);
  for (const v of train.y) counts[Math.round(v)]!++;
  const most = counts.indexOf(Math.max(...counts));
  let simple = 0;
  for (let r = 0; r < n; r++) if (Math.round(ask.y[r]!) === most) simple++;
  const out: Baselines = { simple: { accuracy: simple / Math.max(1, n), ...(task === 'binary' ? { auc: 0.5 } : {}) } };
  if (task === 'binary') {
    const pred = linear(train, ask, 1, (r) => train.y[r]!);
    if (pred) {
      const s = computeScores('binary', ask.y, pred.map((v) => Math.min(1 - 1e-6, Math.max(1e-6, v))), 1);
      out.linear = { ...(s.accuracy !== undefined ? { accuracy: s.accuracy } : {}), ...(s.auc !== undefined ? { auc: s.auc } : {}) };
    }
  } else {
    const pred = linear(train, ask, classes, (r, k) => (Math.round(train.y[r]!) === k ? 1 : 0));
    if (pred) {
      let right = 0;
      for (let r = 0; r < n; r++) if (argmax(pred, r, classes) === Math.round(ask.y[r]!)) right++;
      out.linear = { accuracy: right / Math.max(1, n) };
    }
  }
  return out;
}

/** Averages per measure, weighted by the rows each was taken on; a measure missing anywhere is left out. */
function average(parts: { b: Baselines; rows: number }[]): Baselines {
  const of = (pick: (b: Baselines) => BaselineScores | undefined): BaselineScores => {
    const out: BaselineScores = {};
    const rows = parts.reduce((n, p) => n + p.rows, 0);
    for (const key of ['mae', 'accuracy', 'auc'] as const) {
      const values = parts.map((p) => pick(p.b)?.[key]);
      if (rows > 0 && values.every((v) => v !== undefined)) out[key] = values.reduce((n: number, v, i) => n + v! * parts[i]!.rows, 0) / rows;
    }
    return out;
  };
  return { simple: of((b) => b.simple), ...(parts.every((p) => p.b.linear) ? { linear: of((b) => b.linear) } : {}) };
}

/** The baselines for a training run: on the rows set aside, or fold by fold where there are none. */
export function baselines(all: Encoded, dev: Encoded, test: Int32Array | null, task: Task, numClass: number): Baselines | null {
  if (test) return baselineOn(dev, subset(all, test), task, numClass);
  const folds = dev.folds ?? [];
  if (folds.length === 0) return null;
  return average(folds.map((f) => ({ b: baselineOn(subset(dev, f.train), subset(dev, f.valid), task, numClass), rows: f.valid.length })));
}
