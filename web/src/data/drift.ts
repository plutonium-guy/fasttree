// Has the data moved? The model file keeps how the training rows were spread over each column;
// a later file is compared with that, column by column, with the population stability index (PSI).
import type { FeatureSpec, Schema, Seen } from './encode';

const BINS = 10;
/** Columns with more values than this are not compared: the list would outweigh the model. */
const MAX_CATEGORIES = 200;
/** Fewer rows than this say too little about how a file is spread. */
export const DRIFT_MIN_ROWS = 50;
const FLOOR = 1e-4;
/** The usual reading of the index: under 0.1 nothing to see, from 0.25 on a clear change. */
export const PSI_SOME = 0.1;
export const PSI_LARGE = 0.25;

/** A history that moved this many times further than it did by itself while learning counts as changed. */
const USUAL = 1.5;

interface Matrix { x: Float32Array; rows: number; cols: number }

const round = (v: number): number => Math.round(v * 1e4) / 1e4;

function binOf(v: number, edges: number[]): number {
  let b = 0;
  while (b < edges.length && v > edges[b]!) b++;
  return b;
}

function sharesOf(m: Matrix, c: number, f: FeatureSpec, edges: number[] | null): number[] {
  const bins = edges ? edges.length + 1 : (f.categories ?? []).length;
  const counts = new Array<number>(bins + 1).fill(0);
  for (let r = 0; r < m.rows; r++) {
    const v = m.x[r * m.cols + c]!;
    if (Number.isNaN(v)) counts[bins]!++;
    else if (edges) counts[binOf(v, edges)]!++;
    else counts[Math.min(bins - 1, Math.max(0, Math.round(v)))]!++;
  }
  return counts.map((n) => (m.rows === 0 ? 0 : n / m.rows));
}

/** How far apart two spreads over the same bins are. */
function psiOf(now: number[], then: number[]): number {
  let psi = 0;
  for (let i = 0; i < now.length; i++) {
    const a = Math.max(FLOOR, now[i]!);
    const b = Math.max(FLOOR, then[i]!);
    psi += (a - b) * Math.log(a / b);
  }
  return psi;
}

function rowsOf(m: Matrix, rows: ArrayLike<number>): Matrix {
  const x = new Float32Array(rows.length * m.cols);
  for (let i = 0; i < rows.length; i++) x.set(m.x.subarray(rows[i]! * m.cols, (rows[i]! + 1) * m.cols), i * m.cols);
  return { x, rows: rows.length, cols: m.cols };
}

/** The schema with each column's spread in the training rows added. `latest`: for a history over time, the rows of its latest part. */
export function withSeen(s: Schema, m: Matrix, latest?: ArrayLike<number>): Schema {
  const end = latest && latest.length >= DRIFT_MIN_ROWS ? rowsOf(m, latest) : null;
  const features = s.features.map((f, c): FeatureSpec => {
    let seen: Seen;
    if (f.kind === 'numeric') {
      const values: number[] = [];
      for (let r = 0; r < m.rows; r++) {
        const v = m.x[r * m.cols + c]!;
        if (!Number.isNaN(v)) values.push(v);
      }
      if (values.length === 0) return f;
      values.sort((a, b) => a - b);
      const edges: number[] = [];
      for (let b = 1; b < BINS; b++) {
        const e = values[Math.min(values.length - 1, Math.floor((b * values.length) / BINS))]!;
        if (edges.length === 0 || e > edges[edges.length - 1]!) edges.push(e);
      }
      // A top edge equal to the largest value would leave the last bin empty for good.
      if (edges.length > 0 && edges[edges.length - 1]! >= values[values.length - 1]!) edges.pop();
      seen = { edges, shares: sharesOf(m, c, f, edges).map(round) };
    } else {
      if ((f.categories ?? []).length === 0 || (f.categories ?? []).length > MAX_CATEGORIES) return f;
      seen = { shares: sharesOf(m, c, f, null).map(round) };
    }
    if (end) seen.own = round(psiOf(sharesOf(end, c, f, seen.edges ?? (f.kind === 'numeric' ? [] : null)), seen.shares));
    return { ...f, seen };
  });
  return { ...s, features };
}

export interface Drift {
  /** Rows of the new file compared. */
  rows: number;
  /** Columns that could be compared, most changed first. */
  features: { name: string; psi: number; /** What that means. `usual`: the history it learned from was moving this much by itself. */ level: 'same' | 'some' | 'large' | 'usual' }[];
}

/** How far each column of new rows lies from the training rows. Null when the model keeps no spreads or the file is too small to say. */
export function driftOf(s: Schema, m: Matrix): Drift | null {
  if (m.rows < DRIFT_MIN_ROWS) return null;
  const out: Drift['features'] = [];
  s.features.forEach((f, c) => {
    const seen = f.seen;
    if (!seen) return;
    const now = sharesOf(m, c, f, f.kind === 'numeric' ? (seen.edges ?? []) : null);
    if (now.length !== seen.shares.length) return;
    const psi = psiOf(now, seen.shares);
    const level = psi < PSI_SOME ? 'same' : seen.own !== undefined && seen.own >= PSI_SOME && psi <= USUAL * seen.own ? 'usual' : psi >= PSI_LARGE ? 'large' : 'some';
    out.push({ name: f.name, psi, level });
  });
  const order = { large: 0, some: 1, usual: 2, same: 3 };
  if (out.length === 0) return null;
  return { rows: m.rows, features: out.sort((a, b) => order[a.level] - order[b.level] || b.psi - a.psi) };
}
