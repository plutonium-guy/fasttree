import type { Task } from '../types';
import type { Rng } from '../tuner/rng';
import { DataError } from './encode';

export interface Fold { train: Int32Array; valid: Int32Array; }

const HOLDOUT_MIN_ROWS = 2000;
const FOLDS = 5;

function rowsText(n: number): string {
  return `${n} row${n === 1 ? '' : 's'}`;
}

function classError(subject: string, classIndex: number, rowCount: number, minRows: number): DataError {
  return new DataError(
    `${subject} has only ${rowsText(rowCount)}, but at least ${minRows} are needed to validate the model. ` +
      'Remove this class or add more examples of it.',
    { classIndex, rowCount, minRows },
  );
}

function sorted(a: number[]): Int32Array {
  const r = Int32Array.from(a);
  r.sort();
  return r;
}

function groups(y: Float32Array, task: Task): number[][] {
  if (task === 'regression') return [Array.from({ length: y.length }, (_, i) => i)];
  let k = 0;
  for (const v of y) k = Math.max(k, Math.round(v) + 1);
  const g: number[][] = Array.from({ length: k }, () => []);
  for (let i = 0; i < y.length; i++) g[Math.round(y[i]!)]!.push(i);
  return g;
}

function shuffled(a: number[], rng: Rng): number[] {
  const t = Int32Array.from(a);
  rng.shuffle(t);
  return Array.from(t);
}

export function makeSplits(y: Float32Array, task: Task, rng: Rng): Fold[] {
  const n = y.length;
  const holdout = n >= HOLDOUT_MIN_ROWS;
  const need = holdout ? 2 : FOLDS;
  // Below the hold-out size every fold needs a validation row and some rows to train on.
  if (n < FOLDS) {
    throw new DataError(
      `The data has only ${rowsText(n)} with a value in the column to predict, but at least ${FOLDS} are needed ` +
        'to train and validate a model. Add more rows.',
    );
  }
  const g = groups(y, task);
  if (task !== 'regression') {
    g.forEach((rows, c) => {
      if (rows.length < need) throw classError(`Class ${c}`, c, rows.length, need);
    });
  }
  const shuffledGroups = g.map((rows) => shuffled(rows, rng));

  const validSets: number[][] = holdout ? [[]] : Array.from({ length: FOLDS }, () => []);
  if (holdout) {
    if (task === 'regression') {
      validSets[0] = shuffledGroups[0]!.slice(0, Math.round(0.2 * n));
    } else {
      for (const rows of shuffledGroups) {
        const k = Math.min(rows.length - 1, Math.max(1, Math.round(0.2 * rows.length)));
        const valid = validSets[0]!;
        for (let i = 0; i < k; i++) valid.push(rows[i]!);
      }
    }
  } else {
    // Round-robin across classes with a running offset keeps fold sizes balanced.
    let offset = 0;
    for (const rows of shuffledGroups) {
      rows.forEach((r, i) => validSets[(offset + i) % FOLDS]!.push(r));
      offset = (offset + rows.length) % FOLDS;
    }
  }

  return validSets.map((v) => {
    const isValid = new Uint8Array(n);
    for (const i of v) isValid[i] = 1;
    const train: number[] = [];
    for (let i = 0; i < n; i++) if (!isValid[i]) train.push(i);
    return { train: Int32Array.from(train), valid: sorted(v) };
  });
}

/** Rewrites a per-class split error so it names the class by its label text. */
export function describeSplitError(e: DataError, classLabels: string[]): string {
  if (e.classIndex === undefined || e.rowCount === undefined || e.minRows === undefined) return e.message;
  const label = classLabels[e.classIndex];
  if (label === undefined) return e.message;
  return classError(`The class "${label}"`, e.classIndex, e.rowCount, e.minRows).message;
}

/** Share of the rows set aside before the search and used only once, to score the finished model. */
export const TEST_SHARE = 0.2;
/** Below this many rows nothing is set aside: every row is needed to learn from. */
export const TEST_MIN_ROWS = 200;

/**
 * Rows to set aside for the final check, and the rest. Each answer keeps its share in both parts;
 * a rare answer keeps at least FOLDS rows in the rest, so the search can still validate on it.
 * Null when there are too few rows.
 */
/**
 * Sets aside the latest rows instead of random ones: `days[i]` is row i's date (NaN: none, the
 * row stays to learn from). The fifth with the latest dates is the test part; of the rest, the
 * latest fifth is what the search validates on. Null when there are too few dated rows.
 */
export function timeTestSplit(days: Float64Array): { dev: Int32Array; test: Int32Array; fold: { train: Int32Array; valid: Int32Array }; from: number } | null {
  const dated: number[] = [];
  for (let i = 0; i < days.length; i++) if (Number.isFinite(days[i]!)) dated.push(i);
  if (dated.length < TEST_MIN_ROWS) return null;
  dated.sort((a, b) => days[a]! - days[b]! || a - b);
  // Rows of one date stay together: the cut falls where a new date begins.
  const cutAt = (list: number[]): number => {
    let k = Math.floor(list.length * (1 - TEST_SHARE));
    while (k > 0 && k < list.length && days[list[k]!] === days[list[k - 1]!]) k++;
    return k;
  };
  const k = cutAt(dated);
  if (k <= 0 || k >= dated.length) return null;
  const isTest = new Uint8Array(days.length);
  for (let i = k; i < dated.length; i++) isTest[dated[i]!] = 1;
  const earlier = dated.slice(0, k);
  const v = cutAt(earlier);
  if (v <= 0 || v >= earlier.length) return null;
  const isValid = new Uint8Array(days.length);
  for (let i = v; i < earlier.length; i++) isValid[earlier[i]!] = 1;
  const dev: number[] = [];
  const test: number[] = [];
  const train: number[] = [];
  const valid: number[] = [];
  for (let i = 0; i < days.length; i++) {
    if (isTest[i]) {
      test.push(i);
      continue;
    }
    (isValid[i] ? valid : train).push(dev.length);
    dev.push(i);
  }
  return { dev: Int32Array.from(dev), test: Int32Array.from(test), fold: { train: Int32Array.from(train), valid: Int32Array.from(valid) }, from: days[dated[k]!]! };
}

export function testSplit(y: Float32Array, task: Task, rng: Rng): { dev: Int32Array; test: Int32Array } | null {
  const n = y.length;
  if (n < TEST_MIN_ROWS) return null;
  const isTest = new Uint8Array(n);
  let count = 0;
  for (const rows of groups(y, task)) {
    const order = shuffled(rows, rng);
    const k = Math.max(0, Math.min(Math.round(TEST_SHARE * rows.length), rows.length - FOLDS));
    for (let i = 0; i < k; i++) isTest[order[i]!] = 1;
    count += k;
  }
  if (count < TEST_MIN_ROWS * TEST_SHARE * 0.5) return null;
  const dev = new Int32Array(n - count);
  const test = new Int32Array(count);
  let d = 0, t = 0;
  for (let i = 0; i < n; i++) if (isTest[i]) test[t++] = i; else dev[d++] = i;
  return { dev, test };
}
