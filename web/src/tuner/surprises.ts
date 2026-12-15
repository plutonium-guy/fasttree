// The rows set aside that the best model got most wrong. They are often a typing mistake or an
// unusual case, which the person can go and look at in their own file.
import type { Table } from '../data/csv';
import type { Schema } from '../data/encode';
import type { Task } from '../types';

/** Rows shown, at most. */
export const SURPRISE_ROWS = 10;
/** Columns shown beside them, at most: the ones the model paid most attention to. */
export const SURPRISE_COLUMNS = 8;

export interface Surprise {
  /** Its row in the person's file as a spreadsheet numbers it: the column names are row 1. */
  row: number;
  /** The true answer, as the file wrote it. */
  actual: string;
  /** The model's answer, before it had learned from this row. */
  answer: string;
  /** Two answers or more: how sure it was of its own answer (0..1). */
  sure?: number;
  /** One cell per column of `Surprises.columns`, as the file wrote it. */
  cells: string[];
}

export interface Surprises { columns: string[]; rows: Surprise[] }

/**
 * Which rows the model got most wrong, worst first, at most `count`. Numbers: the largest
 * distance from the true value. Two answers or more: of the rows it answered wrongly, those
 * where it gave the true answer the lowest chance. `pred` holds `numOutputs` values per row
 * (chances after correction); for two answers the chance of the second, given from `threshold` on.
 */
export function worstRows(task: Task, y: ArrayLike<number>, pred: ArrayLike<number>, numOutputs: number, threshold = 0.5, count = SURPRISE_ROWS): number[] {
  const miss: { i: number; key: number }[] = [];
  for (let i = 0; i < y.length; i++) {
    const truth = y[i]!;
    if (task === 'regression') {
      const off = Math.abs(truth - pred[i]!);
      // Biggest first, so the key is its negative.
      if (Number.isFinite(off) && off > 0) miss.push({ i, key: -off });
    } else if (task === 'binary') {
      const p = pred[i]!;
      if (!Number.isFinite(p)) continue;
      const given = p >= threshold ? 1 : 0;
      if (given !== truth) miss.push({ i, key: truth === 1 ? p : 1 - p });
    } else if (task === 'multiclass') {
      const k = numOutputs;
      const t = Math.round(truth);
      if (t < 0 || t >= k) continue;
      let best = 0;
      for (let j = 1; j < k; j++) if (pred[i * k + j]! > pred[i * k + best]!) best = j;
      const chance = pred[i * k + t]!;
      if (best !== t && Number.isFinite(chance)) miss.push({ i, key: chance });
    }
  }
  miss.sort((a, b) => a.key - b.key || a.i - b.i);
  return miss.slice(0, count).map((m) => m.i);
}

/** A cell as the file wrote it. */
function cellOf(t: Table, name: string, row: number): string {
  const col = t.headers.indexOf(name);
  if (col < 0) return '';
  return (t.raw?.[name]?.[row] ?? t.columns[col]![row] ?? '').trim();
}

/** A number the model gave, to four significant digits. */
const answerNumber = (v: number): string => String(Number(v.toPrecision(4)));

/**
 * The rows set aside that the model got most wrong, ready to show. `source` gives each checked
 * row's place in `t`; `y` and `pred` are the true answers and the model's, row by row (as `worstRows`).
 * `importance` follows `schema.features`. Null for several labels, forecasts, or when it got every row right.
 */
export function surprisesOf(
  t: Table, schema: Schema, source: ArrayLike<number>, y: ArrayLike<number>, pred: ArrayLike<number>, numOutputs: number, importance: number[],
): Surprises | null {
  const task = schema.task;
  if (schema.forecast || (task !== 'regression' && task !== 'binary' && task !== 'multiclass')) return null;
  const picked = worstRows(task, y, pred, numOutputs, schema.threshold ?? 0.5);
  if (picked.length === 0) return null;
  // The file's own columns behind the features (a date for the parts made from it), most useful first.
  const weight = new Map<string, number>();
  schema.features.forEach((f, i) => {
    const name = t.derived?.[f.name] ?? f.name;
    if (name === schema.target || !t.headers.includes(name)) return;
    weight.set(name, Math.max(weight.get(name) ?? 0, importance[i] ?? 0));
  });
  const columns = [...weight.entries()].sort((a, b) => b[1] - a[1]).slice(0, SURPRISE_COLUMNS).map(([name]) => name);
  const rows = picked.map((i): Surprise => {
    const r = source[i]!;
    const actual = cellOf(t, schema.target, r);
    const cells = columns.map((c) => cellOf(t, c, r));
    // Spreadsheet rows count from 1, and the column names take the first.
    const row = (t.fileRow?.[r] ?? r) + 2;
    if (task === 'regression') return { row, actual, answer: answerNumber(pred[i]!), cells };
    if (task === 'binary') {
      const p = pred[i]!;
      const yes = p >= (schema.threshold ?? 0.5);
      return { row, actual, answer: schema.classLabels[yes ? 1 : 0] ?? '', sure: yes ? p : 1 - p, cells };
    }
    let best = 0;
    for (let j = 1; j < numOutputs; j++) if (pred[i * numOutputs + j]! > pred[i * numOutputs + best]!) best = j;
    return { row, actual, answer: schema.classLabels[best] ?? '', sure: pred[i * numOutputs + best]!, cells };
  });
  return { columns, rows };
}
