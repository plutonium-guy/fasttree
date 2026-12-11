// The finished model's answers for the rows set aside, compared between groups of those rows
// (by any column of the file): does it miss more, or say yes more, for some than for others?
import type { Task } from '../types';
import { isMissing, parseNumber } from './detect';

export interface GroupRow {
  group: string;
  rows: number;
  /** Two answers: the share given the second answer; of the true second answers, the share caught; of the true first answers, the share wrongly called second. */
  given?: number;
  caught?: number | null;
  falseAlarms?: number | null;
  /** Classes: the share answered right. */
  right?: number;
  /** A number: the mean miss, and the mean of (given minus true): above zero means it tends to say too much. */
  mae?: number;
  bias?: number;
}

export interface GroupSummary {
  column: string;
  task: Task;
  /** Rows compared, and rows in groups too small or too many to list. */
  rows: number;
  unlisted: number;
  /** Two answers: the second answer. */
  second?: string;
  groups: GroupRow[];
}

const MAX_GROUPS = 8;
/** A column with more values than this, all numbers, is cut into four bands instead. */
const MANY = 12;
export const GROUP_MIN_ROWS = 10;

function bands(cells: string[]): string[] | null {
  const values: number[] = [];
  const distinct = new Set<string>();
  for (const c of cells) {
    if (isMissing(c)) continue;
    const v = parseNumber(c);
    if (Number.isNaN(v)) return null;
    values.push(v);
    distinct.add(c.trim());
  }
  if (distinct.size <= MANY || values.length === 0) return null;
  values.sort((a, b) => a - b);
  const cut = [0.25, 0.5, 0.75].map((q) => values[Math.floor(q * (values.length - 1))]!);
  const edges = [...new Set(cut)];
  const show = (v: number) => v.toLocaleString('en-US', { maximumSignificantDigits: 4 });
  return cells.map((c) => {
    if (isMissing(c)) return '(empty)';
    const v = parseNumber(c);
    const i = edges.findIndex((e) => v <= e);
    if (i === 0) return `up to ${show(edges[0]!)}`;
    if (i < 0) return `above ${show(edges[edges.length - 1]!)}`;
    return `${show(edges[i - 1]!)} to ${show(edges[i]!)}`;
  });
}

/**
 * `cells`: the column's cell per compared row. `pred`: rows * numOutputs, as the model gives
 * them (two answers: the chance of the second). `threshold`: the chance from which the second
 * answer is given.
 */
export function compareGroups(
  column: string, cells: string[], y: Float32Array, pred: Float64Array, task: Task, numOutputs: number, threshold: number, second: string | null,
): GroupSummary {
  const names = bands(cells) ?? cells.map((c) => (isMissing(c) ? '(empty)' : c.trim()));
  const by = new Map<string, number[]>();
  names.forEach((g, r) => {
    let list = by.get(g);
    if (!list) by.set(g, (list = []));
    list.push(r);
  });
  const listed = [...by.entries()].filter(([, rows]) => rows.length >= GROUP_MIN_ROWS).sort((a, b) => b[1].length - a[1].length).slice(0, MAX_GROUPS);
  const groups = listed.map(([group, rows]): GroupRow => {
    const n = rows.length;
    if (task === 'regression') {
      let off = 0, bias = 0;
      for (const r of rows) {
        off += Math.abs(pred[r]! - y[r]!);
        bias += pred[r]! - y[r]!;
      }
      return { group, rows: n, mae: off / n, bias: bias / n };
    }
    if (task === 'binary') {
      let given = 0, pos = 0, tp = 0, fp = 0;
      for (const r of rows) {
        const said = pred[r]! >= threshold;
        if (said) given++;
        if (y[r] === 1) {
          pos++;
          if (said) tp++;
        } else if (said) fp++;
      }
      return { group, rows: n, given: given / n, caught: pos > 0 ? tp / pos : null, falseAlarms: n - pos > 0 ? fp / (n - pos) : null, right: (tp + (n - pos - fp)) / n };
    }
    let right = 0;
    for (const r of rows) {
      let best = 0;
      for (let k = 1; k < numOutputs; k++) if (pred[r * numOutputs + k]! > pred[r * numOutputs + best]!) best = k;
      if (best === Math.round(y[r]!)) right++;
    }
    return { group, rows: n, right: right / n };
  });
  let shown = 0;
  for (const g of groups) shown += g.rows;
  return { column, task, rows: cells.length, unlisted: cells.length - shown, ...(second !== null ? { second } : {}), groups };
}
