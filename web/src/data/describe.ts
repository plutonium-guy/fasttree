// Numbers behind the pictures of the data: how one column's values are spread, and how they go
// together with the column being predicted.
import type { Task } from '../types';
import type { Table } from './csv';
import { classLabelsOf, isMissing, parseNumber } from './detect';

export type Spread =
  /** Number column: counts in equal steps from `lo` to `hi`; values beyond land in the end steps. */
  | { kind: 'bins'; lo: number; hi: number; counts: number[] }
  /** Text column: the most common values, and how many rows hold any other value. */
  | { kind: 'values'; items: { label: string; n: number }[]; others: number };

export type Relation =
  /** Two number columns: a sample of rows. */
  | { kind: 'points'; x: number[]; y: number[] }
  /** Groups of the column (its values, or ranges of its numbers), each with the typical answer. */
  | { kind: 'groups'; measure: string; share: boolean; items: { label: string; value: number; n: number }[] };

export interface ColumnSummary {
  column: string;
  numeric: boolean;
  present: number;
  missing: number;
  spread: Spread;
  /** Against the column to predict; null when there is none, or it is this column. */
  relation: Relation | null;
}

const BINS = 20;
const TOP_VALUES = 12;
const GROUPS = 8;
const POINTS = 300;
/** A number column with fewer distinct values than this is shown value by value. */
const FEW_VALUES = 12;

function quantile(sorted: number[], q: number): number {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))]!;
}

const short = (v: number) => v.toLocaleString('en-US', { maximumSignificantDigits: 3 });

function topValues(cells: string[]): { items: { label: string; n: number }[]; others: number } {
  const counts = new Map<string, number>();
  for (const c of cells) if (!isMissing(c)) counts.set(c.trim(), (counts.get(c.trim()) ?? 0) + 1);
  const all = [...counts].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  const items = all.slice(0, TOP_VALUES).map(([label, n]) => ({ label, n }));
  return { items, others: all.slice(TOP_VALUES).reduce((s, e) => s + e[1], 0) };
}

/**
 * Describes `column` of `t`. With `target` (and its `task`), also how the column goes with it:
 * for a number target the typical value per group, for classes the share of one answer.
 */
export function describeColumn(t: Table, column: string, target: string | null, task: Task | null): ColumnSummary | null {
  const cells = t.columns[t.headers.indexOf(column)];
  if (!cells) return null;
  const numbers = cells.map(parseNumber);
  let present = 0;
  let readable = 0;
  const distinct = new Set<number>();
  cells.forEach((c, i) => {
    if (isMissing(c)) return;
    present++;
    if (!Number.isNaN(numbers[i]!)) {
      readable++;
      distinct.add(numbers[i]!);
    }
  });
  const numeric = present > 0 && readable >= 0.95 * present && distinct.size >= FEW_VALUES;
  const sorted = numbers.filter((v) => !Number.isNaN(v)).sort((a, b) => a - b);

  let spread: Spread;
  if (numeric) {
    // The outer 1% on each side would squash everything else: they are counted in the end steps.
    let lo = quantile(sorted, 0.01);
    let hi = quantile(sorted, 0.99);
    if (hi === lo) [lo, hi] = [sorted[0]!, sorted[sorted.length - 1]!];
    const counts = new Array<number>(BINS).fill(0);
    for (const v of sorted) counts[Math.min(BINS - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo || 1)) * BINS)))]!++;
    spread = { kind: 'bins', lo, hi, counts };
  } else {
    spread = { kind: 'values', ...topValues(cells) };
  }

  let relation: Relation | null = null;
  const answers = target !== null && target !== column ? t.columns[t.headers.indexOf(target)] : undefined;
  if (answers && task) {
    // What each row's answer counts as: the number itself, or 1 when it is the answer looked at.
    let measure: string;
    let score: (cell: string) => number;
    if (task === 'regression') {
      measure = `average ${target}`;
      score = parseNumber;
    } else {
      const labels = classLabelsOf(answers).labels;
      let focus = labels[1] ?? labels[0] ?? '';
      if (task === 'multiclass') focus = topValues(answers).items[0]?.label ?? focus;
      measure = `share of rows where ${target} is “${focus}”`;
      score = (cell) => (isMissing(cell) ? NaN : cell.trim() === focus ? 1 : 0);
    }
    const y = answers.map(score);
    if (numeric && task === 'regression') {
      const rows: number[] = [];
      for (let i = 0; i < cells.length; i++) if (!Number.isNaN(numbers[i]!) && !Number.isNaN(y[i]!)) rows.push(i);
      const step = Math.max(1, Math.ceil(rows.length / POINTS));
      const kept = rows.filter((_, i) => i % step === 0);
      relation = { kind: 'points', x: kept.map((i) => numbers[i]!), y: kept.map((i) => y[i]!) };
    } else {
      // Group rows: by the column's own values, or by ranges holding about the same number of rows.
      const edges: number[] = [];
      if (numeric) for (let g = 1; g < GROUPS; g++) edges.push(quantile(sorted, g / GROUPS));
      const cuts = [...new Set(edges)];
      const top = numeric ? [] : topValues(cells).items.map((x) => x.label);
      const sums = new Map<string, { sum: number; n: number; order: number }>();
      for (let i = 0; i < cells.length; i++) {
        if (Number.isNaN(y[i]!) || isMissing(cells[i]!)) continue;
        let label: string;
        let order: number;
        if (numeric) {
          const v = numbers[i]!;
          if (Number.isNaN(v)) continue;
          order = cuts.findIndex((c) => v < c);
          if (order < 0) order = cuts.length;
          const from = order === 0 ? sorted[0]! : cuts[order - 1]!;
          const to = order === cuts.length ? sorted[sorted.length - 1]! : cuts[order]!;
          label = `${short(from)} to ${short(to)}`;
        } else {
          label = cells[i]!.trim();
          order = top.indexOf(label);
          if (order < 0) continue;
        }
        const g = sums.get(label) ?? { sum: 0, n: 0, order };
        g.sum += y[i]!;
        g.n++;
        sums.set(label, g);
      }
      const items = [...sums].sort((a, b) => a[1].order - b[1].order).map(([label, g]) => ({ label, value: g.sum / g.n, n: g.n }));
      if (items.length > 0) relation = { kind: 'groups', measure, share: task !== 'regression', items };
    }
  }
  return { column, numeric, present, missing: cells.length - present, spread, relation };
}
