import type { Table } from './csv';

export type ColumnKind = 'numeric' | 'categorical' | 'skip';
export interface ColumnInfo {
  name: string;
  kind: ColumnKind;
  reason: string;
  distinct: number;
  missing: number;
}

const MISSING = new Set(['', 'na', 'n/a', 'nan', 'null', 'none']);

export function isMissing(cell: string): boolean {
  return MISSING.has(cell.trim().toLowerCase());
}

const NUM_RE = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

export function parseNumber(cell: string): number {
  if (isMissing(cell)) return NaN;
  const s = cell.trim();
  if (!NUM_RE.test(s)) return NaN;
  const v = Number(s);
  return Number.isFinite(v) ? v : NaN;
}

const DATE_RE = /^\d{4}-\d{2}-\d{2}([T ].*)?$/;

export function detectColumns(t: Table): ColumnInfo[] {
  return t.headers.map((name, c) => {
    const cells = t.columns[c] ?? [];
    const present: string[] = [];
    for (const cell of cells) if (!isMissing(cell)) present.push(cell.trim());
    const missing = cells.length - present.length;
    const distinctText = new Set(present).size;
    const mk = (kind: ColumnKind, reason: string, distinct = distinctText): ColumnInfo => ({
      name, kind, reason, distinct, missing,
    });

    if (distinctText <= 1) return mk('skip', 'constant: it has a single value, so it cannot help predict anything');

    let dates = 0;
    for (const s of present) if (DATE_RE.test(s)) dates++;
    if (dates >= 0.9 * present.length) return mk('skip', 'date: dates are not used as features');

    let numeric = 0;
    let whole = true;
    const nums = new Set<number>();
    for (const s of present) {
      const v = parseNumber(s);
      if (!Number.isNaN(v)) {
        numeric++;
        nums.add(v);
        if (!Number.isInteger(v)) whole = false;
      }
    }
    if (numeric >= 0.95 * present.length) {
      if (whole && nums.size <= 10) return mk('categorical', 'whole numbers with few distinct values are treated as categories');
      return mk('numeric', 'numbers');
    }

    if (distinctText > 0.5 * present.length && distinctText > 50) {
      return mk('skip', 'looks like an ID or free text: almost every row has a different value');
    }
    if (distinctText > 255) return mk('skip', 'too many categories (more than 255 distinct values)');
    return mk('categorical', 'text with a limited set of values');
  });
}

export type Task = 'regression' | 'binary' | 'multiclass';
export type TaskDetection =
  | { ok: true; task: Task; alternatives: Task[]; classLabels: string[] }
  | { ok: false; error: string };

export function detectTask(targetCells: string[]): TaskDetection {
  const present: string[] = [];
  for (const cell of targetCells) if (!isMissing(cell)) present.push(cell.trim());
  if (present.length === 0) return { ok: false, error: 'The target column has no values.' };
  const labels = [...new Set(present)].sort();
  if (labels.length === 1) {
    return { ok: false, error: 'The target column has only one distinct value, so there is nothing to predict.' };
  }

  let numeric = 0;
  let whole = true;
  const nums = new Set<number>();
  for (const s of present) {
    const v = parseNumber(s);
    if (!Number.isNaN(v)) {
      numeric++;
      nums.add(v);
      if (!Number.isInteger(v)) whole = false;
    }
  }
  if (numeric >= 0.95 * present.length) {
    if (whole && nums.size <= 10) {
      const sorted = [...nums].sort((a, b) => a - b).map(String);
      return {
        ok: true,
        task: nums.size === 2 ? 'binary' : 'multiclass',
        alternatives: ['regression'],
        classLabels: sorted,
      };
    }
    return { ok: true, task: 'regression', alternatives: [], classLabels: [] };
  }

  if (labels.length > 50) {
    return {
      ok: false,
      error: `The target column has ${labels.length} distinct text values. It looks like an ID or free text, which cannot be predicted.`,
    };
  }
  return {
    ok: true,
    task: labels.length === 2 ? 'binary' : 'multiclass',
    alternatives: [],
    classLabels: labels,
  };
}

export function sizeWarning(rows: number, bytes: number): string | null {
  if (rows > 500_000) return `This file has ${rows.toLocaleString('en-US')} rows. Training may be slow or run out of memory in the browser.`;
  if (bytes > 200 * 1024 * 1024) return `This file is ${(bytes / 1024 / 1024).toFixed(0)} MB. Training may be slow or run out of memory in the browser.`;
  return null;
}
