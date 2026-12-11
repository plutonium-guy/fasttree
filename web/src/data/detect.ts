import type { Table } from './csv';
import type { Task } from '../types';
import { dateOrderOf } from './reading';
export type { Task } from '../types';

export type ColumnKind = 'numeric' | 'categorical' | 'skip';
export interface ColumnInfo {
  name: string;
  kind: ColumnKind;
  reason: string;
  distinct: number;
  missing: number;
  /** At least 95% of the non-missing cells read as numbers, so the column may be used as one. */
  canBeNumber: boolean;
  /** Set on a column made from a date column: that column's name. */
  derivedFrom?: string;
  /** The column's numbers are written with a decimal comma. */
  decimalComma?: boolean;
}

const MISSING = new Set(['', 'na', 'n/a', 'nan', 'null', 'none']);

export function isMissing(cell: string): boolean {
  return MISSING.has(cell.trim().toLowerCase());
}

/**
 * sign, currency sign, sign (at most one of the two signs), then either well-formed thousands groups
 * (`12,345.6`) or a plain number with an optional exponent, then an optional `%`.
 */
const NUM_RE = /^([+-]?)([$€£₹¥]?)([+-]?)(?:([1-9]\d{0,2}(?:,\d{3})+(?:\.\d*)?)|((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))(%?)$/;

/**
 * Reads a cell as a number, or NaN. Accepts a leading currency sign ($ € £ ₹ ¥, before or after
 * the sign), a trailing `%` (the value is kept as written: `45%` is 45), and comma thousands
 * groups. A decimal comma (`3,5`) is not supported.
 */
export function parseNumber(cell: string): number {
  if (isMissing(cell)) return NaN;
  const m = NUM_RE.exec(cell.trim());
  if (!m) return NaN;
  const [, sign1 = '', currency = '', sign2 = '', grouped, plain, percent = ''] = m;
  if (sign1 && sign2) return NaN;
  if (currency && percent) return NaN;
  const body = grouped !== undefined ? grouped.replace(/,/g, '') : (plain ?? '');
  const v = Number((sign1 || sign2) + body);
  return Number.isFinite(v) ? v : NaN;
}

interface NumericProfile {
  numeric: number;
  whole: boolean;
  /** distinct numeric value -> first-seen trimmed raw text */
  texts: Map<number, string>;
}

function profileNumeric(present: string[]): NumericProfile {
  let numeric = 0;
  let whole = true;
  const texts = new Map<number, string>();
  for (const s of present) {
    const v = parseNumber(s);
    if (Number.isNaN(v)) continue;
    numeric++;
    if (!texts.has(v)) texts.set(v, s);
    if (!Number.isInteger(v)) whole = false;
  }
  return { numeric, whole, texts };
}

/** Share of non-missing cells that must read as numbers for a column to count as numeric. */
const NUMERIC_SHARE = 0.95;

export function detectColumns(t: Table): ColumnInfo[] {
  return t.headers.map((name, c) => {
    const cells = t.columns[c] ?? [];
    const present: string[] = [];
    for (const cell of cells) if (!isMissing(cell)) present.push(cell.trim());
    const missing = cells.length - present.length;
    const distinctText = new Set(present).size;
    const profile = profileNumeric(present);
    const canBeNumber = present.length > 0 && profile.numeric >= NUMERIC_SHARE * present.length;
    const mk = (kind: ColumnKind, reason: string, distinct = distinctText): ColumnInfo => ({
      name, kind, reason, distinct, missing, canBeNumber,
      ...(t.raw?.[name] !== undefined ? { decimalComma: true } : {}),
    });

    const source = t.derived?.[name];
    if (source !== undefined) {
      const part: ColumnInfo = { ...mk('numeric', `taken from the date in “${source}”`), derivedFrom: source };
      return distinctText <= 1 ? { ...part, kind: 'skip', reason: 'constant: every date has the same value here' } : part;
    }
    if (t.reading ? t.reading.dates[name] !== undefined : dateOrderOf(cells) !== null) {
      return mk('skip', 'date: used through its year, month, day and weekday instead');
    }

    if (distinctText <= 1) return mk('skip', 'constant: it has a single value, so it cannot help predict anything');

    const { whole, texts } = profile;
    if (canBeNumber) {
      if (whole && texts.size <= 10) return mk('categorical', 'whole numbers with few distinct values are treated as categories');
      return mk('numeric', 'numbers');
    }

    if (distinctText > 0.5 * present.length && distinctText > 50) {
      return mk('skip', 'looks like an ID or free text: almost every row has a different value');
    }
    if (distinctText > 255) return mk('skip', 'too many categories (more than 255 distinct values)');
    return mk('categorical', 'text with a limited set of values');
  });
}

export type TaskDetection =
  | { ok: true; task: Task; alternatives: Task[]; classLabels: string[] }
  | { ok: false; error: string };

/**
 * Class labels for a target column. Numeric targets (>=95% of non-missing cells
 * parse as numbers): first-seen trimmed text per distinct value, ordered numerically.
 * Otherwise: sorted distinct trimmed non-missing text.
 */
export function classLabelsOf(targetCells: string[]): { labels: string[]; numeric: boolean } {
  const present: string[] = [];
  for (const cell of targetCells) if (!isMissing(cell)) present.push(cell.trim());
  const { numeric, texts } = profileNumeric(present);
  if (present.length > 0 && numeric >= NUMERIC_SHARE * present.length) {
    const labels = [...texts.entries()]
      .sort((x, y) => x[0] - y[0] || (x[1] < y[1] ? -1 : 1))
      .map(([, t]) => t);
    return { labels, numeric: true };
  }
  return { labels: [...new Set(present)].sort(), numeric: false };
}

export function detectTask(targetCells: string[]): TaskDetection {
  const present: string[] = [];
  for (const cell of targetCells) if (!isMissing(cell)) present.push(cell.trim());
  if (present.length === 0) return { ok: false, error: 'The target column has no values.' };
  const labels = [...new Set(present)].sort();
  if (labels.length === 1) {
    return { ok: false, error: 'The target column has only one distinct value, so there is nothing to predict.' };
  }

  const { numeric, whole, texts } = profileNumeric(present);
  if (numeric >= NUMERIC_SHARE * present.length) {
    if (texts.size < 2) {
      return { ok: false, error: 'The target column has only one distinct numeric value, so there is nothing to predict.' };
    }
    if (whole && texts.size <= 10) {
      const classLabels = classLabelsOf(targetCells).labels;
      return {
        ok: true,
        task: texts.size === 2 ? 'binary' : 'multiclass',
        alternatives: ['regression'],
        classLabels,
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
