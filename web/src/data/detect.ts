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
  /** Worked out from other columns, not in the file. */
  made?: boolean;
  /** The column's numbers are written with a decimal comma. */
  decimalComma?: boolean;
}

const MISSING = new Set(['', 'na', 'n/a', 'nan', 'null', 'none']);

export function isMissing(cell: string): boolean {
  // Quick answers for the usual cells, the same as the full test below: no missing word starts
  // with a digit or is longer than 4 letters once the spaces around it are gone.
  const n = cell.length;
  if (n > 0) {
    const first = cell.charCodeAt(0);
    if (first >= 48 && first <= 57) return false;
    const last = cell.charCodeAt(n - 1);
    if (n > 4 && first > 32 && first < 127 && last > 32 && last < 127) return false;
  }
  return MISSING.has(cell.trim().toLowerCase());
}

/**
 * The value of a cell written as a plain decimal (`12`, `-3.5`, `.25`, `7.`), or undefined when it
 * holds anything else. Such a cell reads the same by `Number` as by the full rules of `parseNumber`.
 */
function plainDecimal(cell: string): number | undefined {
  const n = cell.length;
  let i = 0;
  const c0 = cell.charCodeAt(0);
  if (c0 === 43 || c0 === 45) i = 1; // + or -
  let digits = 0;
  let dots = 0;
  for (; i < n; i++) {
    const c = cell.charCodeAt(i);
    if (c >= 48 && c <= 57) digits++;
    else if (c === 46 && dots === 0) dots++;
    else return undefined;
  }
  if (digits === 0) return undefined;
  const v = Number(cell);
  return Number.isFinite(v) ? v : NaN;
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
  const quick = plainDecimal(cell);
  if (quick !== undefined) return quick;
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

const numberCache = new WeakMap<string[], Float64Array>();
/**
 * Every cell of a column read by `parseNumber` (NaN where it is missing or not a number). Read once
 * per column and kept while the column lives, so detection, encoding and the typical value share it.
 * Columns are never changed after they are read, so the answer cannot go stale.
 */
export function numbersOf(cells: string[]): Float64Array {
  let out = numberCache.get(cells);
  if (!out) {
    out = new Float64Array(cells.length);
    for (let i = 0; i < cells.length; i++) out[i] = parseNumber(cells[i]!);
    numberCache.set(cells, out);
  }
  return out;
}

/** Same as `profileNumeric` over a whole column; the distinct values are only listed when every number is whole (the only case that uses them). */
function profileColumn(cells: string[]): NumericProfile {
  const nums = numbersOf(cells);
  let numeric = 0;
  let whole = true;
  for (let i = 0; i < nums.length; i++) {
    const v = nums[i]!;
    if (v !== v) continue;
    numeric++;
    if (whole && !Number.isInteger(v)) whole = false;
  }
  const texts = new Map<number, string>();
  if (whole) {
    for (let i = 0; i < nums.length; i++) {
      const v = nums[i]!;
      if (v === v && !texts.has(v)) texts.set(v, cells[i]!.trim());
    }
  }
  return { numeric, whole, texts };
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

/** Fewer rows than this say too little to call a column a row number. */
const COUNTER_ROWS = 20;
const ID_NAME = /(^|[\s_-])(id|index|uuid|row)$|^unnamed: 0$/i;
const CAMEL_ID = /[a-z]I[dD]$/;

/**
 * Whole numbers that only tell rows apart: counted up from 0 or 1 in file order, or a different
 * one on every row under a name such as "Id". In a file sorted by the answer such a number gives
 * the answer away, and on new rows it means nothing.
 */
function isRowNumber(name: string, present: string[], whole: boolean, distinct: number, missing: number): boolean {
  if (!whole || missing > 0 || present.length < COUNTER_ROWS || distinct !== present.length) return false;
  if (ID_NAME.test(name.trim()) || CAMEL_ID.test(name.trim())) return true;
  const first = parseNumber(present[0]!);
  return (first === 0 || first === 1) && present.every((s, i) => parseNumber(s) === first + i);
}

export function detectColumns(t: Table): ColumnInfo[] {
  const made = new Set((t.made ?? []).map((m) => m.name));
  return t.headers.map((name, c) => {
    const cells = t.columns[c] ?? [];
    const present: string[] = [];
    for (const cell of cells) if (!isMissing(cell)) present.push(cell.trim());
    const missing = cells.length - present.length;
    const distinctText = new Set(present).size;
    const profile = profileColumn(cells);
    const canBeNumber = present.length > 0 && profile.numeric >= NUMERIC_SHARE * present.length;
    const mk = (kind: ColumnKind, reason: string, distinct = distinctText): ColumnInfo => ({
      name, kind, reason, distinct, missing, canBeNumber,
      ...(t.raw?.[name] !== undefined ? { decimalComma: true } : {}),
      ...(made.has(name) ? { made: true } : {}),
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
      if (made.has(name)) return mk('numeric', 'worked out from other columns');
      if (whole && texts.size <= 10) return mk('categorical', 'whole numbers with few distinct values are treated as categories');
      if (isRowNumber(name, present, whole, texts.size, missing)) return mk('skip', 'looks like a row number or ID: it tells rows apart but means nothing on new ones');
      return mk('numeric', 'numbers');
    }

    if (distinctText > 0.5 * present.length && distinctText > 50) {
      return mk('skip', 'looks like an ID or free text: almost every row has a different value');
    }
    if (distinctText > 255) return mk('skip', 'too many categories (more than 255 distinct values)');
    return mk('categorical', 'text with a limited set of values');
  });
}

/** What was counted in the column to predict, and the rule that decided how to predict it. */
export interface TargetFacts {
  /** Cells that are not empty. */
  filled: number;
  empty: number;
  /** Different values among them (as numbers when the column is one). */
  distinct: number;
  /** Filled cells that read as a number. */
  numbers: number;
  /** Every number is a whole number. */
  whole: boolean;
  /** The rule that applied, as a sentence. */
  rule: string;
}

/** Most different values a column may have to be predicted as categories. */
export const MAX_CLASSES = 50;
/** Whole numbers with at most this many different values are taken as categories. */
export const FEW_VALUES = 10;

export type TaskDetection =
  /** `multi`: set when cells hold several labels each; the labels and what separates them. */
  | { ok: true; task: Task; alternatives: Task[]; classLabels: string[]; multi?: { separator: string; labels: string[] }; /** Absent in a session saved by an earlier version. */ facts?: TargetFacts }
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
  const isNumber = numeric >= NUMERIC_SHARE * present.length;
  const facts = (rule: string): TargetFacts => ({
    filled: present.length, empty: targetCells.length - present.length, distinct: isNumber ? texts.size : labels.length, numbers: numeric, whole: isNumber && whole, rule,
  });
  if (isNumber) {
    if (texts.size < 2) {
      return { ok: false, error: 'The target column has only one distinct numeric value, so there is nothing to predict.' };
    }
    const classes: Task = texts.size === 2 ? 'binary' : 'multiclass';
    if (whole && texts.size <= FEW_VALUES) {
      const classLabels = classLabelsOf(targetCells).labels;
      return {
        ok: true,
        task: classes,
        alternatives: ['regression'],
        classLabels,
        facts: facts(`Whole numbers with ${FEW_VALUES} or fewer different values are usually codes or grades, so each value is taken as a category.`),
      };
    }
    // A number by default; with few enough different values the person may still ask for categories.
    if (texts.size <= MAX_CLASSES) {
      return {
        ok: true, task: 'regression', alternatives: [classes], classLabels: classLabelsOf(targetCells).labels,
        facts: facts(whole ? `Whole numbers with more than ${FEW_VALUES} different values are taken as amounts, so the model predicts a number.` : 'Numbers with decimals are amounts, so the model predicts a number.'),
      };
    }
    return { ok: true, task: 'regression', alternatives: [], classLabels: [], facts: facts('Numbers with many different values are amounts, so the model predicts a number.') };
  }

  const multi = severalLabels(present);
  if (multi) {
    return {
      ok: true, task: 'multilabel', alternatives: labels.length <= MAX_CLASSES ? ['multiclass'] : [], classLabels: labels, multi,
      facts: facts(`Many cells hold several values separated by “${multi.separator}”, so each value is taken as a label a row can have or not.`),
    };
  }
  if (labels.length > MAX_CLASSES) {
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
    facts: facts(labels.length === 2 ? 'Text with two different values: the model picks one of the two.' : `Text with ${labels.length} different values: each is a category and the model picks one.`),
  };
}

/** Characters that may separate several labels in one cell, most telling first. */
const SEPARATORS = [';', '|', ','];
/** Share of filled cells that must hold more than one label. */
const SEVERAL_SHARE = 0.05;
export const MAX_LABELS = 30;

/** Splits a cell into its labels: trimmed, empty ones dropped, each once. */
export function labelsOfCell(cell: string, separator: string): string[] {
  if (isMissing(cell)) return [];
  const out: string[] = [];
  for (const part of cell.split(separator)) {
    const label = part.trim();
    if (label !== '' && !out.includes(label)) out.push(label);
  }
  return out;
}

/**
 * Whether a text column holds several labels per cell ("red;round"), and if so how they are
 * separated and which labels there are (sorted). Needs enough cells with more than one label,
 * between 2 and MAX_LABELS labels, and fewer labels than distinct cells.
 */
export function severalLabels(present: string[]): { separator: string; labels: string[] } | null {
  for (const separator of SEPARATORS) {
    let several = 0;
    const labels = new Set<string>();
    for (const cell of present) {
      const parts = labelsOfCell(cell, separator);
      if (parts.length > 1) several++;
      for (const p of parts) labels.add(p);
      if (labels.size > MAX_LABELS) break;
    }
    if (labels.size < 2 || labels.size > MAX_LABELS) continue;
    if (several < SEVERAL_SHARE * present.length || several < 2) continue;
    if (labels.size >= new Set(present).size) continue;
    return { separator, labels: [...labels].sort() };
  }
  return null;
}

/** Fewest rows a label must have, and must lack, to be learned and checked. */
export const MIN_LABEL_ROWS = 5;

/** Splits a labels column's labels into those with enough rows to learn (and enough without), and the rest. */
export function usableLabels(cells: string[], separator: string, labels: string[]): { kept: string[]; left: string[] } {
  const counts = new Map<string, number>(labels.map((l) => [l, 0]));
  for (const cell of cells) for (const l of labelsOfCell(cell, separator)) if (counts.has(l)) counts.set(l, counts.get(l)! + 1);
  const ok = (l: string) => Math.min(counts.get(l)!, cells.length - counts.get(l)!) >= MIN_LABEL_ROWS;
  return { kept: labels.filter(ok), left: labels.filter((l) => !ok(l)) };
}

export function sizeWarning(rows: number, bytes: number): string | null {
  if (rows > 500_000) return `This file has ${rows.toLocaleString('en-US')} rows. Training may be slow or run out of memory in the browser.`;
  if (bytes > 200 * 1024 * 1024) return `This file is ${(bytes / 1024 / 1024).toFixed(0)} MB. Training may be slow or run out of memory in the browser.`;
  return null;
}
