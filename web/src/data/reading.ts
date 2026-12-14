// How a file's cells are read beyond plain text: numbers written with a decimal comma, and dates.
// Both are decided per column when a file is loaded. A model remembers the decisions made for its
// training file, so a later file is read the same way even when its own cells are ambiguous.
import { isMissing, numbersOf, parseNumber } from './detect';
import type { Table } from './csv';

export type DateOrder = 'ymd' | 'dmy' | 'mdy';

export interface Reading {
  /** Columns whose numbers use a comma for decimals (`3,5`, `1.234,5`). */
  decimalComma: string[];
  /** Date columns and the order of their parts. */
  dates: Record<string, DateOrder>;
}

export const DATE_PARTS = ['year', 'month', 'day', 'weekday'] as const;
export type DatePart = (typeof DATE_PARTS)[number];

/** The name of the column that holds one part of a date column. */
export function datePartName(column: string, part: DatePart): string {
  return `${column} (${part})`;
}

const SHARE = 0.95;

/** sign and currency, whole part (plain, or grouped by dots or spaces), decimals after a comma, percent. */
const COMMA_RE = /^([+-]?[$€£₹¥]?[+-]?)(\d{1,3}(?:[.   ]\d{3})+|\d+)(?:,(\d+))?(%?)$/;

/** `1.234,5` as `1234.5`; a cell that is not such a number is returned unchanged. */
export function fromDecimalComma(cell: string): string {
  const m = COMMA_RE.exec(cell.trim());
  if (!m) return cell;
  const [, prefix = '', whole = '', decimals, percent = ''] = m;
  return `${prefix}${whole.replace(/[.   ]/g, '')}${decimals === undefined ? '' : `.${decimals}`}${percent}`;
}

/** True when the column's cells are numbers that only read correctly with a decimal comma. */
export function usesDecimalComma(cells: string[]): boolean {
  let present = 0;
  let comma = 0;
  let withDecimals = 0;
  let plain = 0;
  // Most columns are plain numbers: say no from one cheap pass, before any pattern is matched.
  const nums = numbersOf(cells);
  for (let i = 0; i < cells.length; i++) {
    if (isMissing(cells[i]!)) continue;
    present++;
    if (nums[i]! === nums[i]!) plain++;
  }
  if (present === 0 || plain >= SHARE * present) return false;
  present = 0;
  plain = 0;
  for (const cell of cells) {
    if (isMissing(cell)) continue;
    present++;
    const m = COMMA_RE.exec(cell.trim());
    if (m) {
      comma++;
      if (m[3] !== undefined) withDecimals++;
    }
    if (!Number.isNaN(parseNumber(cell))) plain++;
  }
  return present > 0 && withDecimals > 0 && comma >= SHARE * present && plain < SHARE * present;
}

const YMD_RE = /^(\d{4})([-/.])(\d{1,2})\2(\d{1,2})(?:[T ].*)?$/;
const XXY_RE = /^(\d{1,2})([-/.])(\d{1,2})\2(\d{4})(?:[T ,].*)?$/;
const DATE_SHARE = 0.9;

/** The order of the date parts in a column, or null when it does not hold dates. */
export function dateOrderOf(cells: string[]): DateOrder | null {
  let present = 0;
  let ymd = 0;
  let xxy = 0;
  let firstOver12 = false;
  let secondOver12 = false;
  let slashes = 0;
  // Once more than a tenth of all cells are not dates, neither share can reach DATE_SHARE.
  const most = (1 - DATE_SHARE) * cells.length;
  let other = 0;
  for (const cell of cells) {
    if (isMissing(cell)) continue;
    present++;
    const s = cell.trim();
    if (YMD_RE.test(s)) {
      ymd++;
      continue;
    }
    const m = XXY_RE.exec(s);
    if (!m) {
      if (++other > most) return null;
      continue;
    }
    xxy++;
    if (Number(m[1]) > 12) firstOver12 = true;
    if (Number(m[3]) > 12) secondOver12 = true;
    if (m[2] === '/') slashes++;
  }
  if (present === 0) return null;
  if (ymd >= DATE_SHARE * present) return 'ymd';
  if (xxy < DATE_SHARE * present) return null;
  if (firstOver12 && !secondOver12) return 'dmy';
  if (secondOver12 && !firstOver12) return 'mdy';
  // Nothing in the column settles it: slashes are most often month first, dots and dashes day first.
  return slashes * 2 > xxy ? 'mdy' : 'dmy';
}

/** Year, month (1-12), day and weekday (Monday = 1 … Sunday = 7) of a date cell, or null. */
export function dateParts(cell: string, order: DateOrder): Record<DatePart, number> | null {
  const s = cell.trim();
  let y: number;
  let m: number;
  let d: number;
  if (order === 'ymd') {
    const r = YMD_RE.exec(s);
    if (!r) return null;
    [y, m, d] = [Number(r[1]), Number(r[3]), Number(r[4])];
  } else {
    const r = XXY_RE.exec(s);
    if (!r) return null;
    y = Number(r[4]);
    [d, m] = order === 'dmy' ? [Number(r[1]), Number(r[3])] : [Number(r[3]), Number(r[1])];
  }
  if (m < 1 || m > 12 || d < 1 || d > 31) return null;
  const date = new Date(Date.UTC(y, m - 1, d));
  if (date.getUTCMonth() !== m - 1) return null; // 31 February and the like
  return { year: y, month: m, day: d, weekday: ((date.getUTCDay() + 6) % 7) + 1 };
}

/**
 * Applies the readings to a freshly parsed table, in place. Decimal-comma columns are rewritten
 * with a decimal point (the text as written is kept in `raw`); every date column gains four
 * number columns. `hints` forces the reading of the columns it names; with `only`, no other
 * column gets a reading (a file read for a model is read exactly as the model's training file was).
 */
export function applyReading(t: Table, hints?: Partial<Reading>, only = false): void {
  const reading: Reading = { decimalComma: [], dates: {} };
  const raw: Record<string, string[]> = {};
  const derived: Record<string, string> = {};
  const count = t.headers.length;
  for (let c = 0; c < count; c++) {
    const name = t.headers[c]!;
    const cells = t.columns[c]!;
    const order = hints?.dates?.[name] ?? (only ? null : dateOrderOf(cells));
    if (order) {
      reading.dates[name] = order;
      const parts = cells.map((cell) => (isMissing(cell) ? null : dateParts(cell, order)));
      for (const part of DATE_PARTS) {
        const partName = datePartName(name, part);
        if (t.headers.includes(partName)) continue; // the file already has a column of that name
        t.headers.push(partName);
        t.columns.push(parts.map((p) => (p ? String(p[part]) : '')));
        derived[partName] = name;
      }
      continue;
    }
    if (hints?.decimalComma?.includes(name) || (!only && usesDecimalComma(cells))) {
      reading.decimalComma.push(name);
      raw[name] = cells;
      t.columns[c] = cells.map(fromDecimalComma);
    }
  }
  // A plain file keeps a plain table.
  if (reading.decimalComma.length > 0 || Object.keys(reading.dates).length > 0) t.reading = reading;
  if (Object.keys(raw).length > 0) t.raw = raw;
  if (Object.keys(derived).length > 0) t.derived = derived;
}

/** The cells of a column as they were written in the file. */
export function writtenCells(t: Table, c: number): string[] {
  const name = t.headers[c];
  return (name !== undefined ? t.raw?.[name] : undefined) ?? t.columns[c] ?? [];
}

/** Indexes of the columns that were in the file (not made from a date or by the person). */
export function fileColumns(t: Table): number[] {
  const out: number[] = [];
  const made = new Set((t.made ?? []).map((m) => m.name));
  t.headers.forEach((h, i) => {
    if (t.derived?.[h] === undefined && !made.has(h)) out.push(i);
  });
  return out;
}
