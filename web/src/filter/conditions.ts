// Turns the filter the person built into a SQL condition. Pure: no DuckDB here, so the page can
// import it without loading the database.

export type Op = 'eq' | 'ne' | 'gt' | 'ge' | 'lt' | 'le' | 'contains' | 'notContains' | 'empty' | 'notEmpty';

export interface Condition {
  column: string;
  op: Op;
  value: string;
}

export interface FilterColumn {
  name: string;
  /** The column is compared as a number; otherwise as text. */
  numeric: boolean;
  /** Its numbers are written with a decimal comma (`1.234,5`). */
  decimalComma?: boolean;
}

export type Joiner = 'all' | 'any';

export const NUMBER_OPS: Op[] = ['eq', 'ne', 'gt', 'ge', 'lt', 'le', 'empty', 'notEmpty'];
export const TEXT_OPS: Op[] = ['eq', 'ne', 'contains', 'notContains', 'empty', 'notEmpty'];

export const OP_LABELS: Record<Op, { number: string; text: string }> = {
  eq: { number: 'is exactly', text: 'is' },
  ne: { number: 'is not', text: 'is not' },
  gt: { number: 'is more than', text: 'is more than' },
  ge: { number: 'is at least', text: 'is at least' },
  lt: { number: 'is less than', text: 'is less than' },
  le: { number: 'is at most', text: 'is at most' },
  contains: { number: 'contains', text: 'contains' },
  notContains: { number: 'does not contain', text: 'does not contain' },
  empty: { number: 'is empty', text: 'is empty' },
  notEmpty: { number: 'is not empty', text: 'is not empty' },
};

export function needsValue(op: Op): boolean {
  return op !== 'empty' && op !== 'notEmpty';
}

export function opsFor(column: FilterColumn): Op[] {
  return column.numeric ? NUMBER_OPS : TEXT_OPS;
}

/** A column name as a SQL identifier. */
export function ident(name: string): string {
  return `"${name.replace(/"/g, '""')}"`;
}

/** Text as a SQL string. */
export function literal(text: string): string {
  return `'${text.replace(/'/g, "''")}'`;
}

/** Cells that count as empty, the same ones training treats as missing. */
const EMPTY_WORDS = ['', 'na', 'n/a', 'nan', 'null', 'none'];
const EMPTY_LIST = EMPTY_WORDS.map(literal).join(', ');

/** How a text column of the raw table is read as a number: currency signs, grouping commas and % dropped. */
export function numberExpr(name: string, decimalComma = false): string {
  if (decimalComma) {
    // Dots and spaces group thousands here; the comma is the decimal point.
    return `TRY_CAST(replace(regexp_replace(${ident(name)}, '[$€£₹¥.%\\s]', '', 'g'), ',', '.') AS DOUBLE)`;
  }
  return `TRY_CAST(regexp_replace(${ident(name)}, '[$€£₹¥,%\\s]', '', 'g') AS DOUBLE)`;
}

/** The number the person typed, or null when it is not one. Accepts the same decorations as the data. */
export function typedNumber(value: string, decimalComma = false): number | null {
  // In a decimal-comma column the person types numbers the way the column writes them.
  const cleaned = decimalComma ? value.replace(/[$€£₹¥.%\s]/g, '').replace(',', '.') : value.replace(/[$€£₹¥,%\s]/g, '');
  if (cleaned === '') return null;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

const COMPARE: Partial<Record<Op, string>> = { eq: '=', gt: '>', ge: '>=', lt: '<', le: '<=' };

/**
 * One condition as SQL over the typed view (number columns are DOUBLE, the rest text),
 * or null while it is incomplete: no such column, an operator the column does not have,
 * or a missing or unreadable value.
 */
export function conditionSql(c: Condition, columns: FilterColumn[]): string | null {
  const column = columns.find((x) => x.name === c.column);
  if (!column || !opsFor(column).includes(c.op)) return null;
  const id = ident(column.name);

  if (column.numeric) {
    if (c.op === 'empty') return `${id} IS NULL`;
    if (c.op === 'notEmpty') return `${id} IS NOT NULL`;
    const n = typedNumber(c.value, column.decimalComma === true);
    if (n === null) return null;
    if (c.op === 'ne') return `(${id} IS NULL OR ${id} <> ${n})`;
    const cmp = COMPARE[c.op];
    return cmp ? `${id} ${cmp} ${n}` : null;
  }

  const cell = `lower(trim(${id}))`;
  if (c.op === 'empty') return `(${id} IS NULL OR ${cell} IN (${EMPTY_LIST}))`;
  if (c.op === 'notEmpty') return `(${id} IS NOT NULL AND ${cell} NOT IN (${EMPTY_LIST}))`;
  const value = c.value.trim();
  if (value === '') return null;
  const v = literal(value.toLowerCase());
  switch (c.op) {
    case 'eq':
      return `${cell} = ${v}`;
    case 'ne':
      return `(${id} IS NULL OR ${cell} <> ${v})`;
    case 'contains':
      return `contains(${cell}, ${v})`;
    case 'notContains':
      return `(${id} IS NULL OR NOT contains(${cell}, ${v}))`;
    default:
      return null;
  }
}

/** All complete conditions joined; null when there is none. Incomplete ones are left out. */
export function whereSql(conditions: Condition[], columns: FilterColumn[], joiner: Joiner): string | null {
  const parts = conditions.flatMap((c) => conditionSql(c, columns) ?? []);
  if (parts.length === 0) return null;
  return parts.join(joiner === 'all' ? ' AND ' : ' OR ');
}

/** The filter in plain words, for the page. */
export function describeConditions(conditions: Condition[], columns: FilterColumn[], joiner: Joiner): string {
  const parts = conditions.flatMap((c) => {
    if (conditionSql(c, columns) === null) return [];
    const column = columns.find((x) => x.name === c.column);
    const label = OP_LABELS[c.op][column?.numeric ? 'number' : 'text'];
    return [needsValue(c.op) ? `${c.column} ${label} ${c.value.trim()}` : `${c.column} ${label}`];
  });
  return parts.join(joiner === 'all' ? ' and ' : ' or ');
}

/** One CSV line for the header row. */
export function csvHeaderLine(headers: string[]): string {
  return headers.map((h) => (/[",\r\n]/.test(h) || h !== h.trim() ? `"${h.replace(/"/g, '""')}"` : h)).join(',') + '\n';
}
