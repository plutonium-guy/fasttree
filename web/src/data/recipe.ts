// What is done to a file after it is read: rows left out (copies, far-off values) and columns made
// from others without a formula language. The made columns travel with the model, so that a later
// file gets them too; the rows left out concern only what is learned from.
import type { Table } from './csv';
import { isMissing, parseNumber } from './detect';

/** A column worked out from one or two others. */
export type Made =
  | { name: string; kind: 'ratio' | 'difference' | 'sum' | 'product'; a: string; b: string }
  | { name: string; kind: 'length' | 'words'; a: string }
  | { name: string; kind: 'contains'; a: string; text: string };
export type MadeKind = Made['kind'];

export interface Recipe {
  /** Keep one of each set of identical rows. */
  dedupe: boolean;
  /** Leave out the rows with a far-off value in these columns. */
  outliers: string[];
  made: Made[];
}
export const NO_RECIPE: Recipe = { dedupe: false, outliers: [], made: [] };
export const isPlain = (r: Recipe): boolean => !r.dedupe && r.outliers.length === 0 && r.made.length === 0;

export const MADE_WORDS: Record<MadeKind, string> = {
  ratio: 'one divided by another',
  difference: 'one minus another',
  sum: 'two added up',
  product: 'one times another',
  length: 'how long a text is',
  words: 'how many words a text has',
  contains: 'whether a text mentions a word',
};
export const takesTwo = (k: MadeKind): k is 'ratio' | 'difference' | 'sum' | 'product' => k === 'ratio' || k === 'difference' || k === 'sum' || k === 'product';

export function madeName(m: { kind: MadeKind; a: string; b?: string; text?: string }): string {
  switch (m.kind) {
    case 'ratio': return `${m.a} / ${m.b}`;
    case 'difference': return `${m.a} - ${m.b}`;
    case 'sum': return `${m.a} + ${m.b}`;
    case 'product': return `${m.a} × ${m.b}`;
    case 'length': return `${m.a} (length)`;
    case 'words': return `${m.a} (words)`;
    case 'contains': return `${m.a} mentions ${m.text}`;
  }
}

export const sourcesOf = (m: Made): string[] => ('b' in m ? [m.a, m.b] : [m.a]);

const text = (v: number): string => (Number.isFinite(v) ? String(Number(v.toPrecision(12))) : '');

/** One cell of a made column. An empty source, or a division by 0, gives an empty cell. */
export function madeCell(m: Made, a: string, b = ''): string {
  if (isMissing(a)) return '';
  switch (m.kind) {
    case 'length': return String([...a.trim()].length);
    case 'words': return String(a.trim().split(/\s+/).length);
    case 'contains': return a.toLowerCase().includes(m.text.trim().toLowerCase()) ? '1' : '0';
    default: {
      const x = parseNumber(a);
      const y = parseNumber(b);
      if (Number.isNaN(x) || Number.isNaN(y)) return '';
      if (m.kind === 'ratio') return y === 0 ? '' : text(x / y);
      return text(m.kind === 'difference' ? x - y : m.kind === 'sum' ? x + y : x * y);
    }
  }
}

/** Adds the made columns to a table, in place. One whose sources are missing, or whose name is taken, is left out. */
export function applyMade(t: Table, made: Made[] | undefined): void {
  for (const m of made ?? []) {
    const cols = sourcesOf(m).map((name) => t.columns[t.headers.indexOf(name)]);
    if (cols.some((c) => c === undefined) || t.headers.includes(m.name)) continue;
    const [a, b] = cols as string[][];
    t.headers.push(m.name);
    t.columns.push(a!.map((cell, r) => madeCell(m, cell, b?.[r] ?? '')));
    (t.made ??= []).push(m);
  }
}

/** The rows of `t` named in `keep`, in place. */
function keepRows(t: Table, keep: number[]): void {
  if (keep.length === t.rows) return;
  const of = (col: string[]): string[] => keep.map((r) => col[r] ?? '');
  t.columns = t.columns.map(of);
  if (t.raw) t.raw = Object.fromEntries(Object.entries(t.raw).map(([k, col]) => [k, of(col)]));
  const at = t.fileRow;
  t.fileRow = Uint32Array.from(keep, (r) => at?.[r] ?? r + 2);
  t.rows = keep.length;
}

/** The rows that are not a copy of an earlier one. */
export function distinctRows(t: Table): number[] {
  const seen = new Set<string>();
  const keep: number[] = [];
  for (let r = 0; r < t.rows; r++) {
    const key = JSON.stringify(t.columns.map((c) => (c[r] ?? '').trim()));
    if (seen.has(key)) continue;
    seen.add(key);
    keep.push(r);
  }
  return keep;
}

/** How far outside the middle half of the values, in widths of that half, a value must lie to be called far off. */
const FENCE = 6;
/** More far-off rows than this are how the column is, not a slip. */
const MOST_SHARE = 0.01;
const MIN_VALUES = 50;

/**
 * Rows whose value in `cells` lies far from all the others. A column that only holds positive
 * amounts is looked at by its powers of ten too, so that prices and populations, which always
 * have a few large ones, are not called wrong.
 */
export function farOffRows(cells: string[]): number[] {
  const rows: number[] = [];
  const values: number[] = [];
  cells.forEach((cell, r) => {
    const v = parseNumber(cell);
    if (Number.isNaN(v)) return;
    rows.push(r);
    values.push(v);
  });
  if (values.length < MIN_VALUES) return [];
  const outside = (list: number[]): ((v: number) => boolean) | null => {
    const s = [...list].sort((a, b) => a - b);
    const q = (p: number) => s[Math.round((s.length - 1) * p)]!;
    const width = q(0.75) - q(0.25);
    if (!(width > 0)) return null;
    const [lo, hi] = [q(0.25) - FENCE * width, q(0.75) + FENCE * width];
    return (v) => v < lo || v > hi;
  };
  const plain = outside(values);
  if (!plain) return [];
  const positive = values.every((v) => v > 0);
  const logs = positive ? outside(values.map(Math.log)) : null;
  const out = rows.filter((_, i) => plain(values[i]!) && (!positive || (logs !== null && logs(Math.log(values[i]!)))));
  return out.length <= Math.max(1, MOST_SHARE * values.length) ? out : [];
}

/** Leaves out the rows the recipe says, then adds its columns. Returns how many rows went. */
export function applyRecipe(t: Table, recipe: Recipe | undefined): { duplicates: number; outliers: number } {
  if (!recipe) return { duplicates: 0, outliers: 0 };
  const before = t.rows;
  if (recipe.dedupe) keepRows(t, distinctRows(t));
  const duplicates = before - t.rows;
  const gone = new Set<number>();
  for (const name of recipe.outliers) for (const r of farOffRows(t.columns[t.headers.indexOf(name)] ?? [])) gone.add(r);
  if (gone.size > 0) keepRows(t, Array.from({ length: t.rows }, (_, r) => r).filter((r) => !gone.has(r)));
  applyMade(t, recipe.made);
  return { duplicates, outliers: gone.size };
}
