// The first look at a file, before anything is chosen: what is odd about it and what can be done
// with one click.
import type { Table } from './csv';
import { isMissing, type ColumnInfo } from './detect';
import { distinctRows, farOffRows, type Made, type Recipe, madeName } from './recipe';

export type Fix =
  | { do: 'dedupe' }
  | { do: 'outliers'; column: string }
  | { do: 'leaveOut'; column: string }
  | { do: 'make'; made: Made[] };

export interface DataCheck {
  kind: 'duplicates' | 'empty' | 'sparse' | 'counter' | 'dates' | 'outliers' | 'text';
  text: string;
  /** What the button says and does; absent where the page has already dealt with it. */
  fix?: { label: string; action: Fix };
  /** The page has already dealt with it, or the fix is in use. */
  done?: string;
}

const SPARSE_SHARE = 0.6;
const FREE_TEXT_LENGTH = 12;
const MOST = 8;
const n = (v: number): string => v.toLocaleString('en-US');
const list = (names: string[]): string => {
  const shown = names.slice(0, 4).map((x) => `“${x}”`).join(', ');
  return names.length > 4 ? `${shown} and ${names.length - 4} more` : shown;
};

/** Text that reads like a sentence, not a code: long, and made of several words. */
function isFreeText(cells: string[]): boolean {
  let length = 0;
  let words = 0;
  let count = 0;
  for (let r = 0; r < cells.length && count < 500; r++) {
    const c = (cells[r] ?? '').trim();
    if (isMissing(c)) continue;
    count++;
    length += c.length;
    words += c.split(/\s+/).length;
  }
  return count > 0 && length / count >= FREE_TEXT_LENGTH && words / count >= 2.5;
}

/** `removed`: what the recipe has already taken out of `t`. */
export function checkData(t: Table, columns: ColumnInfo[], recipe: Recipe, removed: { duplicates: number; outliers: number }): DataCheck[] {
  const out: DataCheck[] = [];
  if (removed.duplicates > 0) {
    out.push({ kind: 'duplicates', text: `${n(removed.duplicates)} ${removed.duplicates === 1 ? 'row was an exact copy' : 'rows were exact copies'} of another.`, done: 'Left out' });
  } else {
    const copies = t.rows - distinctRows(t).length;
    if (copies > 0) {
      out.push({
        kind: 'duplicates',
        text: `${n(copies)} ${copies === 1 ? 'row is an exact copy' : 'rows are exact copies'} of another. A copy can land in both the learning and the checking rows and flatter the score.`,
        fix: { label: 'Keep one of each', action: { do: 'dedupe' } },
      });
    }
  }
  const own = columns.filter((c) => c.derivedFrom === undefined);
  const empty = own.filter((c) => c.kind === 'skip' && c.distinct <= 1).map((c) => c.name);
  if (empty.length > 0) out.push({ kind: 'empty', text: `${list(empty)} ${empty.length === 1 ? 'is empty or holds' : 'are empty or hold'} one value only.`, done: 'Left out' });
  const counters = own.filter((c) => c.reason.startsWith('looks like a row number')).map((c) => c.name);
  if (counters.length > 0) out.push({ kind: 'counter', text: `${list(counters)} only ${counters.length === 1 ? 'numbers' : 'number'} the rows.`, done: 'Left out' });
  const dates = t.headers.filter((h) => t.reading?.dates[h] !== undefined);
  if (dates.length > 0) out.push({ kind: 'dates', text: `${list(dates)} ${dates.length === 1 ? 'holds' : 'hold'} dates.`, done: 'Used as year, month, day and weekday' });
  for (const c of own) {
    if (out.length >= MOST) break;
    if (c.kind !== 'skip' && c.missing > SPARSE_SHARE * t.rows) {
      out.push({
        kind: 'sparse', text: `“${c.name}” is empty in ${n(c.missing)} of ${n(t.rows)} rows.`,
        fix: { label: `Leave “${c.name}” out`, action: { do: 'leaveOut', column: c.name } },
      });
    }
  }
  for (const name of recipe.outliers) out.push({ kind: 'outliers', text: `Rows with a far-off “${name}”.`, done: 'Left out' });
  for (const c of own) {
    if (out.length >= MOST) break;
    if (c.kind !== 'numeric' || recipe.outliers.includes(c.name)) continue;
    const cells = t.columns[t.headers.indexOf(c.name)] ?? [];
    const far = farOffRows(cells);
    if (far.length === 0) continue;
    const examples = [...new Set(far.map((r) => (cells[r] ?? '').trim()))].slice(0, 3).join(', ');
    out.push({
      kind: 'outliers', text: `“${c.name}” has ${n(far.length)} ${far.length === 1 ? 'value' : 'values'} far from all the others: ${examples}.`,
      fix: { label: `Leave ${far.length === 1 ? 'that row' : 'those rows'} out`, action: { do: 'outliers', column: c.name } },
    });
  }
  const have = new Set(recipe.made.map((m) => m.name));
  for (const c of own) {
    if (out.length >= MOST) break;
    if (c.canBeNumber || c.kind !== 'skip' || t.reading?.dates[c.name] !== undefined || c.distinct <= 1) continue;
    const cells = t.columns[t.headers.indexOf(c.name)] ?? [];
    if (!isFreeText(cells)) continue;
    const made: Made[] = (['length', 'words'] as const).map((kind) => ({ kind, a: c.name, name: madeName({ kind, a: c.name }) }));
    if (made.every((m) => have.has(m.name))) {
      out.push({ kind: 'text', text: `“${c.name}” is free text.`, done: 'Its length and word count are used' });
    } else {
      out.push({ kind: 'text', text: `“${c.name}” is free text, which the model cannot read by itself.`, fix: { label: 'Use its length and word count', action: { do: 'make', made } } });
    }
  }
  return out;
}
