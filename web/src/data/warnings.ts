// Things about the data worth a second look before training. None of them stops training:
// each is a short note the person can act on or ignore.
import type { Table } from './csv';
import { isMissing, labelsOfCell, parseNumber, usableLabels, type ColumnInfo, type TaskDetection } from './detect';

export interface DataWarning {
  kind: 'leak' | 'fewRows' | 'rareAnswer' | 'emptyAnswers';
  /** What was found, in plain words. */
  text: string;
  /** The column the warning is about, when leaving it out is the fix. */
  column?: string;
}

const FEW_ROWS = 50;
const RARE_SHARE = 0.05;
const RARE_ROWS = 10;
const EMPTY_SHARE = 0.2;
/** A column that gets the answer right this often on its own has probably been filled in from it. */
const LEAK_SHARE = 0.99;
const LEAK_CORRELATION = 0.995;
/** Fewer rows than this cannot show a give-away reliably. */
const LEAK_MIN_ROWS = 30;
const MAX_GROUPS = 50;

function count(n: number, one: string, many: string): string {
  return `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`;
}

/** |Pearson correlation| of the rows where both cells are numbers; 0 when it cannot be computed. */
function correlation(a: string[], b: string[]): number {
  let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
  for (let i = 0; i < a.length; i++) {
    const x = parseNumber(a[i] ?? '');
    const y = parseNumber(b[i] ?? '');
    if (Number.isNaN(x) || Number.isNaN(y)) continue;
    n++;
    sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y;
  }
  if (n < LEAK_MIN_ROWS) return 0;
  const va = saa - (sa * sa) / n;
  const vb = sbb - (sb * sb) / n;
  if (va <= 0 || vb <= 0) return 0;
  return Math.abs((sab - (sa * sb) / n) / Math.sqrt(va * vb));
}

/** Bins a number column is cut into before asking whether it gives a class away. */
const NUMBER_BINS = 20;
/** A give-away must also remove this share of the mistakes that always answering the commonest class makes. */
const LEAK_GAIN = 0.8;
/** For a number predicted from a text column: fewer rows per value than this, and the column is more of a name than a group. */
const ROWS_PER_GROUP = 5;

/** The column's cells as group names: its values, or for a column of many numbers, bins of about equal size. Null when it has too many values to tell. */
function groupKeys(column: string[]): (string | null)[] | null {
  const distinct = new Set<string>();
  for (const cell of column) {
    if (isMissing(cell)) continue;
    distinct.add(cell.trim());
    if (distinct.size > MAX_GROUPS) break;
  }
  if (distinct.size <= MAX_GROUPS) return column.map((cell) => (isMissing(cell) ? null : cell.trim()));
  const values: number[] = [];
  for (const cell of column) {
    if (isMissing(cell)) continue;
    const v = parseNumber(cell);
    if (Number.isNaN(v)) return null;
    values.push(v);
  }
  values.sort((x, y) => x - y);
  const edges: number[] = [];
  for (let i = 1; i < NUMBER_BINS; i++) {
    const e = values[Math.floor((i * values.length) / NUMBER_BINS)]!;
    if (edges.length === 0 || e > edges[edges.length - 1]!) edges.push(e);
  }
  return column.map((cell) => {
    if (isMissing(cell)) return null;
    const v = parseNumber(cell);
    let k = 0;
    while (k < edges.length && v >= edges[k]!) k++;
    return String(k);
  });
}

/**
 * Whether the answer can be read straight off the column: for each of its values (or bins), the
 * share of rows holding that value's most common answer, set against how often the commonest
 * answer alone would be right.
 */
function givesClassAway(column: string[], answers: string[]): boolean {
  const keys = groupKeys(column);
  if (!keys) return false;
  const groups = new Map<string, Map<string, number>>();
  const overall = new Map<string, number>();
  let rows = 0;
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i];
    const answer = answers[i] ?? '';
    if (key === null || key === undefined || isMissing(answer)) continue;
    rows++;
    let g = groups.get(key);
    if (!g) groups.set(key, (g = new Map()));
    const a = answer.trim();
    g.set(a, (g.get(a) ?? 0) + 1);
    overall.set(a, (overall.get(a) ?? 0) + 1);
  }
  if (rows < LEAK_MIN_ROWS || groups.size < 2 || overall.size < 2) return false;
  let right = 0;
  for (const g of groups.values()) right += Math.max(...g.values());
  const purity = right / rows;
  const base = Math.max(...overall.values()) / rows;
  return purity >= LEAK_SHARE && (purity - base) / (1 - base) >= LEAK_GAIN;
}

/** A text column whose values each go with almost one number: the share of the number's spread that the column's values account for. */
function givesNumberAway(column: string[], answers: string[]): boolean {
  const groups = new Map<string, { n: number; sum: number }>();
  const pairs: [string, number][] = [];
  for (let i = 0; i < column.length; i++) {
    const cell = column[i] ?? '';
    const y = parseNumber(answers[i] ?? '');
    if (isMissing(cell) || Number.isNaN(y)) continue;
    const key = cell.trim();
    let g = groups.get(key);
    if (!g) {
      if (groups.size >= MAX_GROUPS) return false;
      groups.set(key, (g = { n: 0, sum: 0 }));
    }
    g.n++;
    g.sum += y;
    pairs.push([key, y]);
  }
  if (pairs.length < LEAK_MIN_ROWS || groups.size < 2 || groups.size * ROWS_PER_GROUP > pairs.length) return false;
  let mean = 0;
  for (const [, y] of pairs) mean += y;
  mean /= pairs.length;
  let within = 0;
  let total = 0;
  for (const [key, y] of pairs) {
    const g = groups.get(key)!;
    within += (y - g.sum / g.n) ** 2;
    total += (y - mean) ** 2;
  }
  return total > 0 && 1 - within / total >= LEAK_CORRELATION ** 2;
}

/**
 * Notes about the data for predicting `target`. `columns` are the detected columns of `t`;
 * `detection` is the detected kind of prediction for the target.
 */
export function dataWarnings(t: Table, columns: ColumnInfo[], target: string, detection: TaskDetection): DataWarning[] {
  const ti = t.headers.indexOf(target);
  const answers = t.columns[ti];
  if (!answers || !detection.ok) return [];
  const out: DataWarning[] = [];
  const classes = detection.task !== 'regression';
  const several = detection.task === 'multilabel' ? detection.multi : undefined;

  let present = 0;
  const perAnswer = new Map<string, number>();
  for (const cell of answers) {
    if (isMissing(cell)) continue;
    present++;
    if (!classes) continue;
    // Several labels in a cell: each label is counted on its own.
    const found = several ? labelsOfCell(cell, several.separator) : [cell.trim()];
    for (const a of found) perAnswer.set(a, (perAnswer.get(a) ?? 0) + 1);
  }
  // In a several-labels column an empty cell is a row with no label, not a missing answer.
  const empty = several ? 0 : t.rows - present;

  if (present < FEW_ROWS) {
    out.push({
      kind: 'fewRows',
      text: `Only ${count(present, 'row has', 'rows have')} a value in “${target}”. A model can be trained, but its quality will be a rough estimate. More rows help most.`,
    });
  }
  if (empty > EMPTY_SHARE * t.rows) {
    out.push({
      kind: 'emptyAnswers',
      text: `${count(empty, 'row has', 'rows have')} nothing in “${target}” and will be left out of training.`,
    });
  }
  if (classes) {
    let rarest: [string, number] | null = null;
    for (const e of perAnswer) if (!rarest || e[1] < rarest[1]) rarest = e;
    if (!several && rarest && (rarest[1] < RARE_ROWS || rarest[1] < RARE_SHARE * present)) {
      out.push({
        kind: 'rareAnswer',
        text: `The answer “${rarest[0]}” appears in only ${count(rarest[1], 'row', 'rows')} of ${present.toLocaleString('en-US')}. The model may rarely predict it, and “right X% of the time” can look good while it misses every one of them. Under the options below you can ask it to pay more attention to rare answers.`,
      });
    }
  }

  if (several) {
    const { left } = usableLabels(answers, several.separator, several.labels);
    if (left.length > 0) {
      out.push({
        kind: 'rareAnswer',
        text: `${left.length === 1 ? 'The label' : 'The labels'} ${left.map((l) => `“${l}”`).join(', ')} ${left.length === 1 ? 'appears' : 'appear'} in too few rows to learn (fewer than 5 with, or without) and will be left out.`,
      });
    }
  }

  const targetIsDatePart = t.derived?.[target];
  for (const c of columns) {
    if (c.name === target || c.kind === 'skip') continue;
    // The parts of the date being predicted, and the date a predicted part came from, are not news.
    if (c.derivedFrom !== undefined && (c.derivedFrom === target || c.derivedFrom === targetIsDatePart)) continue;
    const cells = t.columns[t.headers.indexOf(c.name)];
    if (!cells) continue;
    const gives = classes
      ? givesClassAway(cells, answers)
      : c.canBeNumber ? correlation(cells, answers) >= LEAK_CORRELATION : givesNumberAway(cells, answers);
    if (gives) {
      out.push({
        kind: 'leak',
        column: c.name,
        text: `“${c.name}” gives “${target}” away almost exactly. If it is only known once “${target}” is known, leave it out, or the model will look perfect here and fail on new data.`,
      });
    }
  }
  return out;
}
