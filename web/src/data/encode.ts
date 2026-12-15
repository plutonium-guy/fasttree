import type { Task } from '../types';
import type { Table } from './csv';
import { classLabelsOf, isMissing, labelsOfCell, numbersOf, parseNumber, severalLabels, usableLabels, MAX_LABELS, MIN_LABEL_ROWS } from './detect';
import type { ForecastSpec } from './forecast';
import type { Reading } from './reading';
import type { Fold } from './split';
import { sourcesOf, type Made } from './recipe';
import type { Calibration } from '../tuner/metrics';

export interface FeatureSpec {
  name: string;
  kind: 'numeric' | 'categorical';
  categories?: string[];
  /** A usual value in the training data (the middle number, or the most common text), as a starting point for typing a row in by hand. */
  typical?: string;
  /** How the training rows were spread over this column, to tell later whether new data looks different (see data/drift.ts). */
  seen?: Seen;
}
/**
 * Numbers: `edges` cut the training values into bins of about equal size; `shares` has one entry
 * per bin and a last one for empty cells. Categories: one share per category, in `categories`
 * order, and a last one for empty or unknown cells.
 */
export interface Seen { edges?: number[]; shares: number[];
  /** A history over time: how far its own latest part lay from the whole (the same index as a later file gets). A series that keeps growing always moves. */
  own?: number }
export interface Schema {
  target: string;
  task: Task;
  classLabels: string[];
  features: FeatureSpec[];
  /** How the training file's columns were read, so later files are read the same way. */
  reading?: Reading;
  /** Columns worked out from others, so that a later file gets them too. Only those the model uses. */
  made?: Made[];
  /** Two answers only: the chance from which the second answer is given. Absent means 0.5. */
  threshold?: number;
  /** Trained with rare answers weighted up, so its chances lean towards them. */
  balanced?: boolean;
  /**
   * Several labels only: where the labels (`classLabels`) come from. `cell`: one column whose
   * cells list a row's labels. `columns`: one yes/no column per label; `values` gives each
   * column's [no, yes] text.
   */
  labelSource?: { kind: 'cell'; separator: string } | { kind: 'columns'; columns: string[]; values: [string, string][] };
  /**
   * A forecasting model: the features are built from the history of `target` (see data/forecast.ts),
   * and what the model gives is the change since `horizon` steps before.
   */
  forecast?: ForecastSpec;
  /** Two answers only: the correction that turns the model's chance into how often the answer is true. */
  calibration?: Calibration;
  /** Several categories or labels: a correction per category or label (null: none for that one). */
  calibrations?: (Calibration | null)[];
  /** Columns the model was made to follow in one direction: 1 = a higher value never lowers the prediction (or the chance of the second answer), -1 = never raises it. */
  monotone?: Record<string, 1 | -1>;
  /**
   * A number (not a forecast) only: the likely range around each answer, answer ± max(plus, times × |answer|),
   * never below `floor`. Measured on `rows` rows the model had not learned from, to hold `cover` of the
   * true answers (see tuner/likely.ts). Files saved before it have none; older versions ignore it.
   */
  likely?: { cover: number; plus: number; times: number; rows: number; floor?: number };
}
/** One yes/no question of a several-labels task: 1 where the row has the label. */
export interface LabelTarget { y: Float32Array; weights?: Float32Array }
export interface Encoded {
  x: Float32Array;
  /** The answers. Several labels: the rarest label's, used only to split the rows fairly. */
  y: Float32Array;
  rows: number; cols: number; catIdx: number[]; droppedRows: number;
  /** One weight per row, when rare answers are weighted up. */
  weights?: Float32Array;
  /** Several labels: one entry per label, in `classLabels` order. */
  labels?: LabelTarget[];
  /** How to split the rows for validation, where a random split would be wrong (forecasting: the latest rows check). */
  folds?: Fold[];
  /** Per feature: 1, -1 or 0, the direction the model must keep to. */
  monotone?: number[];
  /** The table row each row came from. */
  source?: Int32Array;
}

export class DataError extends Error {
  /** Set when the error is about one class (split errors). */
  readonly classIndex?: number;
  readonly rowCount?: number;
  readonly minRows?: number;
  constructor(message: string, info?: { classIndex: number; rowCount: number; minRows: number }) {
    super(message);
    this.name = 'DataError';
    if (info) {
      this.classIndex = info.classIndex;
      this.rowCount = info.rowCount;
      this.minRows = info.minRows;
    }
  }
}

function columnOf(t: Table, name: string): string[] | undefined {
  const i = t.headers.indexOf(name);
  return i < 0 ? undefined : t.columns[i];
}

export function buildSchema(
  t: Table,
  target: string,
  task: Task,
  features: { name: string; kind: 'numeric' | 'categorical' }[],
  /** Several labels from several yes/no columns: their names (the target among them). */
  labelColumns?: string[],
): Schema {
  const targetCol = columnOf(t, target);
  if (!targetCol) throw new DataError(`The target column "${target}" is not in the table.`);
  if (features.length === 0) throw new DataError('Choose at least one feature column.');
  const answers = new Set([target, ...(task === 'multilabel' ? (labelColumns ?? []) : [])]);
  const specs: FeatureSpec[] = features.map((f) => {
    if (answers.has(f.name)) throw new DataError(`The column "${f.name}" is being predicted, so it cannot also be a feature.`);
    const col = columnOf(t, f.name);
    if (!col) throw new DataError(`The feature column "${f.name}" is not in the table.`);
    if (f.kind === 'numeric') {
      const typical = middleNumber(col);
      return { name: f.name, kind: 'numeric', ...(typical === null ? {} : { typical }) };
    }
    const counts = new Map<string, number>();
    for (const c of col) if (!isMissing(c)) counts.set(c.trim(), (counts.get(c.trim()) ?? 0) + 1);
    const categories = [...counts.keys()].sort();
    let typical: string | null = null;
    for (const v of categories) if (typical === null || counts.get(v)! > counts.get(typical)!) typical = v;
    return { name: f.name, kind: 'categorical', categories, ...(typical === null ? {} : { typical }) };
  });
  const made = madeFor(t, specs.map((f) => f.name));
  const reading = readingFor(t, [...specs.map((f) => f.name), ...made.flatMap(sourcesOf)]);
  const rest = { features: specs, ...(reading ? { reading } : {}), ...(made.length > 0 ? { made } : {}) };
  if (task === 'multilabel') {
    if (labelColumns && labelColumns.length > 0) {
      const columns = [...new Set(labelColumns)];
      if (columns.length < 2) throw new DataError('Choose at least two yes/no columns to predict together.');
      if (columns.length > MAX_LABELS) throw new DataError(`At most ${MAX_LABELS} columns can be predicted together.`);
      const values = columns.map((name): [string, string] => {
        const col = columnOf(t, name);
        if (!col) throw new DataError(`The column "${name}" is not in the table.`);
        const two = classLabelsOf(col).labels;
        if (two.length !== 2) throw new DataError(`The column "${name}" does not have exactly two answers, so it cannot be predicted together with the others.`);
        return [two[0]!, two[1]!];
      });
      return { target, task, classLabels: columns, ...rest, labelSource: { kind: 'columns', columns, values } };
    }
    const present: string[] = [];
    for (const cell of targetCol) if (!isMissing(cell)) present.push(cell.trim());
    const multi = severalLabels(present);
    if (!multi) throw new DataError(`The column "${target}" does not hold several labels per cell.`);
    // Labels too rare (or too common) to learn and check are left out; the page says which beforehand.
    const { kept } = usableLabels(targetCol, multi.separator, multi.labels);
    if (kept.length === 0) throw new DataError(`No label in "${target}" has at least ${MIN_LABEL_ROWS} rows with it and ${MIN_LABEL_ROWS} without, so there is nothing to learn.`);
    return { target, task, classLabels: kept, ...rest, labelSource: { kind: 'cell', separator: multi.separator } };
  }
  const classLabels = task === 'regression' ? [] : classLabelsOf(targetCol).labels;
  return { target, task, classLabels, ...rest };
}

/** Per row and label, 1 where the row has the label; rows that cannot be read are left out. */
function labelTargets(t: Table, s: Schema): { keep: number[]; ys: Float32Array[] } {
  const src = s.labelSource;
  if (!src) throw new DataError('This model does not say where its labels come from.');
  const keep: number[] = [];
  const perRow: number[][] = [];
  if (src.kind === 'cell') {
    const col = columnOf(t, s.target);
    if (!col) throw new DataError(`The target column "${s.target}" is not in the table.`);
    const index = new Map(s.classLabels.map((l, i) => [l, i]));
    for (let r = 0; r < t.rows; r++) {
      // An empty cell is a row with none of the labels.
      const row = new Array<number>(s.classLabels.length).fill(0);
      for (const label of labelsOfCell(col[r] ?? '', src.separator)) {
        const i = index.get(label);
        if (i !== undefined) row[i] = 1;
      }
      keep.push(r);
      perRow.push(row);
    }
  } else {
    const cols = src.columns.map((name) => {
      const col = columnOf(t, name);
      if (!col) throw new DataError(`The column "${name}" is not in the table.`);
      return col;
    });
    for (let r = 0; r < t.rows; r++) {
      const row: number[] = [];
      for (let i = 0; i < cols.length; i++) {
        const cell = (cols[i]![r] ?? '').trim();
        const [no, yes] = src.values[i]!;
        let v = cell === yes ? 1 : cell === no ? 0 : -1;
        if (v < 0 && !isMissing(cell)) {
          const n = parseNumber(cell);
          if (!Number.isNaN(n)) v = n === parseNumber(yes) ? 1 : n === parseNumber(no) ? 0 : -1;
        }
        if (v < 0) break;
        row.push(v);
      }
      if (row.length === cols.length) {
        keep.push(r);
        perRow.push(row);
      }
    }
  }
  const ys = s.classLabels.map((_, i) => Float32Array.from(perRow, (row) => row[i]!));
  return { keep, ys };
}

function encodeLabels(t: Table, s: Schema): Encoded {
  const { keep, ys } = labelTargets(t, s);
  const rows = keep.length;
  let rarest = 0;
  let fewest = Infinity;
  ys.forEach((y, i) => {
    let yes = 0;
    for (const v of y) yes += v;
    const least = Math.min(yes, rows - yes);
    if (least < MIN_LABEL_ROWS) {
      const label = s.classLabels[i] ?? '';
      throw new DataError(
        yes <= rows - yes
          ? `The label "${label}" appears in only ${yes} ${yes === 1 ? 'row' : 'rows'}, but at least ${MIN_LABEL_ROWS} are needed to learn and check it. Add more examples of it, or leave it out.`
          : `Only ${rows - yes} ${rows - yes === 1 ? 'row is' : 'rows are'} without the label "${label}", but at least ${MIN_LABEL_ROWS} are needed to learn and check it.`,
      );
    }
    if (least < fewest) {
      fewest = least;
      rarest = i;
    }
  });
  const m = featureMatrix(t, s, keep, rows);
  return { x: m.x, y: ys[rarest]!, rows, cols: m.cols, catIdx: m.catIdx, droppedRows: t.rows - rows, labels: ys.map((y) => ({ y })), source: Int32Array.from(keep) };
}

/** One weight per row so that every answer counts the same in total: rows / (answers * rows with that answer). */
function balancedWeights(y: Float32Array, classes: number): Float32Array {
  const counts = new Array<number>(classes).fill(0);
  for (const v of y) counts[Math.round(v)]!++;
  const used = counts.filter((c) => c > 0).length;
  return Float32Array.from(y, (v) => y.length / (used * counts[Math.round(v)]!));
}

/** The same data with rare answers weighted up. Number answers are returned unchanged. */
export function withBalance(e: Encoded, s: Schema): Encoded {
  if (s.task === 'regression') return e;
  if (e.labels) return { ...e, labels: e.labels.map((l) => ({ y: l.y, weights: balancedWeights(l.y, 2) })) };
  return { ...e, weights: balancedWeights(e.y, s.task === 'binary' ? 2 : s.classLabels.length) };
}

/** The median of the column's numbers, written plainly; null when it has none. */
function middleNumber(col: string[]): string | null {
  const nums = numbersOf(col);
  const all = new Float64Array(col.length);
  let n = 0;
  for (let i = 0; i < nums.length; i++) {
    const v = nums[i]!;
    if (v === v) all[n++] = v;
  }
  if (n === 0) return null;
  const values = all.subarray(0, n).sort();
  return String(Number(values[(n - 1) >> 1]!.toPrecision(6)));
}

/** The made columns among `names`, with any they are made from in turn, in the order they must be made. */
export function madeFor(t: Table, names: string[]): Made[] {
  const need = new Set(names);
  const all = t.made ?? [];
  for (const m of [...all].reverse()) if (need.has(m.name)) for (const s of sourcesOf(m)) need.add(s);
  return all.filter((m) => need.has(m.name));
}

/** The part of the table's reading that the named columns depend on. */
function readingFor(t: Table, names: string[]): Reading | null {
  if (!t.reading) return null;
  const used = new Set(names);
  const decimalComma = t.reading.decimalComma.filter((name) => used.has(name));
  const dates: Reading['dates'] = {};
  for (const [part, source] of Object.entries(t.derived ?? {})) {
    const order = t.reading.dates[source];
    if (used.has(part) && order) dates[source] = order;
  }
  return decimalComma.length === 0 && Object.keys(dates).length === 0 ? null : { decimalComma, dates };
}

function featureMatrix(t: Table, s: Schema, keep: ArrayLike<number> | null, rows: number) {
  const cols = s.features.length;
  const x = new Float32Array(rows * cols);
  const catIdx: number[] = [];
  let unseenCategories = 0;
  let unparsedNumbers = 0;
  s.features.forEach((f, c) => {
    const col = columnOf(t, f.name);
    if (!col) throw new DataError(`The column "${f.name}" is missing from this table.`);
    let map: Map<string, number> | null = null;
    if (f.kind === 'categorical') {
      catIdx.push(c);
      map = new Map((f.categories ?? []).map((v, i) => [v, i]));
    }
    const nums = map ? null : numbersOf(col);
    for (let r = 0; r < rows; r++) {
      const at = keep ? keep[r]! : r;
      if (nums) {
        const v = at < nums.length ? nums[at]! : NaN;
        if (v !== v && !isMissing(col[at] ?? '')) unparsedNumbers++;
        x[r * cols + c] = v;
        continue;
      }
      const cell = col[at] ?? '';
      let v = NaN;
      if (!isMissing(cell)) {
        if (map) {
          const code = map.get(cell.trim());
          if (code === undefined) unseenCategories++;
          else v = code;
        } else {
          v = parseNumber(cell);
          if (Number.isNaN(v)) unparsedNumbers++;
        }
      }
      x[r * cols + c] = v;
    }
  });
  return { x, cols, catIdx, unseenCategories, unparsedNumbers };
}

export function encodeTraining(t: Table, s: Schema): Encoded {
  if (s.task === 'multilabel') return encodeLabels(t, s);
  const targetCol = columnOf(t, s.target);
  if (!targetCol) throw new DataError(`The target column "${s.target}" is not in the table.`);
  const keep: number[] = [];
  const yv: number[] = [];
  if (s.task === 'regression') {
    for (let r = 0; r < t.rows; r++) {
      const v = parseNumber(targetCol[r] ?? '');
      if (Number.isFinite(v)) { keep.push(r); yv.push(v); }
    }
  } else {
    const byText = new Map(s.classLabels.map((l, i) => [l, i]));
    const numeric = classLabelsOf(targetCol).numeric;
    const byNum = new Map<number, number>();
    if (numeric) s.classLabels.forEach((l, i) => { const v = parseNumber(l); if (!Number.isNaN(v) && !byNum.has(v)) byNum.set(v, i); });
    for (let r = 0; r < t.rows; r++) {
      const cell = targetCol[r] ?? '';
      if (isMissing(cell)) continue;
      let k = byText.get(cell.trim());
      if (k === undefined && numeric) k = byNum.get(parseNumber(cell));
      if (k !== undefined) { keep.push(r); yv.push(k); }
    }
  }
  const rows = keep.length;
  const m = featureMatrix(t, s, keep, rows);
  return { x: m.x, y: Float32Array.from(yv), rows, cols: m.cols, catIdx: m.catIdx, droppedRows: t.rows - rows, source: Int32Array.from(keep) };
}

export function encodeFeatures(t: Table, s: Schema) {
  const m = featureMatrix(t, s, null, t.rows);
  return { x: m.x, rows: t.rows, cols: m.cols, catIdx: m.catIdx, unseenCategories: m.unseenCategories, unparsedNumbers: m.unparsedNumbers };
}

export function takeRows(e: Encoded, idx: Int32Array): { x: Float32Array; y: Float32Array; rows: number } {
  const x = new Float32Array(idx.length * e.cols);
  for (let i = 0; i < idx.length; i++) {
    const r = idx[i]!;
    x.set(e.x.subarray(r * e.cols, (r + 1) * e.cols), i * e.cols);
  }
  return { x, y: pick(e.y, idx), rows: idx.length };
}

/** The values of `v` at the rows `idx`. */
export function pick(v: Float32Array, idx: Int32Array): Float32Array {
  const out = new Float32Array(idx.length);
  for (let i = 0; i < idx.length; i++) out[i] = v[idx[i]!]!;
  return out;
}

/** What is trained on: each label of a several-labels task, or the one answer column. */
export function targetsOf(e: Encoded): LabelTarget[] {
  return e.labels ?? [{ y: e.y, ...(e.weights ? { weights: e.weights } : {}) }];
}

/** The rows `idx` of the data, with everything that goes row by row. Folds are not carried over. */
export function subset(e: Encoded, idx: Int32Array): Encoded {
  const { folds: _folds, ...rest } = e;
  return {
    ...rest,
    x: takeRows(e, idx).x,
    y: pick(e.y, idx),
    rows: idx.length,
    ...(e.weights ? { weights: pick(e.weights, idx) } : {}),
    ...(e.labels ? { labels: e.labels.map((l) => ({ y: pick(l.y, idx), ...(l.weights ? { weights: pick(l.weights, idx) } : {}) })) } : {}),
    ...(e.source ? { source: Int32Array.from(idx, (r) => e.source![r]!) } : {}),
  };
}

/** The directions asked for, per feature; only number columns can have one. */
export function monotoneOf(s: Schema, rules: Record<string, 1 | -1> | undefined): { list: number[]; kept: Record<string, 1 | -1> } | null {
  if (!rules) return null;
  const kept: Record<string, 1 | -1> = {};
  const list = s.features.map((f) => {
    const r = rules[f.name];
    if (f.kind !== 'numeric' || (r !== 1 && r !== -1)) return 0;
    kept[f.name] = r;
    return r;
  });
  return list.some((v) => v !== 0) ? { list, kept } : null;
}
