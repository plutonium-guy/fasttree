import type { Task } from '../types';
import type { Table } from './csv';
import { classLabelsOf, isMissing, parseNumber } from './detect';

export interface FeatureSpec { name: string; kind: 'numeric' | 'categorical'; categories?: string[]; }
export interface Schema { target: string; task: Task; classLabels: string[]; features: FeatureSpec[]; }
export interface Encoded { x: Float32Array; y: Float32Array; rows: number; cols: number; catIdx: number[]; droppedRows: number; }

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
): Schema {
  const targetCol = columnOf(t, target);
  if (!targetCol) throw new DataError(`The target column "${target}" is not in the table.`);
  if (features.length === 0) throw new DataError('Choose at least one feature column.');
  const specs: FeatureSpec[] = features.map((f) => {
    if (f.name === target) throw new DataError(`The target column "${target}" cannot also be a feature.`);
    const col = columnOf(t, f.name);
    if (!col) throw new DataError(`The feature column "${f.name}" is not in the table.`);
    if (f.kind === 'numeric') return { name: f.name, kind: 'numeric' };
    const set = new Set<string>();
    for (const c of col) if (!isMissing(c)) set.add(c.trim());
    return { name: f.name, kind: 'categorical', categories: [...set].sort() };
  });
  const classLabels = task === 'regression' ? [] : classLabelsOf(targetCol).labels;
  return { target, task, classLabels, features: specs };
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
    for (let r = 0; r < rows; r++) {
      const cell = col[keep ? keep[r]! : r] ?? '';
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
  return { x: m.x, y: Float32Array.from(yv), rows, cols: m.cols, catIdx: m.catIdx, droppedRows: t.rows - rows };
}

export function encodeFeatures(t: Table, s: Schema) {
  const m = featureMatrix(t, s, null, t.rows);
  return { x: m.x, rows: t.rows, cols: m.cols, catIdx: m.catIdx, unseenCategories: m.unseenCategories, unparsedNumbers: m.unparsedNumbers };
}

export function takeRows(e: Encoded, idx: Int32Array): { x: Float32Array; y: Float32Array; rows: number } {
  const x = new Float32Array(idx.length * e.cols);
  const y = new Float32Array(idx.length);
  for (let i = 0; i < idx.length; i++) {
    const r = idx[i]!;
    x.set(e.x.subarray(r * e.cols, (r + 1) * e.cols), i * e.cols);
    y[i] = e.y[r]!;
  }
  return { x, y, rows: idx.length };
}
