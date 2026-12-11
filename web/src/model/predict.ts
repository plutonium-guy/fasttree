import Papa from 'papaparse';
import type { Table } from '../data/csv';
import { isMissing } from '../data/detect';
import { DataError, encodeFeatures } from '../data/encode';
import { fileColumns, fromDecimalComma, writtenCells } from '../data/reading';
import type { Engine } from '../engine/engine';
import type { Schema } from '../data/encode';
import type { Task } from '../types';
import type { ModelFile } from './modelFile';

export interface PredictionResult {
  csv: string;
  rows: number;
  unseenCategories: number;
  unparsedNumbers: number;
  /** Binary only: the class label whose chance the `probability` column gives (classLabels[1]). */
  probabilityOf: string | null;
}

/** Regression predictions: 9 significant digits, so values like 1234567.89 survive. */
export const formatValue = (v: number): string => String(Number(v.toPrecision(9)));
/** Probabilities: 6 significant digits. */
export const formatProbability = (v: number): string => String(Number(v.toPrecision(6)));

function uniqueNames(existing: string[], wanted: string[]): string[] {
  const used = new Set(existing);
  return wanted.map((w) => {
    let name = w;
    for (let i = 2; used.has(name); i++) name = `${w}_${i}`;
    used.add(name);
    return name;
  });
}

/** What moved one answer: a feature, the cell it had, and how far it pushed. */
export interface Reason {
  name: string;
  value: string;
  /**
   * Regression: the change to the predicted number. Classes: the push towards the predicted
   * answer (positive) or away from it (negative), in the model's own score, so only the sign
   * and the relative sizes mean something.
   */
  amount: number;
}

/** The answer for one row typed in by hand. */
export interface OneAnswer {
  task: Task;
  /** The predicted number (as text) or class label. */
  prediction: string;
  /** Classes only: the chance the model gives its answer, 0..1. */
  probability: number | null;
  /** Every feature, largest effect first. */
  reasons: Reason[];
  /** Features whose typed value the model cannot use (text it never saw, or not a number); it treats them as empty. */
  unusable: string[];
}

/** Runs the model over encoded rows: predictions, and each row's reasons when asked. */
function run(engine: Engine, m: ModelFile, enc: ReturnType<typeof encodeFeatures>, wantReasons: boolean) {
  const expected = m.schema.task === 'multiclass' ? m.schema.classLabels.length : 1;
  const dataset = engine.createDataset(m.engine, enc.x, enc.rows, enc.cols, null, enc.catIdx);
  let raw: Float64Array;
  let contrib: Float64Array | null = null;
  try {
    const booster = engine.loadBooster(m.engine, m.nativeModel);
    try {
      if (booster.numOutputs() !== expected) {
        throw new DataError('This model file does not match its own description of the data, so it cannot be used. Save the model again from fasttree and retry.');
      }
      raw = booster.predict(dataset);
      if (wantReasons) contrib = booster.contrib(dataset);
    } finally {
      booster.free();
    }
  } finally {
    dataset.free();
  }
  if (raw.length !== enc.rows * expected || raw.some((v) => !Number.isFinite(v))) {
    throw new DataError('The model produced a prediction that is not a number, so no result was written. The model file may be damaged.');
  }
  return { raw, contrib, expected };
}

/** The class a row was given: its index in the schema's labels. */
function predictedClass(s: Schema, raw: Float64Array, r: number, expected: number): number {
  if (s.task === 'binary') return raw[r]! >= 0.5 ? 1 : 0;
  let best = 0;
  for (let k = 1; k < expected; k++) if (raw[r * expected + k]! > raw[r * expected + best]!) best = k;
  return best;
}

/** One row's amounts per feature, signed towards the row's own answer. */
function amountsOf(s: Schema, contrib: Float64Array, r: number, cols: number, expected: number, cls: number): number[] {
  const width = cols + 1; // the last entry of each group is the base value
  const group = s.task === 'multiclass' ? cls : 0;
  const start = (r * expected + group) * width;
  const sign = s.task === 'binary' && cls === 0 ? -1 : 1;
  return Array.from({ length: cols }, (_, c) => sign * (contrib[start + c] ?? 0));
}

/** The three strongest reasons of a row, as one cell of text. */
function reasonsCell(s: Schema, amounts: number[]): string {
  const order = amounts.map((a, i) => [Math.abs(a), i] as const).filter(([a]) => a > 0).sort((x, y) => y[0] - x[0]).slice(0, 3);
  return order
    .map(([, i]) => {
      const a = amounts[i]!;
      const name = s.features[i]?.name ?? '';
      if (s.task === 'regression') return `${name} ${a > 0 ? '+' : '-'}${formatValue(Number(Math.abs(a).toPrecision(3)))}`;
      return `${name} (${a > 0 ? 'for' : 'against'})`;
    })
    .join('; ');
}

/** Predicts one row given as text per feature name; a feature left out counts as empty. */
export function predictOne(engine: Engine, m: ModelFile, values: Record<string, string>): OneAnswer {
  const s = m.schema;
  // Typed numbers are read the way the training column was written.
  const comma = new Set(s.reading?.decimalComma ?? []);
  const cellOf = (name: string) => (comma.has(name) ? fromDecimalComma(values[name] ?? '') : (values[name] ?? ''));
  const t: Table = { headers: s.features.map((f) => f.name), columns: s.features.map((f) => [cellOf(f.name)]), rows: 1 };
  const enc = encodeFeatures(t, s);
  const { raw, contrib, expected } = run(engine, m, enc, true);
  const cls = predictedClass(s, raw, 0, expected);
  const amounts = amountsOf(s, contrib!, 0, enc.cols, expected, cls);
  const reasons: Reason[] = s.features
    .map((f, i) => ({ name: f.name, value: (values[f.name] ?? '').trim(), amount: amounts[i] ?? 0 }))
    .sort((a, b) => Math.abs(b.amount) - Math.abs(a.amount));
  const unusable = s.features
    .filter((f, i) => (values[f.name] ?? '').trim() !== '' && Number.isNaN(enc.x[i]!) && !isMissing(values[f.name] ?? ''))
    .map((f) => f.name);
  if (s.task === 'regression') {
    return { task: s.task, prediction: formatValue(raw[0]!), probability: null, reasons, unusable };
  }
  const p = s.task === 'binary' ? (cls === 1 ? raw[0]! : 1 - raw[0]!) : raw[cls]!;
  return { task: s.task, prediction: s.classLabels[cls] ?? '', probability: p, reasons, unusable };
}

export function predictTable(engine: Engine, m: ModelFile, t: Table, opts: { reasons?: boolean } = {}): PredictionResult {
  const s = m.schema;
  const enc = encodeFeatures(t, s);
  const { raw, contrib, expected } = run(engine, m, enc, opts.reasons === true);

  let added: string[];
  const cells: string[][] = [];
  if (s.task === 'regression') {
    added = ['prediction'];
    for (let r = 0; r < enc.rows; r++) cells.push([formatValue(raw[r]!)]);
  } else if (s.task === 'binary') {
    added = ['prediction', 'probability'];
    for (let r = 0; r < enc.rows; r++) {
      const p = raw[r]!;
      cells.push([(p >= 0.5 ? s.classLabels[1] : s.classLabels[0]) ?? '', formatProbability(p)]);
    }
  } else {
    added = ['prediction', ...s.classLabels.map((l) => `probability_${l}`)];
    for (let r = 0; r < enc.rows; r++) {
      let best = 0;
      const row: string[] = [];
      for (let k = 0; k < expected; k++) {
        const p = raw[r * expected + k]!;
        if (p > raw[r * expected + best]!) best = k;
        row.push(formatProbability(p));
      }
      cells.push([s.classLabels[best] ?? '', ...row]);
    }
  }
  if (contrib) {
    added.push('why');
    for (let r = 0; r < enc.rows; r++) {
      cells[r]!.push(reasonsCell(s, amountsOf(s, contrib, r, enc.cols, expected, predictedClass(s, raw, r, expected))));
    }
  }
  // The file's own columns go out exactly as they were written; columns made from dates are left out.
  const kept = fileColumns(t);
  const headers = kept.map((c) => t.headers[c]!);
  const written = kept.map((c) => writtenCells(t, c));
  const names = uniqueNames(headers, added);
  const data: string[][] = [];
  for (let r = 0; r < enc.rows; r++) {
    data.push([...written.map((c) => c[r] ?? ''), ...cells[r]!]);
  }
  const csv = Papa.unparse({ fields: [...headers, ...names], data }, { delimiter: ',', newline: '\n', header: true });
  return {
    csv,
    rows: enc.rows,
    unseenCategories: enc.unseenCategories,
    unparsedNumbers: enc.unparsedNumbers,
    probabilityOf: s.task === 'binary' ? (s.classLabels[1] ?? null) : null,
  };
}
