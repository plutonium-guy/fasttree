import Papa from 'papaparse';
import type { Table } from '../data/csv';
import { DataError, encodeFeatures } from '../data/encode';
import type { Engine } from '../engine/engine';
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

export function predictTable(engine: Engine, m: ModelFile, t: Table): PredictionResult {
  const s = m.schema;
  const enc = encodeFeatures(t, s);
  const expected = s.task === 'multiclass' ? s.classLabels.length : 1;
  const dataset = engine.createDataset(m.engine, enc.x, enc.rows, enc.cols, null, enc.catIdx);
  let raw: Float64Array;
  try {
    const booster = engine.loadBooster(m.engine, m.nativeModel);
    try {
      if (booster.numOutputs() !== expected) {
        throw new DataError('This model file does not match its own description of the data, so it cannot be used. Save the model again from fasttree and retry.');
      }
      raw = booster.predict(dataset);
    } finally {
      booster.free();
    }
  } finally {
    dataset.free();
  }
  if (raw.length !== enc.rows * expected || raw.some((v) => !Number.isFinite(v))) {
    throw new DataError('The model produced a prediction that is not a number, so no result was written. The model file may be damaged.');
  }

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
  const names = uniqueNames(t.headers, added);
  const data: string[][] = [];
  for (let r = 0; r < enc.rows; r++) {
    data.push([...t.columns.map((c) => c[r] ?? ''), ...cells[r]!]);
  }
  const csv = Papa.unparse({ fields: [...t.headers, ...names], data }, { delimiter: ',', newline: '\n', header: true });
  return {
    csv,
    rows: enc.rows,
    unseenCategories: enc.unseenCategories,
    unparsedNumbers: enc.unparsedNumbers,
    probabilityOf: s.task === 'binary' ? (s.classLabels[1] ?? null) : null,
  };
}
