import Papa from 'papaparse';
import type { Table } from '../data/csv';
import { applyMade, madeCell } from '../data/recipe';
import { isMissing } from '../data/detect';
import { DataError, encodeFeatures, encodeTraining } from '../data/encode';
import { driftOf, type Drift } from '../data/drift';
import { futureRows, historyRows, isoDate, stepWords, stepsOf, type Future } from '../data/forecast';
import { evaluate } from '../tuner/finish';
import { LIKELY_FROM, LIKELY_TO, likelyAt } from '../tuner/likely';
import { correct, type HoldoutCheck, type Scores } from '../tuner/metrics';
import { fileColumns, fromDecimalComma, writtenCells } from '../data/reading';
import type { Engine } from '../engine/engine';
import type { Schema } from '../data/encode';
import type { Task } from '../types';
import type { ModelFile } from './modelFile';
import { labelNames } from './labels';
import { mix, modelList, openModel } from './open';

export interface PredictionResult {
  csv: string;
  rows: number;
  unseenCategories: number;
  unparsedNumbers: number;
  /** Binary only: the class label whose chance the `probability` column gives (classLabels[1]). */
  probabilityOf: string | null;
  /** A forecast: what to draw. */
  forecast?: ForecastView;
  /** How far the file's columns lie from the rows the model learned from, where that can be told. */
  drift?: Drift;
  /** The columns of `csv` that the model filled in. */
  added?: string[];
  /** The file held the true answers too: how the model did on its rows. `columns`: the file's own columns, for comparing groups. */
  checked?: { target: string; rows: number; scores: Omit<Scores, 'tuning'>; check: HoldoutCheck; columns: string[] };
}

/** True answers found in a predicted file, next to what the model gave: rows of the file, in `source`. */
export interface Truth { source: Int32Array; y: Float32Array; pred: Float64Array; task: Schema['task']; numOutputs: number }

/** Fewest rows with a true answer for a file to be worth checking the model on. */
export const FILE_CHECK_MIN_ROWS = 30;

/** The end of each history and what follows it. At most a few series are kept for drawing. */
export interface ForecastView {
  target: string;
  /** How far ahead the last forecast lies, in words. */
  ahead: string;
  seriesCount: number;
  /** Rows of the history that could not be used (no readable date or value), dates missing inside it, and series too short to fill everything the model looks back over. */
  dropped: number;
  gaps: number;
  short: number;
  /** Missing dates filled with the value before them. */
  filled: number;
  /** Columns the model takes as known in advance, and forecast dates for which one of them had no value. */
  known: string[];
  blind: number;
  /** Missing dates were counted as 0, not filled with the value before. */
  zero?: boolean;
  /** A forecast of the direction or of how far the value moves: one answer per series, for the last date. */
  outlook?: { what: 'direction' | 'swing'; percent: boolean; answers: { name: string | null; now: string; level: number; when: string; answer: string; chance: number | null; size: number | null }[] };
  series: { name: string | null; history: { when: string; value: number }[]; next: { when: string; value: number; low: number | null; high: number | null }[] }[];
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
  /** One answer out of two or several: the chance the model gives its answer, 0..1. */
  probability: number | null;
  /** A number, from a model that has one: the likely range around it, low and high. */
  likely?: [number, number];
  /** Several labels: every label with its chance, likeliest first; `prediction` lists the ones given. */
  chances?: { label: string; chance: number; given: boolean }[];
  /** Several labels: the label the reasons are about. */
  reasonsFor?: string;
  /** Two answers with a cut-off chosen by hand: the second answer, its chance, and the cut-off. */
  cut?: { label: string; chance: number; from: number };
  /** Every feature, largest effect first. */
  reasons: Reason[];
  /** Features whose typed value the model cannot use (text it never saw, or not a number); it treats them as empty. */
  unusable: string[];
}

/** Runs the model over encoded rows: predictions, and each row's reasons when asked. */
function run(engine: Engine, m: ModelFile, enc: ReturnType<typeof encodeFeatures>, wantReasons: boolean) {
  let raw: Float64Array;
  let contrib: Float64Array | null = null;
  let expected: number;
  const model = openModel(engine, m);
  try {
    expected = model.outputs;
    ({ raw, contrib } = model.ask(enc, wantReasons));
  } finally {
    model.free();
  }
  if (raw.length !== enc.rows * expected || raw.some((v) => !Number.isFinite(v))) {
    throw new DataError('The model produced a prediction that is not a number, so no result was written. The model file may be damaged.');
  }
  // Two answers: the model's own chance, corrected to how often the answer turned out true.
  raw = correct(raw, m.schema.task, expected, m.schema.task === 'binary' ? m.schema.calibration : m.schema.calibrations);
  return { raw, contrib, expected };
}

/** The chance from which a two-answer model gives its second answer. */
export const thresholdOf = (s: Schema): number => s.threshold ?? 0.5;
/** The chance from which a label is given to a row. */
const LABEL_FROM = 0.5;

/**
 * The class a row was given: its index in the schema's labels. Several labels: the label the
 * model finds most likely (the one its reasons are given for).
 */
function predictedClass(s: Schema, raw: Float64Array, r: number, expected: number): number {
  if (s.task === 'binary') return raw[r]! >= thresholdOf(s) ? 1 : 0;
  let best = 0;
  for (let k = 1; k < expected; k++) if (raw[r * expected + k]! > raw[r * expected + best]!) best = k;
  return best;
}

/** One row's amounts per feature, signed towards the row's own answer. */
function amountsOf(s: Schema, contrib: Float64Array, r: number, cols: number, expected: number, cls: number): number[] {
  const width = cols + 1; // the last entry of each group is the base value
  const group = s.task === 'multiclass' || s.task === 'multilabel' ? cls : 0;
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

/** Rows of typed values as a table of the model's columns; the ones worked out from others are worked out here. */
function typedRows(s: Schema, rows: Record<string, string>[], cellOf: (v: Record<string, string>, name: string) => string): Table {
  const made = new Map((s.made ?? []).map((m) => [m.name, m]));
  const value = (v: Record<string, string>, name: string): string => {
    const m = v[name] === undefined ? made.get(name) : undefined;
    return m ? madeCell(m, value(v, m.a), 'b' in m ? value(v, m.b) : '') : cellOf(v, name);
  };
  return { headers: s.features.map((f) => f.name), columns: s.features.map((f) => rows.map((v) => value(v, f.name))), rows: rows.length };
}

/** One typed row as the numbers the trees are asked with. */
export function encodeOne(s: Schema, values: Record<string, string>): Float32Array {
  const comma = new Set(s.reading?.decimalComma ?? []);
  return encodeFeatures(typedRows(s, [values], (v, name) => (comma.has(name) ? fromDecimalComma(v[name] ?? '') : (v[name] ?? ''))), s).x;
}

/** How the answer changes when one column moves and the rest of a row stays as it is. */
export interface WhatIf {
  column: string;
  numeric: boolean;
  /** The values tried: numbers along a line, or every category. */
  at: string[];
  /** Per answer (one for a number and for two answers: the chance of the second), its value at each of `at`. */
  lines: { label: string; values: number[] }[];
  /** The row's own value. */
  now: string;
}
const WHATIF_STEPS = 48;
const WHATIF_CATEGORIES = 30;

/** `range`: the smallest and largest value of a number column, where known. */
export function whatIf(engine: Engine, m: ModelFile, values: Record<string, string>, column: string, range: [number, number] | null): WhatIf | null {
  const s = m.schema;
  const f = s.features.find((x) => x.name === column);
  const from = (s.made ?? []).some((x) => x.a === column || ('b' in x && x.b === column));
  if (s.forecast || (!f && !from)) return null;
  const numeric = f ? f.kind === 'numeric' : true;
  let at: string[];
  if (numeric) {
    const edges = f?.seen?.edges ?? [];
    const lo = range?.[0] ?? edges[0];
    const hi = range?.[1] ?? edges[edges.length - 1];
    if (lo === undefined || hi === undefined || !(hi > lo)) return null;
    const own = Number(fromDecimalComma(values[column] ?? ''));
    const [a, b] = Number.isFinite(own) && (values[column] ?? '').trim() !== '' ? [Math.min(lo, own), Math.max(hi, own)] : [lo, hi];
    at = Array.from({ length: WHATIF_STEPS + 1 }, (_, i) => String(Number((a + ((b - a) * i) / WHATIF_STEPS).toPrecision(6))));
  } else at = (f!.categories ?? []).slice(0, WHATIF_CATEGORIES);
  if (at.length === 0) return null;
  const comma = new Set(s.reading?.decimalComma ?? []);
  const t = typedRows(s, at.map((v) => ({ ...values, [column]: v })), (v, name) => (comma.has(name) && name !== column ? fromDecimalComma(v[name] ?? '') : (v[name] ?? '')));
  const { raw, expected } = run(engine, m, encodeFeatures(t, s), false);
  const labels = s.task === 'regression' ? [s.target] : s.task === 'binary' ? [s.classLabels[1] ?? ''] : labelNames(s);
  return {
    column, numeric, at, now: (values[column] ?? '').trim(),
    lines: labels.map((label, k) => ({ label, values: at.map((_, r) => raw[r * expected + k]!) })),
  };
}

/** Predicts one row given as text per feature name; a feature left out counts as empty. */
export function predictOne(engine: Engine, m: ModelFile, values: Record<string, string>): OneAnswer {
  const s = m.schema;
  // Typed numbers are read the way the training column was written.
  const comma = new Set(s.reading?.decimalComma ?? []);
  const cellOf = (v: Record<string, string>, name: string) => (comma.has(name) ? fromDecimalComma(v[name] ?? '') : (v[name] ?? ''));
  const t = typedRows(s, [values], cellOf);
  const made = new Set((s.made ?? []).map((x) => x.name));
  const enc = encodeFeatures(t, s);
  const { raw, contrib, expected } = run(engine, m, enc, true);
  const cls = predictedClass(s, raw, 0, expected);
  const amounts = amountsOf(s, contrib!, 0, enc.cols, expected, cls);
  const reasons: Reason[] = s.features
    .map((f, i) => ({ name: f.name, value: (values[f.name] ?? (made.has(f.name) ? t.columns[i]![0]! : '')).trim(), amount: amounts[i] ?? 0 }))
    .sort((a, b) => Math.abs(b.amount) - Math.abs(a.amount));
  const unusable = s.features
    .filter((f, i) => (values[f.name] ?? '').trim() !== '' && Number.isNaN(enc.x[i]!) && !isMissing(values[f.name] ?? ''))
    .map((f) => f.name);
  if (s.task === 'regression') {
    return { task: s.task, prediction: formatValue(raw[0]!), probability: null, reasons, unusable, ...(s.likely ? { likely: likelyAt(s.likely, raw[0]!) } : {}) };
  }
  if (s.task === 'multilabel') {
    const names = labelNames(s);
    const chances = names.map((label, k) => ({ label, chance: raw[k]!, given: raw[k]! >= LABEL_FROM })).sort((a, b) => b.chance - a.chance);
    const given = names.filter((_, k) => raw[k]! >= LABEL_FROM);
    return { task: s.task, prediction: given.join(', '), probability: null, chances, reasonsFor: names[cls] ?? '', reasons, unusable };
  }
  const p = s.task === 'binary' ? (cls === 1 ? raw[0]! : 1 - raw[0]!) : raw[cls]!;
  const cut = s.task === 'binary' && s.threshold !== undefined ? { cut: { label: s.classLabels[1] ?? '', chance: raw[0]!, from: s.threshold } } : {};
  return { task: s.task, prediction: s.classLabels[cls] ?? '', probability: p, reasons, unusable, ...cut };
}

/** The file's true answers where it has them: one model, one answer per row, enough rows. */
function truthOf(t: Table, s: Schema, raw: Float64Array, expected: number): Truth | null {
  if (s.task === 'multilabel' || s.forecast || !t.headers.includes(s.target)) return null;
  let e;
  try {
    e = encodeTraining(t, s);
  } catch {
    return null;
  }
  if (!e.source || e.rows < FILE_CHECK_MIN_ROWS) return null;
  if (s.task !== 'regression' && new Set(e.y).size < 2) return null;
  const pred = new Float64Array(e.rows * expected);
  e.source.forEach((row, i) => {
    for (let k = 0; k < expected; k++) pred[i * expected + k] = raw[row * expected + k]!;
  });
  return { source: e.source, y: e.y, pred, task: s.task, numOutputs: expected };
}

export function predictTable(engine: Engine, m: ModelFile, t: Table, opts: { reasons?: boolean; onTruth?: (truth: Truth | null) => void } = {}): PredictionResult {
  const s = m.schema;
  applyMade(t, s.made);
  const enc = encodeFeatures(t, s);
  const { raw, contrib, expected } = run(engine, m, enc, opts.reasons === true);
  const drift = driftOf(s, enc);
  const truth = truthOf(t, s, raw, expected);
  opts.onTruth?.(truth);

  let added: string[];
  const cells: string[][] = [];
  if (s.task === 'regression' && s.likely) {
    // Next to the answer: the range it likely lies in.
    added = ['prediction', LIKELY_FROM, LIKELY_TO];
    for (let r = 0; r < enc.rows; r++) cells.push([formatValue(raw[r]!), ...likelyAt(s.likely, raw[r]!).map(formatValue)]);
  } else if (s.task === 'regression') {
    added = ['prediction'];
    for (let r = 0; r < enc.rows; r++) cells.push([formatValue(raw[r]!)]);
  } else if (s.task === 'binary') {
    added = ['prediction', `chance of ${s.classLabels[1] ?? ''}`];
    for (let r = 0; r < enc.rows; r++) {
      const p = raw[r]!;
      cells.push([(p >= thresholdOf(s) ? s.classLabels[1] : s.classLabels[0]) ?? '', formatProbability(p)]);
    }
  } else if (s.task === 'multilabel') {
    const src = s.labelSource;
    if (src?.kind === 'columns') {
      // One answer column per predicted column, in that column's own words.
      added = [...src.columns.map((c) => `prediction_${c}`), ...src.columns.map((c) => `probability_${c}`)];
      for (let r = 0; r < enc.rows; r++) {
        const p = Array.from({ length: expected }, (_, k) => raw[r * expected + k]!);
        cells.push([...p.map((v, k) => src.values[k]?.[v >= LABEL_FROM ? 1 : 0] ?? ''), ...p.map(formatProbability)]);
      }
    } else {
      const joiner = src?.kind === 'cell' ? src.separator : ';';
      added = ['prediction', ...s.classLabels.map((l) => `probability_${l}`)];
      for (let r = 0; r < enc.rows; r++) {
        const p = Array.from({ length: expected }, (_, k) => raw[r * expected + k]!);
        cells.push([s.classLabels.filter((_, k) => p[k]! >= LABEL_FROM).join(joiner), ...p.map(formatProbability)]);
      }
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
      const cls = predictedClass(s, raw, r, expected);
      const why = reasonsCell(s, amountsOf(s, contrib, r, enc.cols, expected, cls));
      // Several labels: the reasons are about the likeliest label, so name it.
      cells[r]!.push(s.task === 'multilabel' && why !== '' ? `${s.classLabels[cls] ?? ''}: ${why}` : why);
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
    added: names,
    rows: enc.rows,
    unseenCategories: enc.unseenCategories,
    unparsedNumbers: enc.unparsedNumbers,
    probabilityOf: s.task === 'binary' ? (s.classLabels[1] ?? null) : null,
    ...(drift ? { drift } : {}),
    ...(truth ? { checked: { target: s.target, rows: truth.y.length, ...evaluate(s.task, [{ y: truth.y, pred: truth.pred }], expected), columns: headers.filter((h) => h !== s.target) } } : {}),
  };
}

/** Series drawn at most, and how much of each history is shown before its forecast. */
const SERIES_DRAWN = 6;
const HISTORY_DRAWN = 90;

/** One library's models of a forecasting file, one per look-ahead (or the single one of an older file). */
function stepTexts(text: string, steps: number, listed: boolean): string[] {
  return listed ? modelList(text, steps) : [text];
}

/** Whether each history will be higher, or how far it will move, by the last date looked ahead to. */
function outlook(engine: Engine, m: ModelFile, t: Table): PredictionResult {
  const s = m.schema;
  const spec = s.forecast!;
  const { tables, futures, series, dropped, gaps, filled, short } = futureRows(t, s);
  const enc = encodeFeatures(tables[0]!, s);
  const { raw } = run(engine, m, enc, false);
  const like = historyRows(t, s);
  const drift = like && like.rows > 0 ? driftOf(s, encodeFeatures(like, s)) : null;
  const several = spec.series !== null;
  const last = futures.filter((f) => f.k === spec.horizon);
  const answers = last.map((f) => {
    const own = series.find((x) => x.key === f.series)!;
    const v = raw[f.row]!;
    const up = v >= thresholdOf(s);
    return {
      name: several ? f.series : null, now: isoDate(own.days[own.days.length - 1]!), level: own.y[own.y.length - 1]!, when: isoDate(f.day),
      answer: spec.what === 'direction' ? (s.classLabels[up ? 1 : 0] ?? '') : formatValue(Math.max(0, v)),
      chance: spec.what === 'direction' ? v : null, size: spec.what === 'swing' ? Math.max(0, v) : null,
    };
  });
  const unit = spec.scaled ? ' (%)' : '';
  const added = spec.what === 'direction' ? [`${s.target} will be`, `chance of ${s.classLabels[1] ?? ''}`] : [`${s.target} moves by${unit}`];
  const fields = [...(several ? [spec.series!] : []), 'from', spec.date, ...added];
  const data = answers.map((a) => [...(several ? [a.name ?? ''] : []), a.now, a.when, a.answer, ...(a.chance === null ? [] : [formatProbability(a.chance)])]);
  return {
    csv: Papa.unparse({ fields, data }, { delimiter: ',', newline: '\n', header: true }),
    added, rows: answers.length, unseenCategories: enc.unseenCategories, unparsedNumbers: 0, probabilityOf: null,
    forecast: {
      target: s.target, ahead: stepWords(spec.step, spec.horizon), seriesCount: answers.length, dropped, gaps, filled, short,
      known: spec.known ?? [], blind: last.filter((f) => f.blind).length, series: [], ...(spec.fill === 'zero' ? { zero: true } : {}),
      outlook: { what: spec.what!, percent: spec.scaled === true, answers },
    },
    ...(drift ? { drift } : {}),
  };
}

/** The moments after the end of the history in `t`, per series: a CSV of them, and what to draw. */
export function forecastNext(engine: Engine, m: ModelFile, t: Table): PredictionResult {
  const s = m.schema;
  const spec = s.forecast;
  if (!spec) throw new DataError('This model does not forecast.');
  applyMade(t, s.made);
  if (spec.what) return outlook(engine, m, t);
  const steps = stepsOf(spec);
  const listed = spec.steps !== undefined && spec.steps.length > 0;
  const { tables, futures, series, dropped, gaps, filled, short } = futureRows(t, s);
  // Does this history still look like the one the model learned from?
  const like = historyRows(t, s);
  const drift = like && like.rows > 0 ? driftOf(s, encodeFeatures(like, s)) : null;
  const main = stepTexts(m.nativeModel, steps.length, listed);
  const other = m.blend ? stepTexts(m.blend.nativeModel, steps.length, listed) : null;
  let unseen = 0;
  // The change each look-ahead's model expects for its rows.
  const changes = tables.map((table, i): Float64Array => {
    if (table.rows === 0) return new Float64Array(0);
    const enc = encodeFeatures(table, s);
    unseen += enc.unseenCategories;
    const ask = (name: ModelFile['engine'], text: string): Float64Array => {
      const data = engine.createDataset(name, enc.x, enc.rows, enc.cols, null, enc.catIdx);
      try {
        const booster = engine.loadBooster(name, text);
        try {
          return booster.predict(data);
        } finally {
          booster.free();
        }
      } finally {
        data.free();
      }
    };
    const a = ask(m.engine, main[i]!);
    // Each look-ahead mixes the two libraries in the share that suited it.
    const out = other && m.blend ? mix(a, ask(m.blend.engine, other[i]!), steps[i]?.weight ?? m.blend.weight) : a;
    if (out.length !== table.rows || out.some((v) => !Number.isFinite(v))) {
      throw new DataError('The model produced a prediction that is not a number, so no result was written. The model file may be damaged.');
    }
    const keep = steps[i]?.keep ?? 1;
    return keep === 1 ? out : out.map((v) => v * keep);
  });
  const bandOf = (f: Future): [number, number] | null => steps[f.model]?.bands?.[f.series] ?? steps[f.model]?.band ?? null;
  const anyBand = futures.some((f) => bandOf(f) !== null);
  const several = spec.series !== null;
  const fields = [...(several ? [spec.series!] : []), spec.date, s.target, ...(anyBand ? [`${s.target} (low)`, `${s.target} (high)`] : [])];
  const data: string[][] = [];
  const next = new Map<string, ForecastView['series'][number]['next']>();
  let blind = 0;
  for (const f of futures) {
    const value = f.base + changes[f.model]![f.row]!;
    const band = bandOf(f);
    const low = band ? value + band[0] : null;
    const high = band ? value + band[1] : null;
    if (f.blind) blind++;
    data.push([...(several ? [f.series] : []), isoDate(f.day), formatValue(value), ...(anyBand ? [low === null ? '' : formatValue(low), high === null ? '' : formatValue(high)] : [])]);
    let list = next.get(f.series);
    if (!list) next.set(f.series, (list = []));
    list.push({ when: isoDate(f.day), value, low, high });
  }
  const drawn = series
    .filter((x) => next.has(x.key))
    .sort((a, b) => b.y.length - a.y.length)
    .slice(0, SERIES_DRAWN)
    .map((x) => {
      const from = Math.max(0, x.y.length - Math.max(HISTORY_DRAWN, 3 * spec.horizon));
      return {
        name: several ? x.key : null,
        history: x.y.slice(from).map((value, i) => ({ when: isoDate(x.days[from + i]!), value })),
        next: next.get(x.key)!,
      };
    });
  return {
    csv: Papa.unparse({ fields, data }, { delimiter: ',', newline: '\n', header: true }),
    rows: futures.length,
    unseenCategories: unseen,
    unparsedNumbers: 0,
    probabilityOf: null,
    forecast: {
      target: s.target, ahead: stepWords(spec.step, spec.horizon), seriesCount: next.size, dropped, gaps, filled, short,
      known: spec.known ?? [], blind, series: drawn, ...(spec.fill === 'zero' ? { zero: true } : {}),
    },
    ...(drift ? { drift } : {}),
  };
}
