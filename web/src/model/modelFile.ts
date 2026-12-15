import { HOLIDAY_COUNTRIES } from '../data/holidays';
import type { FeatureSpec, Schema, Seen } from '../data/encode';
import { sourcesOf, takesTwo, type Made, type MadeKind, MADE_WORDS } from '../data/recipe';
import type { ForecastSpec, StepModel } from '../data/forecast';
import type { DateOrder, Reading } from '../data/reading';
import { isLikelyRange, type LikelyRange } from '../tuner/likely';
import type { Calibration, Scores } from '../tuner/metrics';
import type { Params } from '../tuner/spaces';
import type { EngineResult } from '../tuner/tune';
import type { EngineName, Task } from '../types';

export interface ModelFile {
  format: 'fasttree-model';
  /** 1: one model, or a blend of two. 2: also `members`. */
  formatVersion: 1 | 2;
  engine: EngineName;
  engineVersion: string;
  schema: Schema;
  params: Params;
  rounds: number;
  scores: Scores;
  createdAt: string;
  nativeModel: string;
  /**
   * A second model whose answers are mixed with this one's: `weight` is the share of the main
   * model (0..1), the rest is this one's.
   */
  blend?: BlendPart;
  /**
   * Version 2 only: several models of one task whose answers are added up as weight x answer (weights
   * add up to 1), e.g. the same settings trained with different seeds. `members[0]` is `nativeModel`.
   * Not combined with `blend` or a forecast.
   */
  members?: ModelMember[];
}

export interface ModelMember { engine: EngineName; text: string; weight: number }

export interface BlendPart {
  engine: EngineName; engineVersion: string; nativeModel: string; params: Params; rounds: number; weight: number;
  /** Several categories or labels: the main model's share for each one; `weight` is then their average. */
  weights?: number[];
}

export class ModelFileError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelFileError';
  }
}

/** `seeds`: texts of the same model trained with other seeds; with any, the file is version 2 and averages them all equally. */
export function buildModelFile(r: EngineResult, s: Schema, createdAt: string, blend?: BlendPart, seeds: string[] = []): ModelFile {
  const n = seeds.length + 1;
  return {
    ...(blend ? { blend } : {}),
    ...(seeds.length > 0 && !blend ? { members: [r.modelText, ...seeds].map((text): ModelMember => ({ engine: r.engine, text, weight: 1 / n })) } : {}),
    format: 'fasttree-model',
    formatVersion: seeds.length > 0 && !blend ? 2 : 1,
    engine: r.engine,
    engineVersion: r.version,
    schema: s,
    params: r.params,
    rounds: r.rounds,
    scores: r.scores,
    createdAt,
    nativeModel: r.modelText,
  };
}

const NOT_FASTTREE = 'This file is not a fasttree model. Choose a file that was saved from fasttree (its name ends in .fasttree.json).';
const bad = (what: string) => new ModelFileError(`This fasttree model file is damaged: ${what} Save the model again from fasttree and retry.`);

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v);
const isStr = (v: unknown): v is string => typeof v === 'string';
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const TASKS: Task[] = ['regression', 'binary', 'multiclass', 'multilabel'];

function parseFeature(v: unknown, index: number): FeatureSpec {
  if (!isObj(v) || !isStr(v.name) || v.name === '') throw bad(`feature number ${index + 1} has no name.`);
  const name = v.name;
  const typical = isStr(v.typical) ? { typical: v.typical } : {};
  // How the training rows were spread: used only to compare later files, so a broken note is dropped, not fatal.
  const seenOf = (bins: number | null): { seen?: Seen } => {
    const x = v.seen;
    if (!isObj(x) || !Array.isArray(x.shares) || !x.shares.every(isNum)) return {};
    const edges = Array.isArray(x.edges) && x.edges.every(isNum) ? [...(x.edges as number[])] : null;
    const own = isNum(x.own) ? { own: x.own } : {};
    const want = bins === null ? (edges ? edges.length + 2 : -1) : bins + 1;
    if (x.shares.length !== want) return {};
    return { seen: { ...(bins === null && edges ? { edges } : {}), shares: [...(x.shares as number[])], ...own } };
  };
  if (v.kind === 'numeric') return { name, kind: 'numeric', ...typical, ...seenOf(null) };
  if (v.kind === 'categorical') {
    if (!Array.isArray(v.categories) || !v.categories.every(isStr)) throw bad(`the list of values for the column "${name}" is missing.`);
    return { name, kind: 'categorical', categories: [...(v.categories as string[])], ...typical, ...seenOf(v.categories.length) };
  }
  throw bad(`the column "${name}" is neither numeric nor categorical.`);
}

function parseSchema(v: unknown): Schema {
  if (!isObj(v)) throw bad('the description of the data columns is missing.');
  if (!isStr(v.target)) throw bad('the name of the target column is missing.');
  if (!isStr(v.task) || !TASKS.includes(v.task as Task)) throw bad('the prediction task (regression, binary, multiclass or multilabel) is missing or unknown.');
  const task = v.task as Task;
  if (!Array.isArray(v.classLabels) || !v.classLabels.every(isStr)) throw bad('the list of class labels is missing.');
  if (task !== 'regression' && v.classLabels.length === 0) throw bad('the list of class labels is empty.');
  if (task === 'binary' && v.classLabels.length !== 2) throw bad('a two-answer model must have exactly two class labels.');
  if (!Array.isArray(v.features) || v.features.length === 0) throw bad('the list of feature columns is missing or empty.');
  const features = v.features.map(parseFeature);
  const seen = new Set<string>();
  for (const f of features) {
    if (seen.has(f.name)) throw bad(`the feature column "${f.name}" is listed more than once.`);
    seen.add(f.name);
  }
  const reading = parseReading(v.reading);
  const classLabels = [...(v.classLabels as string[])];
  let threshold: number | null = null;
  if (v.threshold !== undefined) {
    if (task !== 'binary' || !isNum(v.threshold) || v.threshold <= 0 || v.threshold >= 1) throw bad('the cut-off between the two answers is not valid.');
    threshold = v.threshold;
  }
  const labelSource = task === 'multilabel' ? parseLabelSource(v.labelSource, classLabels) : null;
  return {
    target: v.target, task, classLabels, features,
    ...(reading ? { reading } : {}),
    ...(v.made !== undefined ? { made: parseMade(v.made) } : {}),
    ...(threshold !== null ? { threshold } : {}),
    ...(v.balanced === true ? { balanced: true } : {}),
    ...(labelSource ? { labelSource } : {}),
    ...(v.forecast !== undefined ? { forecast: parseForecast(v.forecast, task) } : {}),
    ...(v.calibration !== undefined ? { calibration: parseCalibration(v.calibration, task) } : {}),
    ...(v.calibrations !== undefined ? { calibrations: parseCalibrations(v.calibrations, task, v.classLabels.length) } : {}),
    ...(v.monotone !== undefined ? { monotone: parseMonotone(v.monotone, features) } : {}),
    // Only a side note to each answer: one that cannot be used is dropped, not fatal.
    ...(task === 'regression' && v.forecast === undefined && isLikelyRange(v.likely) ? { likely: likelyOf(v.likely) } : {}),
  };
}

function likelyOf(r: LikelyRange): LikelyRange {
  return { cover: r.cover, plus: r.plus, times: r.times, rows: r.rows, ...(r.floor !== undefined ? { floor: r.floor } : {}) };
}

function parseMade(v: unknown): Made[] {
  const wrong = () => bad('the notes on the columns worked out from others are not valid.');
  if (!Array.isArray(v)) throw wrong();
  return v.map((x: unknown): Made => {
    if (!isObj(x) || !isStr(x.name) || x.name === '' || !isStr(x.kind) || !(x.kind in MADE_WORDS) || !isStr(x.a)) throw wrong();
    const kind = x.kind as MadeKind;
    if (takesTwo(kind)) {
      if (!isStr(x.b)) throw wrong();
      return { name: x.name, kind, a: x.a, b: x.b };
    }
    if (kind === 'contains') {
      if (!isStr(x.text)) throw wrong();
      return { name: x.name, kind, a: x.a, text: x.text };
    }
    return { name: x.name, kind, a: x.a };
  });
}

function parseCalibration(v: unknown, task: Task): Calibration {
  if (task !== 'binary' || !isObj(v) || !isNum(v.a) || !isNum(v.b) || v.a <= 0) throw bad('the correction of its chances is not valid.');
  return { a: v.a, b: v.b };
}

function parseCalibrations(v: unknown, task: Task, n: number): (Calibration | null)[] {
  const wrong = () => bad('the correction of its chances is not valid.');
  if ((task !== 'multiclass' && task !== 'multilabel') || !Array.isArray(v) || v.length !== n) throw wrong();
  return v.map((x: unknown) => {
    if (x === null) return null;
    if (!isObj(x) || !isNum(x.a) || !isNum(x.b) || x.a <= 0) throw wrong();
    return { a: x.a, b: x.b };
  });
}

function parseMonotone(v: unknown, features: FeatureSpec[]): Record<string, 1 | -1> {
  const names = new Set(features.filter((f) => f.kind === 'numeric').map((f) => f.name));
  if (!isObj(v) || !Object.entries(v).every(([k, d]) => names.has(k) && (d === 1 || d === -1))) throw bad('the notes on the directions it must keep to are not valid.');
  return { ...(v as Record<string, 1 | -1>) };
}

function parseForecast(v: unknown, task: Task): ForecastSpec {
  const wrong = () => bad('the notes on how it forecasts are not valid.');
  const whole = (x: unknown): x is number => isNum(x) && Number.isInteger(x) && x >= 0;
  const what = isObj(v) && (v.what === 'direction' || v.what === 'swing') ? v.what : null;
  if (task !== (what === 'direction' ? 'binary' : 'regression') || !isObj(v) || !isStr(v.date) || !(v.series === null || isStr(v.series))) throw wrong();
  if (!whole(v.horizon) || v.horizon < 1 || !ORDERS.includes(v.order as DateOrder)) throw wrong();
  const step = v.step;
  if (!isObj(step) || (step.unit !== 'day' && step.unit !== 'month' && step.unit !== 'weekday') || !whole(step.n) || step.n < 1) throw wrong();
  if (step.dom !== undefined && (step.unit !== 'month' || !whole(step.dom) || step.dom < 1 || step.dom > 31)) throw wrong();
  const list = (x: unknown, ok: (e: unknown) => boolean) => Array.isArray(x) && x.every(ok);
  if (!list(v.offsets, whole) || !list(v.windows, whole) || !list(v.carried, isStr) || !list(v.calendar, isStr)) throw wrong();
  let band: [number, number] | null = null;
  if (v.band !== undefined) {
    if (!Array.isArray(v.band) || v.band.length !== 2 || !v.band.every(isNum)) throw wrong();
    band = [v.band[0] as number, v.band[1] as number];
  }
  const pairOk = (x: unknown): x is [number, number] => Array.isArray(x) && x.length === 2 && x.every(isNum);
  const bandsOf = (x: unknown): Record<string, [number, number]> | null => {
    if (x === undefined) return null;
    if (!isObj(x) || !Object.values(x).every(pairOk)) throw wrong();
    return Object.fromEntries(Object.entries(x).map(([k, p]) => [k, [(p as number[])[0]!, (p as number[])[1]!]]));
  };
  const bands = bandsOf(v.bands);
  let steps: StepModel[] | null = null;
  if (v.steps !== undefined) {
    if (!Array.isArray(v.steps) || v.steps.length === 0) throw wrong();
    steps = v.steps.map((x): StepModel => {
      if (!isObj(x) || !whole(x.horizon) || x.horizon < 1 || (x.band !== undefined && !pairOk(x.band))) throw wrong();
      if (x.weight !== undefined && (!isNum(x.weight) || x.weight < 0 || x.weight > 1)) throw wrong();
      if (x.keep !== undefined && (!isNum(x.keep) || x.keep < 0 || x.keep > 1)) throw wrong();
      const own = bandsOf(x.bands);
      return { horizon: x.horizon, ...(x.band !== undefined ? { band: [x.band[0], x.band[1]] } : {}), ...(own ? { bands: own } : {}), ...(x.weight !== undefined ? { weight: x.weight } : {}), ...(x.keep !== undefined ? { keep: x.keep } : {}) };
    });
    // Nearest first, and the last one reaches as far as the model says it looks.
    if (steps.some((x, i) => i > 0 && x.horizon <= steps![i - 1]!.horizon) || steps[steps.length - 1]!.horizon !== v.horizon) throw wrong();
  }
  if (v.known !== undefined && !list(v.known, isStr)) throw wrong();
  return {
    date: v.date, series: v.series, horizon: v.horizon, order: v.order as DateOrder,
    step: step.unit === 'weekday' ? { unit: 'weekday', n: 1 } : step.unit === 'month' && step.dom !== undefined ? { unit: 'month', n: step.n, dom: step.dom as number } : { unit: step.unit, n: step.n },
    ...(v.relative === true ? { relative: true } : {}),
    ...(v.scaled === true ? { scaled: true } : {}),
    ...(what ? { what } : {}),
    ...(v.fill === 'zero' ? { fill: 'zero' as const } : {}),
    ...(isStr(v.holidays) && HOLIDAY_COUNTRIES[v.holidays] !== undefined ? { holidays: v.holidays } : {}),
    offsets: [...(v.offsets as number[])], windows: [...(v.windows as number[])], carried: [...(v.carried as string[])], calendar: [...(v.calendar as string[])],
    ...(band ? { band } : {}),
    ...(bands ? { bands } : {}),
    ...(Array.isArray(v.known) && v.known.length > 0 ? { known: [...(v.known as string[])] } : {}),
    ...(v.grid === true ? { grid: true } : {}),
    ...(steps ? { steps } : {}),
  };
}

function parseLabelSource(v: unknown, classLabels: string[]): NonNullable<Schema['labelSource']> {
  const wrong = () => bad('the note on where the labels come from is missing or not valid.');
  if (!isObj(v)) throw wrong();
  if (v.kind === 'cell') {
    if (!isStr(v.separator) || v.separator === '') throw wrong();
    return { kind: 'cell', separator: v.separator };
  }
  if (v.kind !== 'columns' || !Array.isArray(v.columns) || !v.columns.every(isStr) || !Array.isArray(v.values)) throw wrong();
  if (v.columns.length !== classLabels.length || v.values.length !== classLabels.length) throw wrong();
  const values = v.values.map((pair): [string, string] => {
    if (!Array.isArray(pair) || pair.length !== 2 || !isStr(pair[0]) || !isStr(pair[1])) throw wrong();
    return [pair[0], pair[1]];
  });
  return { kind: 'columns', columns: [...(v.columns as string[])], values };
}

const ORDERS: DateOrder[] = ['ymd', 'dmy', 'mdy'];

/** Optional: files saved before dates and decimal commas were read have none. */
function parseReading(v: unknown): Reading | null {
  if (v === undefined) return null;
  if (!isObj(v) || !Array.isArray(v.decimalComma) || !v.decimalComma.every(isStr) || !isObj(v.dates)) {
    throw bad('the notes on how the columns are read are not valid.');
  }
  const dates: Reading['dates'] = {};
  for (const [name, order] of Object.entries(v.dates)) {
    if (!ORDERS.includes(order as DateOrder)) throw bad(`the date order of the column "${name}" is unknown.`);
    dates[name] = order as DateOrder;
  }
  return { decimalComma: [...(v.decimalComma as string[])], dates };
}

function parseScores(v: unknown): Scores {
  if (!isObj(v) || !isNum(v.tuning)) throw bad('the model scores are missing.');
  const out: Scores = { tuning: v.tuning };
  for (const k of ['mae', 'r2', 'accuracy', 'auc'] as const) {
    const x = v[k];
    if (x === undefined) continue;
    if (!isNum(x)) throw bad(`the score "${k}" is not a number.`);
    out[k] = x;
  }
  return out;
}

export function parseModelFile(text: string): ModelFile {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new ModelFileError('This file could not be read. It is cut off or is not a valid fasttree model file. Download the model again and retry.');
  }
  if (!isObj(raw) || raw.format !== 'fasttree-model') throw new ModelFileError(NOT_FASTTREE);
  if (typeof raw.formatVersion === 'number' && raw.formatVersion > 2) {
    throw new ModelFileError('This model file was made by a newer version of fasttree. Update fasttree, or open the file with the version that made it.');
  }
  if (raw.formatVersion !== 1 && raw.formatVersion !== 2) throw new ModelFileError(NOT_FASTTREE);
  if (raw.engine !== 'xgboost' && raw.engine !== 'lightgbm') throw bad('the engine (xgboost or lightgbm) is missing or unknown.');
  if (!isStr(raw.engineVersion)) throw bad('the engine version is missing.');
  const schema = parseSchema(raw.schema);
  if (!isObj(raw.params) || !Object.values(raw.params).every(isNum)) throw bad('the model settings are missing or are not numbers.');
  if (typeof raw.rounds !== 'number' || !Number.isInteger(raw.rounds) || raw.rounds < 1) throw bad('the number of boosting rounds is missing or invalid.');
  const scores = parseScores(raw.scores);
  if (!isStr(raw.createdAt)) throw bad('the creation date is missing.');
  if (!isStr(raw.nativeModel) || raw.nativeModel === '') throw bad('the trained model itself is missing.');
  // Several labels, and a forecast with several look-aheads, hold a list of models.
  const listOf = (text: string, n: number, what: string): void => {
    let list: unknown = null;
    try {
      list = JSON.parse(text);
    } catch {
      // reported below
    }
    if (!Array.isArray(list) || list.length !== n || !list.every((t) => isStr(t) && t !== '')) throw bad(`it does not hold one trained model per ${what}.`);
  };
  const many = schema.task === 'multilabel' ? { n: schema.classLabels.length, what: 'label' } : schema.forecast?.steps ? { n: schema.forecast.steps.length, what: 'look-ahead' } : null;
  if (many) listOf(raw.nativeModel, many.n, many.what);
  let blend: BlendPart | null = null;
  if (raw.blend !== undefined) {
    const b = raw.blend;
    if (!isObj(b) || (b.engine !== 'xgboost' && b.engine !== 'lightgbm') || !isStr(b.engineVersion) || !isStr(b.nativeModel) || b.nativeModel === '') throw bad('the second model of the mix is missing.');
    if (!isObj(b.params) || !Object.values(b.params).every(isNum) || !isNum(b.rounds) || !isNum(b.weight) || b.weight <= 0 || b.weight >= 1) throw bad('the second model of the mix is not valid.');
    if (many) listOf(b.nativeModel, many.n, many.what);
    if (b.weights !== undefined && (!Array.isArray(b.weights) || b.weights.length !== schema.classLabels.length || !b.weights.every((w) => isNum(w) && w >= 0 && w <= 1))) throw bad('the second model of the mix is not valid.');
    blend = { engine: b.engine, engineVersion: b.engineVersion, nativeModel: b.nativeModel, params: { ...(b.params as Params) }, rounds: b.rounds, weight: b.weight, ...(b.weights !== undefined ? { weights: [...(b.weights as number[])] } : {}) };
  }
  let members: ModelMember[] | null = null;
  if (raw.members !== undefined) {
    const wrong = () => bad('the list of models to average is not valid.');
    const list = raw.members;
    if (raw.formatVersion !== 2 || blend || schema.forecast || !Array.isArray(list) || list.length < 2) throw wrong();
    members = list.map((x: unknown): ModelMember => {
      if (!isObj(x) || (x.engine !== 'xgboost' && x.engine !== 'lightgbm') || !isStr(x.text) || x.text === '' || !isNum(x.weight) || x.weight <= 0 || x.weight > 1) throw wrong();
      if (many) listOf(x.text, many.n, many.what);
      return { engine: x.engine, text: x.text, weight: x.weight };
    });
    if (members[0]!.text !== raw.nativeModel || members[0]!.engine !== raw.engine || Math.abs(members.reduce((n, x) => n + x.weight, 0) - 1) > 1e-6) throw wrong();
  } else if (raw.formatVersion === 2) throw bad('the list of models to average is missing.');
  return {
    format: 'fasttree-model',
    formatVersion: raw.formatVersion,
    engine: raw.engine,
    engineVersion: raw.engineVersion,
    schema,
    params: { ...(raw.params as Params) },
    rounds: raw.rounds,
    scores,
    createdAt: raw.createdAt,
    nativeModel: raw.nativeModel,
    ...(blend ? { blend } : {}),
    ...(members ? { members } : {}),
  };
}

function safeTarget(m: ModelFile): string {
  const t = m.schema.target.replace(/[^A-Za-z0-9_-]/g, '_');
  return t === '' ? 'model' : t;
}

export function modelFileName(m: ModelFile): string {
  return `${safeTarget(m)}-${m.blend ? 'mix' : m.engine}.fasttree.json`;
}

export function rawModelDownload(m: ModelFile): { filename: string; text: string; note: string } {
  const several = m.schema.task === 'multilabel';
  const stepped = m.schema.forecast?.steps;
  const filename = m.blend || m.members
    ? `${safeTarget(m)}.mix.json`
    : several
      ? `${safeTarget(m)}.${m.engine}-labels.json`
      : stepped
        ? `${safeTarget(m)}.${m.engine}-steps.json`
        : `${safeTarget(m)}.${m.engine === 'xgboost' ? 'xgboost.json' : 'lightgbm.txt'}`;
  const lines: string[] = [`Feature columns, in the order the model expects (numbered from 0):`];
  m.schema.features.forEach((f, i) => {
    lines.push(`${i}: ${f.name} (${f.kind})`);
  });
  const cats = m.schema.features.filter((f) => f.kind === 'categorical');
  if (cats.length > 0) {
    lines.push('', 'Categorical features are passed as numeric codes (value → code):');
    for (const f of cats) {
      lines.push(`${f.name}: ${(f.categories ?? []).map((c, i) => `${c} → ${i}`).join(', ')}`);
    }
  }
  lines.push('', 'Missing values must be passed as NaN.');
  const reading = m.schema.reading;
  if (reading && reading.decimalComma.length > 0) {
    lines.push('', `These columns were written with a decimal comma and read as ordinary numbers (3,5 is 3.5): ${reading.decimalComma.join(', ')}`);
  }
  for (const made of m.schema.made ?? []) {
    lines.push('', `"${made.name}" is worked out from ${sourcesOf(made).map((x) => `"${x}"`).join(' and ')}: ${made.kind === 'contains' ? `1 when the text has "${made.text}" in it, else 0` : MADE_WORDS[made.kind]}.`);
  }
  for (const [name, order] of Object.entries(reading?.dates ?? {})) {
    lines.push('', `The columns "${name} (year)", "(month)", "(day)" and "(weekday)" come from the date column "${name}", read as ${order.split('').join('-')} (y = year, m = month, d = day). Weekday: Monday = 1 … Sunday = 7.`);
  }
  if (several) {
    lines.push(
      '', `This file is a JSON list of ${m.schema.classLabels.length} ${m.engine === 'xgboost' ? 'XGBoost' : 'LightGBM'} models as text, one per label, in this order:`,
    );
    m.schema.classLabels.forEach((c, i) => lines.push(`${i}: ${c}`));
    lines.push('', 'Load each list entry as its own model (json.load the file, then load each string). Each one outputs the probability that a row has its label; a label is given from 0.5 on.');
    const src = m.schema.labelSource;
    if (src?.kind === 'columns') {
      lines.push('', 'Each label is a column; probability is the chance of the second value:');
      src.columns.forEach((c, i) => lines.push(`${c}: ${src.values[i]?.[0] ?? ''} / ${src.values[i]?.[1] ?? ''}`));
    }
  } else if (m.schema.task !== 'regression') {
    lines.push('', 'Class labels in index order:');
    m.schema.classLabels.forEach((c, i) => lines.push(`${i}: ${c}`));
  }
  if (m.schema.task === 'binary') {
    const label = m.schema.classLabels[1] ?? '';
    lines.push('', `The model outputs the probability of class 1, "${label}".`, `The "chance of ${label}" column is the model's probability of "${label}".`);
    if (m.schema.threshold !== undefined) lines.push(`fasttree answers "${label}" from a probability of ${m.schema.threshold} on (a cut-off chosen by hand).`);
  }
  const f = m.schema.forecast;
  if (f?.what) {
    lines.push(
      '', `This model looks ${f.horizon} steps ahead and says ${f.what === 'direction' ? `whether "${m.schema.target}" will then be higher than now` : `how far "${m.schema.target}" will have moved by then, either way${f.scaled ? ', in percent' : ''}`}.`,
      `Its columns are built from the history as of now: earlier values and averages minus the value now${f.scaled ? ', divided by the value now' : ''}.`,
    );
  } else if (f) {
    lines.push(
      '', `This is a forecasting model. It looks ${f.horizon} steps ahead and outputs the CHANGE of "${m.schema.target}" since ${f.horizon} steps before the moment it forecasts: add that earlier value to get the forecast.`,
      'Its columns are built from the history, per series in date order:',
      f.relative
        ? `"${m.schema.target}, N back": the value N steps before, MINUS the value ${f.horizon} steps before. "average of W up to ${f.horizon} back": the mean of the W values ending ${f.horizon} steps before, minus that same value. "change over 1 up to ${f.horizon} back": the value ${f.horizon} steps before minus the one before it.`
        : `"${m.schema.target}, N back": the value N steps before. "average of W up to ${f.horizon} back": the mean of the W values ending ${f.horizon} steps before. "change over 1 up to ${f.horizon} back": that value minus the one before it.`,
      `"X, ${f.horizon} back": another column as it was ${f.horizon} steps before. Calendar columns are those of the forecast date itself.`,
    );
  }
  if (f?.known && f.known.length > 0) lines.push(`"X, known ahead": a column as it is on the forecast date itself (${f.known.join(', ')}).`);
  if (f?.grid) lines.push(f.fill === 'zero' ? 'Steps follow the calendar: a missing date counts as a step with the value 0.' : 'Steps follow the calendar: a missing date counts as a step and takes the value before it.');
  if (f?.holidays) lines.push(`"public holiday": 1 when the forecast date is a public holiday in ${HOLIDAY_COUNTRIES[f.holidays] ?? f.holidays} (or the day off given for one), else 0. "days to the next public holiday": 0 on one, at most 30.`);
  if (stepped) {
    lines.push(
      '', `This file is a JSON list of ${stepped.length} models as text, one per look-ahead, in this order: ${stepped.map((x) => x.horizon).join(', ')} steps.`,
      'Each is built as described above with its own look-ahead in place of the longest. A step in between uses the next one up.',
    );
    if (f?.steps?.some((x) => x.keep !== undefined)) {
      lines.push(`fasttree multiplies each model's output by this before adding it to the earlier value, as suited dates it had not learned from: ${f.steps.map((x) => x.keep ?? 1).join(', ')}.`);
    }
  }
  const cal = m.schema.calibration;
  if (cal) {
    lines.push('', `fasttree corrects the model's probability p so that it matches how often the answer is true: 1 / (1 + exp(-(${cal.a} * ln(p / (1 - p)) + ${cal.b}))). The cut-off applies to the corrected value.`);
  }
  const cals = m.schema.calibrations;
  if (cals) {
    lines.push(
      '', `fasttree corrects each ${m.schema.task === 'multilabel' ? 'label' : 'class'}'s probability p as 1 / (1 + exp(-(a * ln(p / (1 - p)) + b)))${m.schema.task === 'multiclass' ? ', then divides each row by its sum so that it adds up to 1 again' : ''}. In the order of the ${m.schema.task === 'multilabel' ? 'labels' : 'classes'} above, (a, b): ${cals.map((c) => (c ? `(${c.a}, ${c.b})` : 'none')).join(', ')}.`,
    );
  }
  if (m.schema.balanced) {
    lines.push('', cal
      ? 'Trained with rare answers weighted up (each answer counts the same in total): the raw probabilities lean towards rare answers; the correction above undoes that.'
      : 'Trained with rare answers weighted up (each answer counts the same in total), so the probabilities lean towards rare answers and are not true frequencies.');
  }
  const mono = Object.entries(m.schema.monotone ?? {});
  if (mono.length > 0) lines.push('', `Made to keep to a direction: ${mono.map(([name, d]) => `${name} (${d === 1 ? 'never lowers' : 'never raises'})`).join(', ')}.`);
  const likely = m.schema.likely;
  if (likely) {
    lines.push('', `fasttree gives each answer v a likely range, v - h to v + h with h = max(${likely.plus}, ${likely.times} * |v|)${likely.floor !== undefined ? `, never below ${likely.floor}` : ''}. It was measured on ${likely.rows} rows the model had not learned from, to hold ${Math.round(likely.cover * 100)}% of the true answers.`);
  }
  if (m.blend) {
    const names = { xgboost: 'XGBoost', lightgbm: 'LightGBM' };
    lines.push(
      '', `This is a mix of two models. The file is JSON: {"models": [{"engine", "weight", "model"}, ...]}. Give each model the same columns and add up weight x output: ${m.blend.weight} x ${names[m.engine]} + ${Number((1 - m.blend.weight).toPrecision(6))} x ${names[m.blend.engine]}.`,
      'Everything above (lists of models, the correction, the cut-off) applies to the mixed output.',
    );
    if (m.blend.weights) {
      lines.push(`Here each ${m.schema.task === 'multilabel' ? 'label' : 'class'} has a weight of its own for ${names[m.engine]} (the other model gets the rest), in their order above: ${m.blend.weights.join(', ')}.${m.schema.task === 'multiclass' ? ' Divide each row by its sum afterwards.' : ''}`);
    }
    const text = JSON.stringify({ models: [{ engine: m.engine, weight: m.blend.weight, model: m.nativeModel }, { engine: m.blend.engine, weight: 1 - m.blend.weight, model: m.blend.nativeModel }] });
    return { filename, text, note: lines.join('\n') };
  }
  if (m.members) {
    lines.push(
      '', `This is the average of ${m.members.length} models of the same kind (the same settings, trained with different seeds). The file is JSON: {"models": [{"engine", "weight", "model"}, ...]}. Give each model the same columns and add up weight x output.`,
      'Everything above (lists of models, the correction, the cut-off) applies to the averaged output.',
    );
    return { filename, text: JSON.stringify({ models: m.members.map((x) => ({ engine: x.engine, weight: x.weight, model: x.text })) }), note: lines.join('\n') };
  }
  return { filename, text: m.nativeModel, note: lines.join('\n') };
}
