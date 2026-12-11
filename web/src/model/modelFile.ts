import type { FeatureSpec, Schema } from '../data/encode';
import type { DateOrder, Reading } from '../data/reading';
import type { Scores } from '../tuner/metrics';
import type { Params } from '../tuner/spaces';
import type { EngineResult } from '../tuner/tune';
import type { EngineName, Task } from '../types';

export interface ModelFile {
  format: 'fasttree-model';
  formatVersion: 1;
  engine: EngineName;
  engineVersion: string;
  schema: Schema;
  params: Params;
  rounds: number;
  scores: Scores;
  createdAt: string;
  nativeModel: string;
}

export class ModelFileError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelFileError';
  }
}

export function buildModelFile(r: EngineResult, s: Schema, createdAt: string): ModelFile {
  return {
    format: 'fasttree-model',
    formatVersion: 1,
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
const TASKS: Task[] = ['regression', 'binary', 'multiclass'];

function parseFeature(v: unknown, index: number): FeatureSpec {
  if (!isObj(v) || !isStr(v.name) || v.name === '') throw bad(`feature number ${index + 1} has no name.`);
  const name = v.name;
  const typical = isStr(v.typical) ? { typical: v.typical } : {};
  if (v.kind === 'numeric') return { name, kind: 'numeric', ...typical };
  if (v.kind === 'categorical') {
    if (!Array.isArray(v.categories) || !v.categories.every(isStr)) throw bad(`the list of values for the column "${name}" is missing.`);
    return { name, kind: 'categorical', categories: [...(v.categories as string[])], ...typical };
  }
  throw bad(`the column "${name}" is neither numeric nor categorical.`);
}

function parseSchema(v: unknown): Schema {
  if (!isObj(v)) throw bad('the description of the data columns is missing.');
  if (!isStr(v.target)) throw bad('the name of the target column is missing.');
  if (!isStr(v.task) || !TASKS.includes(v.task as Task)) throw bad('the prediction task (regression, binary or multiclass) is missing or unknown.');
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
  return { target: v.target, task, classLabels: [...(v.classLabels as string[])], features, ...(reading ? { reading } : {}) };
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
  if (typeof raw.formatVersion === 'number' && raw.formatVersion > 1) {
    throw new ModelFileError('This model file was made by a newer version of fasttree. Update fasttree, or open the file with the version that made it.');
  }
  if (raw.formatVersion !== 1) throw new ModelFileError(NOT_FASTTREE);
  if (raw.engine !== 'xgboost' && raw.engine !== 'lightgbm') throw bad('the engine (xgboost or lightgbm) is missing or unknown.');
  if (!isStr(raw.engineVersion)) throw bad('the engine version is missing.');
  const schema = parseSchema(raw.schema);
  if (!isObj(raw.params) || !Object.values(raw.params).every(isNum)) throw bad('the model settings are missing or are not numbers.');
  if (typeof raw.rounds !== 'number' || !Number.isInteger(raw.rounds) || raw.rounds < 1) throw bad('the number of boosting rounds is missing or invalid.');
  const scores = parseScores(raw.scores);
  if (!isStr(raw.createdAt)) throw bad('the creation date is missing.');
  if (!isStr(raw.nativeModel) || raw.nativeModel === '') throw bad('the trained model itself is missing.');
  return {
    format: 'fasttree-model',
    formatVersion: 1,
    engine: raw.engine,
    engineVersion: raw.engineVersion,
    schema,
    params: { ...(raw.params as Params) },
    rounds: raw.rounds,
    scores,
    createdAt: raw.createdAt,
    nativeModel: raw.nativeModel,
  };
}

function safeTarget(m: ModelFile): string {
  const t = m.schema.target.replace(/[^A-Za-z0-9_-]/g, '_');
  return t === '' ? 'model' : t;
}

export function modelFileName(m: ModelFile): string {
  return `${safeTarget(m)}-${m.engine}.fasttree.json`;
}

export function rawModelDownload(m: ModelFile): { filename: string; text: string; note: string } {
  const filename = `${safeTarget(m)}.${m.engine === 'xgboost' ? 'xgboost.json' : 'lightgbm.txt'}`;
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
  for (const [name, order] of Object.entries(reading?.dates ?? {})) {
    lines.push('', `The columns "${name} (year)", "(month)", "(day)" and "(weekday)" come from the date column "${name}", read as ${order.split('').join('-')} (y = year, m = month, d = day). Weekday: Monday = 1 … Sunday = 7.`);
  }
  if (m.schema.task !== 'regression') {
    lines.push('', 'Class labels in index order:');
    m.schema.classLabels.forEach((c, i) => lines.push(`${i}: ${c}`));
  }
  if (m.schema.task === 'binary') {
    const label = m.schema.classLabels[1] ?? '';
    lines.push('', `The model outputs the probability of class 1, "${label}".`, `The "probability" column is the chance of "${label}".`);
  }
  return { filename, text: m.nativeModel, note: lines.join('\n') };
}
