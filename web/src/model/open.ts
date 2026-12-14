// Opens a model file's trained model for use. A several-labels model is one library model per
// label; here it looks like a single model with one output per label. A blend is two such
// models whose answers are mixed.
import { DataError } from '../data/encode';
import type { Booster, Engine } from '../engine/types';
import type { EngineName, Task } from '../types';
import type { ModelFile, ModelMember } from './modelFile';

/** Rows to ask a model about: the encoded feature matrix. */
export interface Rows { x: Float32Array; rows: number; cols: number; catIdx: number[] }

export interface OpenModel {
  /** Values per row: 1, or the number of classes or labels. */
  outputs: number;
  /**
   * `raw`: rows * outputs values, row by row: the model's own answers, before any correction
   * kept in the schema. `contrib`, when asked for: rows * outputs * (cols + 1) values, as `Booster.contrib`.
   */
  ask(rows: Rows, wantContrib?: boolean): { raw: Float64Array; contrib: Float64Array | null };
  free(): void;
}

const MISMATCH = 'This model file does not match its own description of the data, so it cannot be used. Save the model again from fasttree and retry.';

/** The library models held as a JSON list of texts: one per label, or one per look-ahead of a forecast. */
export function modelList(text: string, expected: number | null): string[] {
  let texts: unknown;
  try {
    texts = JSON.parse(text);
  } catch {
    throw new DataError(MISMATCH);
  }
  if (!Array.isArray(texts) || texts.length === 0 || (expected !== null && texts.length !== expected) || !texts.every((t) => typeof t === 'string' && t !== '')) {
    throw new DataError(MISMATCH);
  }
  return texts as string[];
}

/** The library models a several-labels file holds, one text per label. */
export function labelModels(m: ModelFile): string[] {
  return modelList(m.nativeModel, m.schema.classLabels.length);
}

/** Puts per-model values side by side: for each row, each model's `width` values in turn. */
function sideBySide(parts: Float64Array[], rows: number, width: number): Float64Array {
  const n = parts.length;
  const out = new Float64Array(rows * n * width);
  parts.forEach((part, k) => {
    for (let r = 0; r < rows; r++) out.set(part.subarray(r * width, (r + 1) * width), (r * n + k) * width);
  });
  return out;
}

/** One library's model as text. `classes` is the number of classes or labels (1 for a number or two answers). */
export function openText(engine: Engine, name: EngineName, text: string, task: Task, classes: number): OpenModel {
  const several = task === 'multilabel';
  const boosters: Booster[] = [];
  const free = () => {
    while (boosters.length) boosters.pop()!.free();
  };
  try {
    for (const t of several ? modelList(text, classes) : [text]) boosters.push(engine.loadBooster(name, t));
    const outputs = several ? boosters.length : boosters[0]!.numOutputs();
    const expected = task === 'multiclass' || several ? classes : 1;
    if (outputs !== expected || (several && boosters.some((b) => b.numOutputs() !== 1))) throw new DataError(MISMATCH);
    return {
      outputs,
      // A dataset belongs to one library, so each model is given its own.
      ask: (rows, wantContrib = false) => {
        const data = engine.createDataset(name, rows.x, rows.rows, rows.cols, null, rows.catIdx);
        try {
          const raw = several ? sideBySide(boosters.map((b) => b.predict(data)), data.rows, 1) : boosters[0]!.predict(data);
          const contrib = !wantContrib ? null : several ? sideBySide(boosters.map((b) => b.contrib(data)), data.rows, data.cols + 1) : boosters[0]!.contrib(data);
          return { raw, contrib };
        } finally {
          data.free();
        }
      },
      free,
    };
  } catch (e) {
    free();
    throw e;
  }
}

/** `share` of `a` and the rest of `b`, value by value. */
export function mix(a: Float64Array, b: Float64Array, share: number): Float64Array {
  if (a.length !== b.length) throw new DataError(MISMATCH);
  const out = new Float64Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = share * a[i]! + (1 - share) * b[i]!;
  return out;
}

/**
 * A mix with a share of its own per output (category or label). The values lie output by output
 * in blocks of `block` (1 for answers, columns + 1 for reasons). `sumToOne`: answers that are the
 * chances of one row's categories are made to add up to 1 again.
 */
export function mixEach(a: Float64Array, b: Float64Array, shares: number[], block = 1, sumToOne = false): Float64Array {
  if (a.length !== b.length) throw new DataError(MISMATCH);
  const k = shares.length;
  const out = new Float64Array(a.length);
  for (let i = 0; i < a.length; i++) {
    const s = shares[Math.floor(i / block) % k]!;
    out[i] = s * a[i]! + (1 - s) * b[i]!;
  }
  if (sumToOne && block === 1) {
    for (let r = 0; r + k <= out.length; r += k) {
      let sum = 0;
      for (let j = 0; j < k; j++) sum += out[r + j]!;
      if (sum > 0) for (let j = 0; j < k; j++) out[r + j]! /= sum;
    }
  }
  return out;
}

/** Several models of one kind, their answers added up as weight x answer. */
function openMembers(engine: Engine, m: ModelFile, members: ModelMember[], classes: number): OpenModel {
  const opened: OpenModel[] = [];
  try {
    for (const x of members) opened.push(openText(engine, x.engine, x.text, m.schema.task, classes));
  } catch (e) {
    for (const o of opened) o.free();
    throw e;
  }
  const sum = (parts: Float64Array[]): Float64Array => {
    const out = new Float64Array(parts[0]!.length);
    parts.forEach((p, k) => {
      if (p.length !== out.length) throw new DataError(MISMATCH);
      for (let i = 0; i < out.length; i++) out[i]! += members[k]!.weight * p[i]!;
    });
    return out;
  };
  return {
    outputs: opened[0]!.outputs,
    ask: (rows, wantContrib = false) => {
      const got = opened.map((o) => o.ask(rows, wantContrib));
      return { raw: sum(got.map((g) => g.raw)), contrib: wantContrib ? sum(got.map((g) => g.contrib!)) : null };
    },
    free: () => opened.forEach((o) => o.free()),
  };
}

export function openModel(engine: Engine, m: ModelFile): OpenModel {
  const classes = m.schema.classLabels.length;
  if (m.members && m.members.length > 1) return openMembers(engine, m, m.members, classes);
  const main = openText(engine, m.engine, m.nativeModel, m.schema.task, classes);
  const b = m.blend;
  if (!b) return main;
  let other: OpenModel;
  try {
    other = openText(engine, b.engine, b.nativeModel, m.schema.task, classes);
  } catch (e) {
    main.free();
    throw e;
  }
  return {
    outputs: main.outputs,
    ask: (rows, wantContrib = false) => {
      const x = main.ask(rows, wantContrib);
      const y = other.ask(rows, wantContrib);
      // Reasons are in the models' own scores; for classes the mix of chances is not exactly this, but the direction and the order are.
      const each = b.weights && b.weights.length === main.outputs ? b.weights : null;
      if (each) {
        return {
          raw: mixEach(x.raw, y.raw, each, 1, m.schema.task === 'multiclass'),
          contrib: x.contrib && y.contrib ? mixEach(x.contrib, y.contrib, each, rows.cols + 1) : null,
        };
      }
      return { raw: mix(x.raw, y.raw, b.weight), contrib: x.contrib && y.contrib ? mix(x.contrib, y.contrib, b.weight) : null };
    },
    free: () => {
      main.free();
      other.free();
    },
  };
}
