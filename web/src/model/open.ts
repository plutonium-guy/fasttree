// Opens a model file's trained model for use. A several-labels model is one library model per
// label; here it looks like a single model with one output per label.
import { DataError } from '../data/encode';
import type { Booster, Dataset, Engine } from '../engine/types';
import type { ModelFile } from './modelFile';

export interface OpenModel {
  /** Values per row: 1, or the number of classes or labels. */
  outputs: number;
  /** rows * outputs values, row by row. */
  predict(data: Dataset): Float64Array;
  /** rows * outputs * (cols + 1) values, as `Booster.contrib`. */
  contrib(data: Dataset): Float64Array;
  free(): void;
}

const MISMATCH = 'This model file does not match its own description of the data, so it cannot be used. Save the model again from fasttree and retry.';

/** The library models a several-labels file holds, one text per label. */
export function labelModels(m: ModelFile): string[] {
  let texts: unknown;
  try {
    texts = JSON.parse(m.nativeModel);
  } catch {
    throw new DataError(MISMATCH);
  }
  if (!Array.isArray(texts) || texts.length !== m.schema.classLabels.length || !texts.every((t) => typeof t === 'string' && t !== '')) {
    throw new DataError(MISMATCH);
  }
  return texts as string[];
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

export function openModel(engine: Engine, m: ModelFile): OpenModel {
  const several = m.schema.task === 'multilabel';
  const boosters: Booster[] = [];
  const free = () => {
    while (boosters.length) boosters.pop()!.free();
  };
  try {
    for (const text of several ? labelModels(m) : [m.nativeModel]) boosters.push(engine.loadBooster(m.engine, text));
    const outputs = several ? boosters.length : boosters[0]!.numOutputs();
    const expected = m.schema.task === 'multiclass' ? m.schema.classLabels.length : several ? m.schema.classLabels.length : 1;
    if (outputs !== expected || (several && boosters.some((b) => b.numOutputs() !== 1))) throw new DataError(MISMATCH);
    return {
      outputs,
      predict: (data) => (several ? sideBySide(boosters.map((b) => b.predict(data)), data.rows, 1) : boosters[0]!.predict(data)),
      contrib: (data) => (several ? sideBySide(boosters.map((b) => b.contrib(data)), data.rows, data.cols + 1) : boosters[0]!.contrib(data)),
      free,
    };
  } catch (e) {
    free();
    throw e;
  }
}
