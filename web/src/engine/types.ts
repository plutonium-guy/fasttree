import type { EngineName } from '../types';

export class EngineError extends Error {}

export interface Engine {
  version(engine: EngineName): string;
  createDataset(engine: EngineName, x: Float32Array, rows: number, cols: number,
                y: Float32Array | null, catIdx: number[], reference?: Dataset): Dataset;
  createBooster(engine: EngineName, train: Dataset, params: Record<string, string | number>): Booster;
  loadBooster(engine: EngineName, modelText: string): Booster;
}

export interface Dataset { readonly rows: number; readonly cols: number; free(): void; }

export interface Booster {
  setValid(valid: Dataset): void;
  update(): void;
  evalValid(): number;
  numOutputs(): number;
  predict(data: Dataset, numIteration?: number): Float64Array; // rows * numOutputs
  importanceGain(cols: number): Float64Array;
  save(): string;
  free(): void;
}
