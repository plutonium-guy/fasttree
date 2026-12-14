import type { EngineName } from '../types';

export class EngineError extends Error {}

const MEMORY_PATTERN = /out of memory|memory access out of bounds|Cannot enlarge memory|bad_alloc/i;

/**
 * True when the WASM heap is exhausted or broken: a trap, the module failing to grow its memory,
 * the wrapper's failed malloc, or `std::bad_alloc` from either library. Such an engine must not be
 * used again. Lives here (no WASM import) so both the tuner and the worker can use it.
 */
export function isMemoryError(e: unknown): boolean {
  if (typeof WebAssembly !== 'undefined' && e instanceof WebAssembly.RuntimeError) return true;
  const message = e instanceof Error ? e.message : String(e);
  return MEMORY_PATTERN.test(message);
}

/** A feature matrix copied into the engine once, for several datasets made of its rows. */
export interface Matrix { readonly rows: number; readonly cols: number; free(): void; }

export interface Engine {
  version(engine: EngineName): string;
  /** Threads one library call can use at most (1 without the threaded build). */
  maxThreads?(): number;
  /** Threads later calls use, at most `maxThreads()`; returns the count in use. */
  setThreads?(threads: number): number;
  /** LightGBM: bin training datasets made from now on into at most this many bins (0: the library default). */
  setMaxBin?(maxBin: number): void;
  /** Copies `x` into the engine for `createDatasetRows`. */
  uploadMatrix?(x: Float32Array, rows: number, cols: number): Matrix;
  /**
   * Like `createDataset`, for the rows `idx` of an uploaded matrix; `y` and `weights` are for those
   * rows. `trainOnly`: the dataset is never predicted, so the engine may keep only its bins.
   */
  createDatasetRows?(engine: EngineName, m: Matrix, idx: Int32Array, y: Float32Array, catIdx: number[],
                     reference?: Dataset, weights?: Float32Array, trainOnly?: boolean): Dataset;
  createDataset(engine: EngineName, x: Float32Array, rows: number, cols: number,
                y: Float32Array | null, catIdx: number[], reference?: Dataset, weights?: Float32Array): Dataset;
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
  /**
   * Why each row got its prediction: rows * numOutputs * (cols + 1) values. For every row and output,
   * one amount per feature and then the base value, in the model's raw score (the value for
   * regression, log-odds for classification). They add up to the raw prediction.
   */
  contrib(data: Dataset, numIteration?: number): Float64Array;
  importanceGain(cols: number): Float64Array;
  save(): string;
  free(): void;
}
