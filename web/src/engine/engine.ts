// The generated module ships no types; fasttree-module.d.ts describes it.
// @ts-expect-error TS7016: untyped generated JavaScript
import rawCreateModule from './gen/fasttree.js';
import type { CreateModule, FasttreeModule } from './fasttree-module';
import { EngineError } from './types';
import type { Engine, Dataset, Booster, Matrix } from './types';
import type { EngineName } from '../types';

export type { Engine, Dataset, Booster, Matrix } from './types';
export { EngineError } from './types';
export type { EngineName } from '../types';

export interface LoadOptions {
  /** Silence the module's stdout/stderr (e.g. LightGBM fatal messages). */
  quiet?: boolean;
  /**
   * Threads to start the engine with. More than 1 loads the threaded module, which needs a
   * cross-origin-isolated page (see public/sw.js); without one, or when absent, see `autoThreads`.
   */
  threads?: number;
}

/** Most threads one engine starts: past this the libraries gain little on the data a page holds. */
export const MAX_THREADS = 8;

/** True when this context can run the threaded module (shared memory is allowed). */
export function canThread(): boolean {
  const g = globalThis as { crossOriginIsolated?: boolean; process?: { env?: Record<string, string | undefined> } };
  if (typeof SharedArrayBuffer === 'undefined') return false;
  if (g.crossOriginIsolated === true) return true;
  // Node has shared memory without isolation; the threaded module is only used there when asked for.
  return g.process?.env?.FASTTREE_THREADS !== undefined;
}

/** The threads an engine gets when none are asked for: every core but one, or 1 without shared memory. */
export function autoThreads(cores = (globalThis as { navigator?: { hardwareConcurrency?: number } }).navigator?.hardwareConcurrency ?? 1): number {
  if (!canThread()) return 1;
  const asked = Number((globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env?.FASTTREE_THREADS);
  if (Number.isFinite(asked) && asked >= 1) return Math.min(MAX_THREADS, Math.floor(asked));
  // Build-time cap, set only by the e2e web server so parallel test workers do not fight over cores.
  const cap = Number(import.meta.env?.VITE_FASTTREE_E2E_MAX_THREADS);
  const most = Number.isFinite(cap) && cap >= 1 ? Math.floor(cap) : MAX_THREADS;
  return Math.max(1, Math.min(most, Math.floor(cores) - 1));
}

/** An Engine that can also report the WASM heap size (for leak checks). */
export interface EngineHandle extends Engine {
  heapBytes(): number;
  maxThreads(): number;
  setThreads(threads: number): number;
  setMaxBin(maxBin: number): void;
  uploadMatrix(x: Float32Array, rows: number, cols: number): Matrix;
  createDatasetRows: NonNullable<Engine['createDatasetRows']>;
}

const createModule = rawCreateModule as CreateModule;

const ENGINE_ID: Record<EngineName, number> = { xgboost: 0, lightgbm: 1 };

function makeEngine(M: FasttreeModule, maxThreads = 1): EngineHandle {
  const lastError = (): string => {
    const p = M._ft_last_error() >>> 0;
    return (p ? M.UTF8ToString(p) : '') || 'unknown engine error';
  };
  const check = (rc: number): void => {
    if (rc !== 0) throw new EngineError(lastError());
  };
  /**
   * Allocate `n` bytes; the caller frees via the returned list in `finally`.
   * The heap may grow to 4 GB but raw exports return signed 32-bit values, so every pointer
   * from the module is normalised with `>>> 0` and heap indexes use `>>>` shifts.
   */
  const alloc = (ptrs: number[], n: number): number => {
    const p = M._malloc(Math.max(n, 1)) >>> 0;
    if (!p) throw new EngineError('WASM out of memory');
    ptrs.push(p);
    return p;
  };
  const freeAll = (ptrs: number[]): void => {
    for (const p of ptrs) M._free(p);
  };
  /**
   * The heap through views that show all of it. In the threaded module a library thread may grow
   * the memory while it trains; the module's own HEAP* views then keep the old size on this thread
   * until the module itself next looks, and a read past that size comes back empty (a saved model
   * of no bytes) while a write throws. So the views are made anew from the memory whenever it has
   * grown. Take them after the last call into the module, never across one.
   */
  const memory = M.wasmMemory;
  let views: { buffer: ArrayBufferLike; u8: Uint8Array; i32: Int32Array; f32: Float32Array; f64: Float64Array } | null = null;
  const heap = () => {
    // A stand-in module in tests may not give its memory: its own views are then all there is.
    if (!memory) return { u8: M.HEAPU8, i32: M.HEAP32, f32: M.HEAPF32, f64: M.HEAPF64 };
    const buffer = memory.buffer;
    if (views?.buffer !== buffer) {
      views = { buffer, u8: new Uint8Array(buffer), i32: new Int32Array(buffer), f32: new Float32Array(buffer), f64: new Float64Array(buffer) };
    }
    return views;
  };
  const readPtr = (outPtr: number): number => (heap().i32[outPtr >>> 2] ?? 0) >>> 0;
  /** 8 bytes kept for small results (one metric, one count), so a round allocates nothing. */
  const scratch = M._malloc(8) >>> 0;
  if (!scratch) throw new EngineError('WASM out of memory');
  // A stand-in module in tests may lack the thread call: it then runs on one thread.
  let threads = typeof M._ft_set_threads === 'function' ? M._ft_set_threads(maxThreads) : 1;
  const id = (engine: EngineName): number => {
    const v = ENGINE_ID[engine];
    if (v === undefined) throw new EngineError(`unknown engine: ${String(engine)}`);
    return v;
  };

  class WasmDataset implements Dataset {
    ptr: number;
    constructor(ptr: number, readonly rows: number, readonly cols: number) { this.ptr = ptr; }
    live(): number {
      if (!this.ptr) throw new EngineError('dataset has been freed');
      return this.ptr;
    }
    free(): void {
      if (!this.ptr) return;
      M._ft_dataset_free(this.ptr);
      this.ptr = 0;
    }
  }

  const asDataset = (d: Dataset): WasmDataset => {
    if (!(d instanceof WasmDataset)) throw new EngineError('dataset was not created by this engine');
    return d;
  };

  class WasmMatrix implements Matrix {
    ptr: number;
    constructor(ptr: number, readonly rows: number, readonly cols: number) { this.ptr = ptr; }
    live(): number {
      if (!this.ptr) throw new EngineError('matrix has been freed');
      return this.ptr;
    }
    free(): void {
      if (!this.ptr) return;
      M._free(this.ptr);
      this.ptr = 0;
    }
  }

  const asMatrix = (m: Matrix): WasmMatrix => {
    if (!(m instanceof WasmMatrix)) throw new EngineError('matrix was not uploaded to this engine');
    return m;
  };

  /** Gives `ds` its weights, freeing it if the engine refuses them. */
  const withWeights = (ds: WasmDataset, weights: Float32Array | undefined, ptrs: number[]): WasmDataset => {
    if (!weights) return ds;
    try {
      const wp = alloc(ptrs, weights.byteLength);
      heap().f32.set(weights, wp >>> 2);
      check(M._ft_dataset_set_weights(ds.live(), wp, ds.rows));
    } catch (err) {
      ds.free();
      throw err;
    }
    return ds;
  };

  class WasmBooster implements Booster {
    ptr: number;
    private outputs = 0;
    constructor(ptr: number) { this.ptr = ptr; }
    private live(): number {
      if (!this.ptr) throw new EngineError('booster has been freed');
      return this.ptr;
    }
    setValid(valid: Dataset): void {
      check(M._ft_booster_set_valid(this.live(), asDataset(valid).live()));
    }
    update(): void {
      check(M._ft_booster_update(this.live()));
    }
    evalValid(): number {
      check(M._ft_booster_eval(this.live(), scratch));
      return heap().f64[scratch >>> 3] ?? NaN;
    }
    numOutputs(): number {
      // Fixed when the booster is made or loaded.
      if (!this.outputs) {
        check(M._ft_booster_num_outputs(this.live(), scratch));
        this.outputs = heap().i32[scratch >>> 2] ?? 0;
      }
      return this.outputs;
    }
    predict(data: Dataset, numIteration = 0): Float64Array {
      const ds = asDataset(data);
      const n = ds.rows * this.numOutputs();
      const ptrs: number[] = [];
      try {
        const out = alloc(ptrs, n * 8);
        check(M._ft_booster_predict(this.live(), ds.live(), numIteration, out, n));
        return heap().f64.slice(out >>> 3, (out >>> 3) + n);
      } finally {
        freeAll(ptrs);
      }
    }
    contrib(data: Dataset, numIteration = 0): Float64Array {
      const ds = asDataset(data);
      const n = ds.rows * this.numOutputs() * (ds.cols + 1);
      const ptrs: number[] = [];
      try {
        const out = alloc(ptrs, n * 8);
        check(M._ft_booster_contrib(this.live(), ds.live(), numIteration, out, n));
        return heap().f64.slice(out >>> 3, (out >>> 3) + n);
      } finally {
        freeAll(ptrs);
      }
    }
    importanceGain(cols: number): Float64Array {
      const ptrs: number[] = [];
      try {
        const out = alloc(ptrs, cols * 8);
        check(M._ft_booster_importance_gain(this.live(), out, cols));
        return heap().f64.slice(out >>> 3, (out >>> 3) + cols);
      } finally {
        freeAll(ptrs);
      }
    }
    save(): string {
      const ptrs: number[] = [];
      try {
        const out = alloc(ptrs, 8); // [char* at +0, int len at +4]
        check(M._ft_booster_save(this.live(), out, out + 4));
        const buf = readPtr(out);
        const len = heap().i32[(out + 4) >>> 2] ?? 0;
        const bytes = heap().u8.slice(buf, buf + len);
        // A model cut short would only fail later, when it is opened, far from the cause.
        if (len <= 0 || bytes.length !== len) throw new EngineError(`the saved model could not be read from the engine (${bytes.length} of ${len} bytes)`);
        return new TextDecoder().decode(bytes);
      } finally {
        freeAll(ptrs);
      }
    }
    free(): void {
      if (!this.ptr) return;
      M._ft_booster_free(this.ptr);
      this.ptr = 0;
    }
  }

  return {
    heapBytes: () => heap().u8.byteLength,

    maxThreads: () => maxThreads,

    setThreads(n) {
      const want = Math.max(1, Math.min(maxThreads, Math.floor(n)));
      if (want !== threads && typeof M._ft_set_threads === 'function') threads = M._ft_set_threads(want);
      return threads;
    },

    setMaxBin(maxBin) {
      if (typeof M._ft_set_max_bin === 'function') M._ft_set_max_bin(Math.max(0, Math.floor(maxBin)));
    },

    uploadMatrix(x, rows, cols) {
      if (x.length !== rows * cols) throw new EngineError(`x has ${x.length} values, expected ${rows * cols}`);
      const p = M._malloc(Math.max(x.byteLength, 1)) >>> 0;
      if (!p) throw new EngineError('WASM out of memory');
      heap().f32.set(x, p >>> 2);
      return new WasmMatrix(p, rows, cols);
    },

    createDatasetRows(engine, m, idx, y, catIdx, reference, weights, trainOnly = false) {
      const src = asMatrix(m);
      if (y.length !== idx.length) throw new EngineError(`y has ${y.length} values, expected ${idx.length}`);
      if (weights && weights.length !== idx.length) throw new EngineError('weights need one value per row');
      const ref = reference ? asDataset(reference).live() : 0;
      const ptrs: number[] = [];
      try {
        const ip = alloc(ptrs, idx.byteLength);
        heap().i32.set(idx, ip >>> 2);
        const yp = alloc(ptrs, y.byteLength);
        heap().f32.set(y, yp >>> 2);
        let cp = 0;
        if (catIdx.length > 0) {
          cp = alloc(ptrs, catIdx.length * 4);
          heap().i32.set(catIdx, cp >>> 2);
        }
        const out = alloc(ptrs, 4);
        check(M._ft_dataset_create_rows(id(engine), src.live(), src.rows, src.cols, ip, idx.length, yp, cp, catIdx.length, ref, trainOnly ? 0 : 1, out));
        return withWeights(new WasmDataset(readPtr(out), idx.length, src.cols), weights, ptrs);
      } finally {
        freeAll(ptrs);
      }
    },

    version(engine) {
      const p = M._ft_engine_version(id(engine)) >>> 0;
      if (!p) throw new EngineError(lastError());
      return M.UTF8ToString(p);
    },

    createDataset(engine, x, rows, cols, y, catIdx, reference, weights) {
      if (x.length !== rows * cols) throw new EngineError(`x has ${x.length} values, expected ${rows * cols}`);
      if (y && y.length !== rows) throw new EngineError(`y has ${y.length} values, expected ${rows}`);
      if (weights && (!y || weights.length !== rows)) throw new EngineError('weights need labels and one value per row');
      const ref = reference ? asDataset(reference).live() : 0;
      const ptrs: number[] = [];
      try {
        const xp = alloc(ptrs, x.byteLength);
        heap().f32.set(x, xp >>> 2);
        let yp = 0;
        if (y) {
          yp = alloc(ptrs, y.byteLength);
          heap().f32.set(y, yp >>> 2);
        }
        let cp = 0;
        if (catIdx.length > 0) {
          cp = alloc(ptrs, catIdx.length * 4);
          heap().i32.set(catIdx, cp >>> 2);
        }
        const out = alloc(ptrs, 4);
        check(M._ft_dataset_create(id(engine), xp, rows, cols, yp, cp, catIdx.length, ref, out));
        return withWeights(new WasmDataset(readPtr(out), rows, cols), weights, ptrs);
      } finally {
        freeAll(ptrs);
      }
    },

    createBooster(engine, train, params) {
      // The thread count is the engine's to decide, whatever the settings say.
      const own = { ...params, ...(engine === 'xgboost' ? { nthread: threads } : { num_threads: threads }) };
      const text = Object.entries(own).map(([k, v]) => `${k}=${v}`).join('\n');
      const ptrs: number[] = [];
      try {
        const pp = M.stringToNewUTF8(text) >>> 0;
        if (!pp) throw new EngineError('WASM out of memory');
        ptrs.push(pp);
        const out = alloc(ptrs, 4);
        check(M._ft_booster_create(id(engine), asDataset(train).live(), pp, out));
        return new WasmBooster(readPtr(out));
      } finally {
        freeAll(ptrs);
      }
    },

    loadBooster(engine, modelText) {
      const bytes = new TextEncoder().encode(modelText);
      const ptrs: number[] = [];
      try {
        const bp = alloc(ptrs, bytes.length);
        heap().u8.set(bytes, bp);
        const out = alloc(ptrs, 4);
        check(M._ft_booster_load(id(engine), bp, bytes.length, out));
        return new WasmBooster(readPtr(out));
      } finally {
        freeAll(ptrs);
      }
    },
  };
}

/** What the person sees when the module cannot be started; the original error is its `cause`. */
export const LOAD_FAILED_MESSAGE =
  'Could not start the training engine. Check your connection and reload the page; if it keeps failing, update your browser.';

/** The threaded module, loaded only where it can run so other pages never fetch it. */
async function threadedModule(): Promise<CreateModule> {
  // @ts-expect-error TS7016: untyped generated JavaScript
  const m = (await import('./gen/fasttree-mt.js')) as { default: CreateModule };
  return m.default;
}

/**
 * Instantiates the WASM module: the threaded one when more than one thread is asked for and the
 * page allows shared memory, else the plain one. `create` is replaceable for tests (plain module only).
 */
export async function instantiate(opts: LoadOptions, create?: CreateModule): Promise<EngineHandle> {
  const threads = create ? 1 : Math.max(1, Math.min(MAX_THREADS, Math.floor(opts.threads ?? autoThreads())));
  const threaded = threads > 1 && canThread();
  const wasmUrl = (threaded ? new URL('./gen/fasttree-mt.wasm', import.meta.url) : new URL('./gen/fasttree.wasm', import.meta.url)).href;
  try {
    const make = create ?? (threaded ? await threadedModule() : createModule);
    const M = await make({
      locateFile: (path) => (path.endsWith('.wasm') ? wasmUrl : path),
      ...(opts.quiet ? { print: () => {}, printErr: () => {} } : {}),
      ...(threaded ? {
        ftThreads: threads,
        // OpenMP must never ask for more threads than were started with the module. Idle threads
        // sleep after 1 ms instead of spinning for 200: between rounds the tab must not burn the cores.
        preRun: [(m: FasttreeModule) => {
          m.ENV.OMP_THREAD_LIMIT = String(threads);
          m.ENV.OMP_NUM_THREADS = String(threads);
          m.ENV.KMP_BLOCKTIME = '1';
        }],
      } : {}),
    });
    return makeEngine(M, threaded ? threads : 1);
  } catch (e) {
    throw new EngineError(LOAD_FAILED_MESSAGE, { cause: e });
  }
}

/**
 * A loader that shares one instance between calls with the same thread count. A failed load is
 * not cached: the next call tries again. With `quiet` every call gets its own instance.
 */
export function sharedLoader(inst: (opts: LoadOptions) => Promise<EngineHandle>): (opts?: LoadOptions) => Promise<EngineHandle> {
  const shared = new Map<number | undefined, Promise<EngineHandle>>();
  return (opts: LoadOptions = {}) => {
    if (opts.quiet) return inst(opts);
    const key = opts.threads;
    let p = shared.get(key);
    if (!p) {
      const made = inst(opts);
      p = made;
      shared.set(key, made);
      made.catch(() => {
        if (shared.get(key) === made) shared.delete(key);
      });
    }
    return p;
  };
}

/** Load the WASM module. Without options the instance is shared between calls. */
export const loadEngine = sharedLoader((opts) => instantiate(opts));
