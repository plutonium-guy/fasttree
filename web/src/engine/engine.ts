// The generated module ships no types; fasttree-module.d.ts describes it.
// @ts-expect-error TS7016: untyped generated JavaScript
import rawCreateModule from './gen/fasttree.js';
import type { CreateModule, FasttreeModule } from './fasttree-module';
import { EngineError } from './types';
import type { Engine, Dataset, Booster } from './types';
import type { EngineName } from '../types';

export type { Engine, Dataset, Booster } from './types';
export { EngineError } from './types';
export type { EngineName } from '../types';

export interface LoadOptions {
  /** Silence the module's stdout/stderr (e.g. LightGBM fatal messages). */
  quiet?: boolean;
}

/** An Engine that can also report the WASM heap size (for leak checks). */
export interface EngineHandle extends Engine {
  heapBytes(): number;
}

const createModule = rawCreateModule as CreateModule;

const ENGINE_ID: Record<EngineName, number> = { xgboost: 0, lightgbm: 1 };

function makeEngine(M: FasttreeModule): EngineHandle {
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
  const readPtr = (outPtr: number): number => (M.HEAP32[outPtr >>> 2] ?? 0) >>> 0;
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

  class WasmBooster implements Booster {
    ptr: number;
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
      const ptrs: number[] = [];
      try {
        const out = alloc(ptrs, 8);
        check(M._ft_booster_eval(this.live(), out));
        return M.HEAPF64[out >>> 3] ?? NaN;
      } finally {
        freeAll(ptrs);
      }
    }
    numOutputs(): number {
      const ptrs: number[] = [];
      try {
        const out = alloc(ptrs, 4);
        check(M._ft_booster_num_outputs(this.live(), out));
        return M.HEAP32[out >>> 2] ?? 0;
      } finally {
        freeAll(ptrs);
      }
    }
    predict(data: Dataset, numIteration = 0): Float64Array {
      const ds = asDataset(data);
      const n = ds.rows * this.numOutputs();
      const ptrs: number[] = [];
      try {
        const out = alloc(ptrs, n * 8);
        check(M._ft_booster_predict(this.live(), ds.live(), numIteration, out, n));
        return M.HEAPF64.slice(out >>> 3, (out >>> 3) + n);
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
        return M.HEAPF64.slice(out >>> 3, (out >>> 3) + n);
      } finally {
        freeAll(ptrs);
      }
    }
    importanceGain(cols: number): Float64Array {
      const ptrs: number[] = [];
      try {
        const out = alloc(ptrs, cols * 8);
        check(M._ft_booster_importance_gain(this.live(), out, cols));
        return M.HEAPF64.slice(out >>> 3, (out >>> 3) + cols);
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
        const len = M.HEAP32[(out + 4) >>> 2] ?? 0;
        return new TextDecoder().decode(M.HEAPU8.slice(buf, buf + len));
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
    heapBytes: () => M.HEAPU8.byteLength,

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
        M.HEAPF32.set(x, xp >>> 2);
        let yp = 0;
        if (y) {
          yp = alloc(ptrs, y.byteLength);
          M.HEAPF32.set(y, yp >>> 2);
        }
        let cp = 0;
        if (catIdx.length > 0) {
          cp = alloc(ptrs, catIdx.length * 4);
          M.HEAP32.set(catIdx, cp >>> 2);
        }
        const out = alloc(ptrs, 4);
        check(M._ft_dataset_create(id(engine), xp, rows, cols, yp, cp, catIdx.length, ref, out));
        const ds = new WasmDataset(readPtr(out), rows, cols);
        if (weights) {
          try {
            const wp = alloc(ptrs, weights.byteLength);
            M.HEAPF32.set(weights, wp >>> 2);
            check(M._ft_dataset_set_weights(ds.live(), wp, rows));
          } catch (err) {
            ds.free();
            throw err;
          }
        }
        return ds;
      } finally {
        freeAll(ptrs);
      }
    },

    createBooster(engine, train, params) {
      const text = Object.entries(params).map(([k, v]) => `${k}=${v}`).join('\n');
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
        M.HEAPU8.set(bytes, bp);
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

/** Instantiates the WASM module. `create` is replaceable for tests. */
export async function instantiate(opts: LoadOptions, create: CreateModule = createModule): Promise<EngineHandle> {
  const wasmUrl = new URL('./gen/fasttree.wasm', import.meta.url).href;
  try {
    const M = await create({
      locateFile: (path) => (path.endsWith('.wasm') ? wasmUrl : path),
      ...(opts.quiet ? { print: () => {}, printErr: () => {} } : {}),
    });
    return makeEngine(M);
  } catch (e) {
    throw new EngineError(LOAD_FAILED_MESSAGE, { cause: e });
  }
}

/**
 * A loader that shares one instance between calls without options. A failed load is not
 * cached: the next call tries again. With `quiet` every call gets its own instance.
 */
export function sharedLoader(inst: (opts: LoadOptions) => Promise<EngineHandle>): (opts?: LoadOptions) => Promise<EngineHandle> {
  let shared: Promise<EngineHandle> | undefined;
  return (opts: LoadOptions = {}) => {
    if (opts.quiet) return inst(opts);
    if (!shared) {
      const p = inst(opts);
      shared = p;
      p.catch(() => {
        if (shared === p) shared = undefined;
      });
    }
    return shared;
  };
}

/** Load the WASM module. Without options the instance is shared between calls. */
export const loadEngine = sharedLoader((opts) => instantiate(opts));
