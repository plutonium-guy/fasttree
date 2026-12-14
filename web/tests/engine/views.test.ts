// In the threaded module a library thread may grow the heap while it trains. The module's HEAP*
// views on the thread that called in then keep their old length until the module itself next
// looks, so a model saved past that length read back as no bytes at all, and opening it failed
// with "model buffer is empty" (seen once in a parallel Playwright run, forecasting a direction).
import { afterAll, describe, expect, it } from 'vitest';
// @ts-expect-error TS7016: untyped generated JavaScript
import rawCreateModule from '../../src/engine/gen/fasttree.js';
import { instantiate, type EngineHandle, type EngineName } from '../../src/engine/engine';
import type { CreateModule, FasttreeModule } from '../../src/engine/fasttree-module';
import { DEFAULTS, engineParams } from '../../src/tuner/spaces';

const ROWS = 4000;
const COLS = 6;

function data(seed: number) {
  let a = seed >>> 0;
  const rnd = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const x = new Float32Array(ROWS * COLS).map(() => rnd());
  const y = Float32Array.from({ length: ROWS }, (_, r) => (x[r * COLS]! + 0.3 * x[r * COLS + 1]! + 0.1 * rnd() > 0.7 ? 1 : 0));
  return { x, y };
}

/**
 * The plain module, with views as the threaded one shows them to the calling thread once another
 * thread has grown the heap: the same memory, but only as long as it was at `freeze`.
 */
async function lagging(): Promise<{ create: CreateModule; freeze(): void; growElsewhere(): void }> {
  let raw: FasttreeModule | null = null;
  let length = 0;
  const old = { HEAPU8: Uint8Array, HEAP32: Int32Array, HEAPF32: Float32Array, HEAPF64: Float64Array } as const;
  const create: CreateModule = async (opts) => {
    raw = await (rawCreateModule as CreateModule)(opts);
    return new Proxy(raw, {
      get(target, key, receiver) {
        if (length > 0 && typeof key === 'string' && key in old) {
          const View = old[key as keyof typeof old];
          return new View(target.HEAPU8.buffer as ArrayBuffer, 0, length / View.BYTES_PER_ELEMENT);
        }
        return Reflect.get(target, key, receiver) as unknown;
      },
    });
  };
  return {
    create,
    freeze: () => {
      length = raw!.HEAPU8.length;
    },
    // What a library thread does: takes memory until what is free lies past the old length, so
    // the next model saved there is out of the old views' sight.
    growElsewhere: () => {
      for (const size of [1 << 20, 1 << 16, 1 << 12, 1 << 8]) {
        for (;;) {
          const p = raw!._malloc(size) >>> 0;
          if (!p) throw new Error('out of memory');
          if (p >= length) break;
        }
      }
    },
  };
}

describe.each(['xgboost', 'lightgbm'] as EngineName[])('a heap grown by another thread: %s', (name) => {
  it('still saves the whole model, which opens and answers as the trained one does', async () => {
    const m = await lagging();
    const engine: EngineHandle = await instantiate({ quiet: true }, m.create);
    const { x, y } = data(7);
    const train = engine.createDataset(name, x, ROWS, COLS, y, []);
    const ask = engine.createDataset(name, x, ROWS, COLS, null, []);
    const b = engine.createBooster(name, train, engineParams(name, 'binary', 1, DEFAULTS[name], 1));
    for (let i = 0; i < 5; i++) b.update();
    m.freeze();
    m.growElsewhere();
    for (let i = 0; i < 5; i++) b.update();
    const text = b.save();
    expect(text.length).toBeGreaterThan(100);
    const want = b.predict(ask);
    const back = engine.loadBooster(name, text);
    expect(Array.from(back.predict(ask))).toEqual(Array.from(want));
    expect(engine.heapBytes()).toBeGreaterThan(0);
    back.free();
    b.free();
    ask.free();
    train.free();
  }, 60_000);
});

// The real threaded module, where the threads themselves grow the heap. Which thread does it is up
// to the scheduler, so this does not catch the fault every time (outside this test it lost a model
// in two runs out of three); it checks that the views made from the shared memory read it whole.
const threads = typeof SharedArrayBuffer !== 'undefined';
describe.runIf(threads)('the threaded module', () => {
  const before = process.env.FASTTREE_THREADS;
  afterAll(() => {
    if (before === undefined) delete process.env.FASTTREE_THREADS;
    else process.env.FASTTREE_THREADS = before;
  });
  it('saves every model whole while its threads grow the heap', async () => {
    process.env.FASTTREE_THREADS = '4';
    const rows = 60_000;
    const cols = 30;
    for (let run = 0; run < 3; run++) {
      const engine = await instantiate({ quiet: true, threads: 4 });
      const x = new Float32Array(rows * cols).map(() => Math.random());
      const y = Float32Array.from({ length: rows }, (_, r) => (x[r * cols]! > 0.5 ? 1 : 0));
      // The rows stay uploaded while it trains, as in the search: no freed copy leaves room below.
      const m = engine.uploadMatrix(x, rows, cols);
      const d = engine.createDatasetRows('lightgbm', m, Int32Array.from({ length: rows }, (_, i) => i), y, [], undefined, undefined, true);
      const b = engine.createBooster('lightgbm', d, { objective: 'binary', num_leaves: 255, max_depth: 12, verbose: -1 });
      for (let round = 0; round < 10; round++) {
        b.update();
        const text = b.save();
        expect(text.startsWith('tree')).toBe(true);
        engine.loadBooster('lightgbm', text).free();
      }
      b.free();
      d.free();
      m.free();
    }
  }, 120_000);
});
