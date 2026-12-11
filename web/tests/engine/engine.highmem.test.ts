import { describe, expect, it } from 'vitest';
import { loadEngine, type Dataset, type EngineHandle } from '../../src/engine/engine';
import { DEFAULTS, engineParams } from '../../src/tuner/spaces';

// Slow (several seconds, about 2.5 GB of memory): the heap is filled past 2 GB so that the
// wrapper's own allocations land at addresses that are negative as signed 32-bit numbers.
const TWO_GB = 2 ** 31;
const BALLAST_ROWS = 2_500_000; // x 10 columns x 4 bytes = 100 MB per ballast dataset
const BALLAST_COLS = 10;

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}

describe.skipIf(process.env.FASTTREE_HIGHMEM !== '1')('engine wrapper above 2 GB of heap (opt-in: npm run test:highmem)', () => {
  it('creates a dataset, trains and predicts correctly with pointers above 2 GB', async (ctx) => {
    let engine: EngineHandle;
    try {
      engine = await loadEngine({ quiet: true });
    } catch (e) {
      ctx.skip(`could not start the engine: ${String(e)}`);
      return;
    }
    const ballast: Dataset[] = [];
    try {
      // LightGBM keeps a copy of its input, so each ballast dataset holds ~100 MB of heap.
      const bx = new Float32Array(BALLAST_ROWS * BALLAST_COLS);
      for (let i = 0; i < bx.length; i++) bx[i] = i % 7;
      const by = new Float32Array(BALLAST_ROWS);
      while (engine.heapBytes() < TWO_GB + 256 * 1024 * 1024) {
        try {
          ballast.push(engine.createDataset('lightgbm', bx, BALLAST_ROWS, BALLAST_COLS, by, []));
        } catch (e) {
          ctx.skip(`this machine could not give the WASM heap more than ${engine.heapBytes()} bytes (${String(e)})`);
          return;
        }
      }
      // Bigger than any hole the ballast left below 2 GB, so these allocations go above it.
      const rows = 4_000_000;
      const cols = 4;
      const r = lcg(1);
      const x = new Float32Array(rows * cols);
      const y = new Float32Array(rows);
      for (let i = 0; i < rows; i++) {
        for (let c = 0; c < cols; c++) x[i * cols + c] = r();
        y[i] = 10 * x[i * cols]!;
      }
      for (const name of ['xgboost', 'lightgbm'] as const) {
        const data = engine.createDataset(name, x, rows, cols, y, []);
        try {
          const booster = engine.createBooster(name, data, {
            ...engineParams(name, 'regression', 1, DEFAULTS[name], 1),
            ...(name === 'xgboost' ? { eta: 0.5 } : { learning_rate: 0.5 }),
          });
          try {
            for (let i = 0; i < 5; i++) booster.update();
            const pred = booster.predict(data);
            expect(pred.length).toBe(rows);
            let err = 0;
            for (let i = 0; i < rows; i += 997) err = Math.max(err, Math.abs(pred[i]! - y[i]!));
            expect(err, name).toBeLessThan(2.5);
            const text = booster.save();
            expect(text.length).toBeGreaterThan(100);
            const loaded = engine.loadBooster(name, text);
            try {
              expect(loaded.predict(data)[12345]).toBeCloseTo(pred[12345]!, 6);
            } finally {
              loaded.free();
            }
          } finally {
            booster.free();
          }
        } finally {
          data.free();
        }
      }
      expect(engine.heapBytes()).toBeGreaterThan(TWO_GB);
    } finally {
      for (const d of ballast) d.free();
    }
  }, 300_000);
});
