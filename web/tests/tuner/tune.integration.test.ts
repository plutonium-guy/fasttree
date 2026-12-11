import { describe, it, expect, beforeAll } from 'vitest';
import { loadEngine } from '../../src/engine/engine';
import type { Engine, EngineName } from '../../src/engine/engine';
import { tune } from '../../src/tuner/tune';
import type { EngineResult, TuneOptions, TuneProgress } from '../../src/tuner/tune';
import { Rng } from '../../src/tuner/rng';
import type { Encoded } from '../../src/data/encode';

const VERSIONS: Record<EngineName, string> = { xgboost: '3.4.2', lightgbm: '4.7.0' };

/** 5 numeric columns (col 4 has ~3% NaN) and one categorical column (col 5, codes 0..3). */
function makeData(rows: number, numClass: number, seed: number): Encoded {
  const rng = new Rng(seed);
  const cols = 6;
  const x = new Float32Array(rows * cols);
  const y = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < 5; c++) x[r * cols + c] = rng.normal();
    const cat = rng.int(4);
    x[r * cols + 5] = cat;
    if (rng.next() < 0.03) x[r * cols + 4] = NaN;
    const score = x[r * cols]! + 0.8 * x[r * cols + 1]! + [-1, -0.3, 0.3, 1][cat]! + 0.3 * rng.normal();
    if (numClass === 2) y[r] = score > 0 ? 1 : 0;
    else y[r] = score < -0.8 ? 0 : score < 0.8 ? 1 : 2;
  }
  return { x, y, rows, cols, catIdx: [5], droppedRows: 0 };
}

let engine: Engine;
beforeAll(async () => {
  engine = await loadEngine({ quiet: true });
}, 60_000);

async function run(e: Encoded, numClass: number) {
  const progress: TuneProgress[] = [];
  const opts: TuneOptions = {
    effort: 'quick',
    budgetMs: 6000,
    seed: 42,
    now: () => performance.now(),
    cancelled: () => false,
    discard: () => false,
    onProgress: (p) => progress.push(p),
    yieldToEvents: () => new Promise<void>((r) => setTimeout(r, 0)),
  };
  const t0 = performance.now();
  const results = await tune(engine, e, numClass === 2 ? 'binary' : 'multiclass', numClass, opts);
  const wall = performance.now() - t0;
  console.log(
    `numClass=${numClass} wall=${Math.round(wall)}ms ` +
      results.map((r) => `${r.engine}: acc=${r.scores.accuracy?.toFixed(4)} trials=${r.trials} rounds=${r.rounds}`).join('; '),
  );
  return { results, progress };
}

/** Loads the model, predicts on the same rows, runs `check` on predictions, frees everything. */
function withModel(r: EngineResult, e: Encoded, check: (b: ReturnType<Engine['loadBooster']>, p: Float64Array) => void) {
  const ds = engine.createDataset(r.engine, e.x, e.rows, e.cols, e.y, e.catIdx);
  const booster = engine.loadBooster(r.engine, r.modelText);
  try {
    check(booster, booster.predict(ds));
  } finally {
    booster.free();
    ds.free();
  }
}

describe('tune with the real engine', () => {
  it('tunes a binary problem with a categorical column', async () => {
    const e = makeData(3000, 2, 7);
    const { results, progress } = await run(e, 2);
    expect(results).toHaveLength(2);
    expect(results.map((r) => r.engine).sort()).toEqual(['lightgbm', 'xgboost']);
    // tuning is a loss: best-first means ascending
    for (let i = 1; i < results.length; i++) {
      expect(results[i - 1]!.scores.tuning).toBeLessThanOrEqual(results[i]!.scores.tuning);
    }
    for (const r of results) {
      expect(r.scores.accuracy).toBeGreaterThan(0.8);
      expect(r.rounds).toBeGreaterThanOrEqual(1);
      expect(r.version).toBe(VERSIONS[r.engine]);
      expect(r.importance).toHaveLength(e.cols);
      withModel(r, e, (b, p) => {
        expect(b.numOutputs()).toBe(1);
        expect(p).toHaveLength(e.rows);
        for (const v of p) {
          expect(Number.isFinite(v)).toBe(true);
          expect(v).toBeGreaterThanOrEqual(0);
          expect(v).toBeLessThanOrEqual(1);
        }
      });
    }
    expect(progress.some((p) => p.phase === 'tuning')).toBe(true);
    expect(progress.some((p) => p.phase === 'finishing')).toBe(true);
  }, 60_000);

  it('tunes a 3-class problem with 5-fold cross-validation', async () => {
    const e = makeData(1500, 3, 11);
    const { results } = await run(e, 3);
    expect(results).toHaveLength(2);
    for (const r of results) {
      expect(r.scores.accuracy).toBeGreaterThan(0.6);
      expect(r.importance).toHaveLength(e.cols);
      withModel(r, e, (b) => expect(b.numOutputs()).toBe(3));
    }
  }, 60_000);
});
