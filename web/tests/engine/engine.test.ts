import { describe, it, expect, beforeAll } from 'vitest';
import { loadEngine, EngineError } from '../../src/engine/engine';
import type { Engine, EngineName } from '../../src/engine/engine';
import { DEFAULTS, engineParams } from '../../src/tuner/spaces';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeData(rows: number, cols: number, seed: number) {
  const rnd = mulberry32(seed);
  const x = new Float32Array(rows * cols);
  const y = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) x[r * cols + c] = rnd();
    y[r] = 2 * (x[r * cols] ?? 0) + 0.1 * (rnd() - 0.5);
  }
  return { x, y };
}

let engine: Awaited<ReturnType<typeof loadEngine>>;
beforeAll(async () => {
  engine = await loadEngine({ quiet: true });
}, 60_000);

describe.each(['xgboost', 'lightgbm'] as EngineName[])('engine wrapper: %s', (name) => {
  const params = () => engineParams(name, 'regression', 1, DEFAULTS[name], 1);

  it('trains, predicts, round-trips and ranks importance', () => {
    expect(engine.version(name)).toMatch(/^\d+\.\d+/);
    const tr = makeData(500, 4, 1);
    const va = makeData(100, 4, 2);
    const train = engine.createDataset(name, tr.x, 500, 4, tr.y, []);
    const valid = engine.createDataset(name, va.x, 100, 4, va.y, [], train);
    const booster = engine.createBooster(name, train, params());
    try {
      booster.setValid(valid);
      booster.update();
      const first = booster.evalValid();
      for (let i = 1; i < 30; i++) booster.update();
      expect(booster.evalValid()).toBeLessThan(first);
      expect(booster.numOutputs()).toBe(1);

      const pred = booster.predict(valid);
      expect(pred).toBeInstanceOf(Float64Array);
      expect(pred.length).toBe(100);

      const text = booster.save();
      expect(text.length).toBeGreaterThan(100);
      const loaded = engine.loadBooster(name, text);
      const pred2 = loaded.predict(valid);
      let maxDiff = 0;
      for (let i = 0; i < pred.length; i++) maxDiff = Math.max(maxDiff, Math.abs((pred[i] ?? 0) - (pred2[i] ?? 0)));
      expect(maxDiff).toBeLessThanOrEqual(1e-9);

      const imp = booster.importanceGain(4);
      expect(imp.length).toBe(4);
      expect(imp.indexOf(Math.max(...imp))).toBe(0);
      loaded.free();
    } finally {
      booster.free();
      valid.free();
      train.free();
    }
  }, 60_000);

  it('throws EngineError for an invalid objective', () => {
    const tr = makeData(50, 4, 3);
    const train = engine.createDataset(name, tr.x, 50, 4, tr.y, []);
    try {
      let err: unknown;
      try {
        engine.createBooster(name, train, { objective: 'nope' });
      } catch (e) {
        err = e;
      }
      expect(err).toBeInstanceOf(EngineError);
      expect((err as EngineError).message.length).toBeGreaterThan(0);
    } finally {
      train.free();
    }
  }, 60_000);

  it('does not leak the heap across 200 freed datasets', () => {
    const tr = makeData(500, 4, 4);
    const before = engine.heapBytes();
    for (let i = 0; i < 200; i++) {
      engine.createDataset(name, tr.x, 500, 4, tr.y, []).free();
    }
    expect(engine.heapBytes() - before).toBeLessThanOrEqual(16 * 1024 * 1024);
  }, 60_000);

  it('rejects use after free and tolerates double free', () => {
    const tr = makeData(50, 4, 5);
    const train = engine.createDataset(name, tr.x, 50, 4, tr.y, []);
    const booster = engine.createBooster(name, train, params());
    booster.free();
    booster.free();
    expect(() => booster.update()).toThrow(EngineError);
    train.free();
    train.free();
    expect(() => engine.createBooster(name, train, params())).toThrow(EngineError);
  }, 60_000);
});

describe('engine type', () => {
  it('loadEngine result satisfies Engine', () => {
    const e: Engine = engine;
    expect(e).toBeDefined();
  });
});
