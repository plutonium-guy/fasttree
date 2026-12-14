import { describe, it, expect, beforeAll } from 'vitest';
import { loadEngine, EngineError, type EngineHandle, type EngineName } from '../../src/engine/engine';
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

const ROWS = 3000;
const COLS = 5;

function data() {
  const rnd = mulberry32(3);
  const x = new Float32Array(ROWS * COLS);
  const y = new Float32Array(ROWS);
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) x[r * COLS + c] = c === 4 ? Math.floor(rnd() * 4) : rnd();
    y[r] = 3 * x[r * COLS]! + x[r * COLS + 1]! * x[r * COLS + 2]! + x[r * COLS + 4]! + 0.1 * rnd();
  }
  const train = Int32Array.from({ length: 2400 }, (_, i) => (i * 7) % ROWS).sort();
  const inTrain = new Set(train);
  const valid = Int32Array.from({ length: ROWS }, (_, i) => i).filter((i) => !inTrain.has(i));
  return { x, y, train: Int32Array.from(new Set(train)), valid };
}

const pick = (v: Float32Array, idx: Int32Array, cols = 1): Float32Array => {
  const out = new Float32Array(idx.length * cols);
  idx.forEach((r, i) => out.set(v.subarray(r * cols, (r + 1) * cols), i * cols));
  return out;
};

/** Trains 30 rounds and gives the validation predictions and the last metric. */
function fit(engine: EngineHandle, name: EngineName, viaRows: boolean) {
  const d = data();
  const cat = [4];
  let train;
  let valid;
  if (viaRows) {
    const m = engine.uploadMatrix(d.x, ROWS, COLS);
    try {
      train = engine.createDatasetRows(name, m, d.train, pick(d.y, d.train), cat, undefined, undefined, true);
      valid = engine.createDatasetRows(name, m, d.valid, pick(d.y, d.valid), cat, train);
    } finally {
      m.free();
    }
  } else {
    train = engine.createDataset(name, pick(d.x, d.train, COLS), d.train.length, COLS, pick(d.y, d.train), cat);
    valid = engine.createDataset(name, pick(d.x, d.valid, COLS), d.valid.length, COLS, pick(d.y, d.valid), cat, train);
  }
  // Left for the test to use and the engine to drop with the test file: a few small datasets.
  const b = engine.createBooster(name, train, engineParams(name, 'regression', 1, DEFAULTS[name], 1));
  b.setValid(valid);
  let metric = NaN;
  for (let i = 0; i < 30; i++) {
    b.update();
    metric = b.evalValid();
  }
  return { pred: b.predict(valid), metric, trainOnlyPredict: () => b.predict(train) };
}

let engine: EngineHandle;
beforeAll(async () => {
  engine = await loadEngine({ quiet: true, threads: 1 });
}, 60_000);

describe.each(['xgboost', 'lightgbm'] as EngineName[])('datasets from an uploaded matrix: %s', (name) => {
  it('train exactly like datasets made from copied rows', () => {
    const a = fit(engine, name, false);
    const b = fit(engine, name, true);
    expect(b.metric).toBe(a.metric);
    expect(Array.from(b.pred)).toEqual(Array.from(a.pred));
  });

  it('refuses rows outside the matrix', () => {
    const m = engine.uploadMatrix(new Float32Array(10), 5, 2);
    try {
      expect(() => engine.createDatasetRows(name, m, Int32Array.from([0, 5]), new Float32Array(2), [])).toThrow(/out of range/);
    } finally {
      m.free();
    }
  });
});

it('a LightGBM training-only dataset cannot be predicted', () => {
  const r = fit(engine, 'lightgbm', true);
  expect(r.trainOnlyPredict).toThrow(EngineError);
});

// Node gives shared memory without isolation; the threaded module is checked when asked for.
describe.runIf(process.env.FASTTREE_THREADS !== undefined)('threaded engine', () => {
  it('runs 4 threads and gives close results', async () => {
    const mt = await loadEngine({ quiet: true, threads: 4 });
    expect(mt.maxThreads()).toBe(4);
    for (const name of ['xgboost', 'lightgbm'] as EngineName[]) {
      const one = fit(engine, name, true);
      const four = fit(mt, name, true);
      expect(Math.abs(four.metric - one.metric) / one.metric, name).toBeLessThan(1e-3);
    }
    expect(mt.setThreads(2)).toBe(2);
    expect(mt.setThreads(99)).toBe(4);
  }, 60_000);
});
