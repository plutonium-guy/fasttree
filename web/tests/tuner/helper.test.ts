import { describe, it, expect } from 'vitest';
import type { Encoded } from '../../src/data/encode';
import { EngineError } from '../../src/engine/types';
import { HelperCore, RemoteHelper, finishThreads, helperCount, planCores, threadsEach, threadsFor, type HelperPort, type HelperRequest, type HelperResponse } from '../../src/tuner/helper';
import { holdoutCheck } from '../../src/tuner/metrics';
import { DEFAULTS } from '../../src/tuner/spaces';
import { tune, type TuneOptions } from '../../src/tuner/tune';
import { FakeEngine, type FakeOptions } from './fakeEngine';

const ROWS = 50;
const enc: Encoded = {
  x: Float32Array.from({ length: ROWS * 2 }, (_, i) => i % 7),
  y: Float32Array.from({ length: ROWS }, (_, i) => i),
  rows: ROWS, cols: 2, catIdx: [], droppedRows: 0,
};
const tick = () => new Promise<void>((r) => setTimeout(r, 0));

/** A helper worker in the same thread: messages are delivered on a later turn, as between real workers. */
function fakeWorker(opts: FakeOptions = {}, breakOn?: (r: HelperRequest) => boolean) {
  const engine = new FakeEngine(opts);
  const port: HelperPort & { terminated: boolean } = {
    terminated: false,
    onmessage: null,
    onerror: null,
    postMessage(r) {
      void tick().then(() => {
        if (port.terminated) return;
        if (breakOn?.(r)) port.onerror?.(new Error('boom'));
        else core.handle(structuredClone(r));
      });
    },
    terminate() {
      port.terminated = true;
    },
  };
  const core = new HelperCore(
    { loadEngine: async () => engine, now: engine.now, yieldToEvents: tick },
    (r: HelperResponse) => void tick().then(() => port.onmessage?.({ data: structuredClone(r) })),
  );
  return { port, engine };
}

const remote = (w: ReturnType<typeof fakeWorker>) =>
  new RemoteHelper(w.port, { type: 'init', e: enc, task: 'regression', numClass: 0, seed: 42 });

describe('helper', () => {
  it('runs a trial and a refit in the other worker', async () => {
    const w = fakeWorker({ msPerUpdate: 1 });
    const h = remote(w);
    const rounds: number[] = [];
    const out = await h.runTrial('xgboost', DEFAULTS.xgboost, [], 1000, (r) => rounds.push(r));
    expect(out.bestRound).toBeGreaterThan(0);
    expect(out.check.kind).toBe('points');
    expect(rounds[0]).toBe(10);
    const fit = await h.refit('lightgbm', DEFAULTS.lightgbm, 7);
    expect(fit.modelText).toBe('fake:lightgbm:rounds=7');
    expect(fit.importance).toEqual([1, 2]);
    h.dispose();
    expect(w.port.terminated).toBe(true);
  });

  it('passes on a refusal by the library as EngineError, and stays usable', async () => {
    const w = fakeWorker({ failCreate: (_e, trial) => trial === 1 });
    const h = remote(w);
    await expect(h.runTrial('xgboost', DEFAULTS.xgboost, [], 1000, () => {})).rejects.toBeInstanceOf(EngineError);
    await expect(h.runTrial('xgboost', DEFAULTS.xgboost, [], 1000, () => {})).resolves.toBeDefined();
  });

  it('a broken worker rejects what is waiting and everything after', async () => {
    const w = fakeWorker({}, (r) => r.type === 'trial');
    const h = remote(w);
    await expect(h.runTrial('xgboost', DEFAULTS.xgboost, [], 1000, () => {})).rejects.toThrow(/stopped unexpectedly/);
    await expect(h.refit('xgboost', DEFAULTS.xgboost, 3)).rejects.toThrow(/stopped unexpectedly/);
  });

  it('stop ends a refit with "cancelled"', async () => {
    const w = fakeWorker({ msPerUpdate: 100 });
    const h = remote(w);
    const p = h.refit('xgboost', DEFAULTS.xgboost, 100_000);
    await tick();
    await tick();
    h.stop();
    await expect(p).rejects.toThrow('cancelled');
  });

  it('a stop sent before the helper has even started still ends the trial queued behind it', async () => {
    const w = fakeWorker({ msPerUpdate: 1 });
    const h = remote(w);
    const p = h.runTrial('xgboost', DEFAULTS.xgboost, [], 1_000_000, () => {});
    h.stop(); // arrives while init is still loading the engine
    const out = await p;
    expect(out.state).toBe('cut');
    expect(out.curve.length).toBeLessThan(20);
    // A job sent after the stop is not affected by it.
    await expect(h.refit('xgboost', DEFAULTS.xgboost, 3)).resolves.toMatchObject({ modelText: 'fake:xgboost:rounds=3' });
  });

  it('counts helpers by cores and by the size of the data', () => {
    expect(helperCount(1, 1000)).toBe(0);
    expect(helperCount(2, 1000)).toBe(0);
    expect(helperCount(4, 1000)).toBe(2);
    expect(helperCount(16, 1000)).toBe(3);
    expect(helperCount(16, 60 * 1024 * 1024)).toBe(1);
    expect(helperCount(16, 500 * 1024 * 1024)).toBe(0);
  });
});

describe('tune with helpers', () => {
  async function run(helpers: number, breakFirst = false) {
    const main = new FakeEngine({ msPerUpdate: 10 });
    const workers = Array.from({ length: helpers }, (_, i) => fakeWorker({ msPerUpdate: 10 }, breakFirst && i === 0 ? (r) => r.type === 'trial' : undefined));
    const hs = workers.map(remote);
    const seen: number[] = [];
    const opts: TuneOptions = {
      effort: 'quick', seed: 42, now: main.now, cancelled: () => false, discard: () => false,
      onProgress: (p) => seen.push(p.workers ?? 0), yieldToEvents: tick, helpers: hs, budgetMs: 3000,
    };
    const results = await tune(main, enc, 'regression', 0, opts);
    for (const h of hs) h.dispose();
    return { main, workers, results, seen };
  }

  it('runs trials on the helpers as well, and both engines get a model', async () => {
    const { main, workers, results, seen } = await run(2);
    expect(results.map((r) => r.engine).sort()).toEqual(['lightgbm', 'xgboost']);
    for (const r of results) expect(r.modelText).toMatch(/^fake:/);
    expect(workers.every((w) => w.engine.boostersCreated > 0)).toBe(true);
    expect(seen[0]).toBe(3);
    // More trials in the same time than one worker alone.
    const alone = await run(0);
    const total = (x: Awaited<ReturnType<typeof run>>) => x.results.reduce((n, r) => n + r.trials, 0);
    expect(total({ main, workers, results, seen })).toBeGreaterThan(total(alone));
    expect(main.datasetsFreed).toBe(main.datasetsCreated);
    expect(main.boostersFreed).toBe(main.boostersCreated);
  });

  it('gives up at once when both libraries refuse their default settings', async () => {
    const refuse: FakeOptions = { msPerUpdate: 10, failCreate: () => true };
    const main = new FakeEngine(refuse);
    const hs = [fakeWorker(refuse), fakeWorker(refuse)].map(remote);
    await expect(tune(main, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: main.now, cancelled: () => false, discard: () => false,
      onProgress: () => {}, yieldToEvents: tick, helpers: hs, budgetMs: 60_000,
    })).rejects.toThrow(/No model could be trained/);
    expect(main.boostersCreated + main.time).toBeLessThan(100);
    for (const h of hs) h.dispose();
  });

  it('carries on when a helper breaks', async () => {
    const { results, seen } = await run(2, true);
    expect(results.length).toBe(2);
    expect(seen.at(-1)).toBe(2);
  });
});

describe('holdoutCheck', () => {
  it('samples number pairs and counts class answers', () => {
    const y = Float32Array.from({ length: 1000 }, (_, i) => i);
    const points = holdoutCheck('regression', [{ y, pred: Float64Array.from(y, (v) => v + 1) }], 1);
    if (points.kind !== 'points') throw new Error('kind');
    expect(points.actual.length).toBeLessThanOrEqual(400);
    expect(points.predicted[1]! - points.actual[1]!).toBe(1);

    const table = holdoutCheck('binary', [{ y: Float32Array.from([0, 0, 1, 1]), pred: Float64Array.from([0.1, 0.9, 0.8, 0.7]) }], 1);
    expect(table).toMatchObject({ kind: 'table', counts: [[1, 1], [0, 2]] });
    const multi = holdoutCheck('multiclass', [{ y: Float32Array.from([2, 0]), pred: Float64Array.from([0.1, 0.2, 0.7, 0.2, 0.5, 0.3]) }], 3);
    expect(multi).toEqual({ kind: 'table', counts: [[0, 1, 0], [0, 0, 0], [0, 0, 1]] });
  });
});

describe('repeatable thread plan (the option)', () => {
  it('plans the same on every machine with 4 or more cores', () => {
    const plan = (cores: number, bytes: number, cells: number) => {
      const c = planCores(cores);
      const n = helperCount(c, bytes);
      return { n, each: threadsFor(cells, threadsEach(c, 1 + n)) };
    };
    for (const [bytes, cells] of [[1000, 5000], [60e6, 15e6]] as const) {
      const base = plan(4, bytes, cells);
      for (const cores of [5, 8, 12, 64]) expect(plan(cores, bytes, cells)).toEqual(base);
    }
  });
  it('keeps the small-machine plan unchanged', () => {
    expect([1, 2, 3].map(planCores)).toEqual([1, 2, 3]);
    expect(helperCount(planCores(3), 1000)).toBe(1);
    expect(helperCount(planCores(2), 1000)).toBe(0);
  });
  it('finishing uses min(4, available) threads, and 1 where threads are absent', () => {
    expect(finishThreads(5_000_000, 12)).toBe(4);
    expect(finishThreads(5_000_000, 8)).toBe(4);
    expect(finishThreads(5_000_000, 4)).toBe(4);
    expect(finishThreads(5_000_000, 3)).toBe(3);
    expect(finishThreads(5_000_000, 1)).toBe(1);
    expect(finishThreads(1000, 8)).toBe(1);
  });
});

describe('default thread plan (option off)', () => {
  it('uses every core but one, shared out, and every thread to finish', () => {
    expect(threadsEach(12, 1)).toBe(11);
    expect(threadsEach(12, 3)).toBe(3);
    expect(threadsFor(5_000_000, 12)).toBe(8);
    expect(threadsFor(5_000_000, 3)).toBe(3);
  });
});
