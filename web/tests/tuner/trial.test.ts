import { describe, it, expect } from 'vitest';
import { prepareData, runTrial, YIELD_INTERVAL_MS, type TrialControl } from '../../src/tuner/trial';
import { EngineError } from '../../src/engine/types';
import { DEFAULTS, engineParams } from '../../src/tuner/spaces';
import type { FinishedTrial } from '../../src/tuner/tpe';
import type { Encoded } from '../../src/data/encode';
import type { Fold } from '../../src/data/split';
import { FakeEngine, type FakeOptions } from './fakeEngine';

const ROWS = 10;
const enc: Encoded = {
  x: Float32Array.from({ length: ROWS * 2 }, (_, i) => i),
  y: Float32Array.from({ length: ROWS }, (_, i) => i * 10),
  rows: ROWS, cols: 2, catIdx: [1], droppedRows: 0,
};
const folds: Fold[] = [
  { train: Int32Array.from([2, 3, 4, 5, 6, 7, 8, 9]), valid: Int32Array.from([0, 1]) },
  { train: Int32Array.from([0, 1, 2, 3, 4, 5, 6, 7]), valid: Int32Array.from([8, 9]) },
];

function setup(opts: FakeOptions = {}) {
  const fake = new FakeEngine(opts);
  const data = prepareData(fake, 'xgboost', enc, folds, 'regression', 0);
  return { fake, data };
}
const ctl = (fake: FakeEngine, over: Partial<TrialControl> = {}): TrialControl => ({
  deadline: Infinity, now: fake.now, cancelled: () => false, yieldToEvents: async () => {}, ...over,
});
// eta 0.1 gives the old patience of 50 rounds
const P = { ...DEFAULTS.xgboost, eta: 0.1 };

describe('prepareData', () => {
  it('builds one train and one valid dataset per fold and frees them all', () => {
    const { fake, data } = setup();
    expect(data.folds).toHaveLength(2);
    expect(data.cols).toBe(2);
    expect(data.catIdx).toEqual([1]);
    expect(fake.datasetsCreated).toBe(4);
    expect(data.folds[0]!.train.rows).toBe(8);
    expect(data.folds[0]!.valid.rows).toBe(2);
    expect(Array.from(data.folds[1]!.yValid)).toEqual([80, 90]);
    expect(fake.datasets[1]!.reference).toBe(fake.datasets[0]);
    data.free();
    expect(fake.datasetsFreed).toBe(4);
  });
});

describe('runTrial', () => {
  it('advances folds in lockstep; value is the min fold-mean; stops 50 rounds after the best', async () => {
    // fold0 (r-4)^2+1, fold1 (r-6)^2+1 -> mean minimal at r=5 with value 2
    const { fake, data } = setup({ curve: (c) => (c.fold === 0 ? (c.round - 4) ** 2 : (c.round - 6) ** 2) + 1 });
    const rounds: number[] = [];
    const out = await runTrial(fake, 'xgboost', data, P, [], ctl(fake, { onRound: (r) => rounds.push(r) }));
    expect(out.state).toBe('done');
    expect(out.bestRound).toBe(5);
    expect(out.value).toBe(2);
    expect(out.curve).toHaveLength(55);
    expect(out.curve[4]).toBe(2);
    expect(rounds).toEqual(Array.from({ length: 55 }, (_, i) => i + 1));
    expect(fake.boosters.map((b) => b.rounds)).toEqual([55, 55]);
    expect(out.params).toEqual(P);
  });

  it('does not count an equal value as an improvement', async () => {
    const { fake, data } = setup({ curve: (c) => (c.round <= 30 ? 1 / c.round : 1 / 30) });
    const out = await runTrial(fake, 'xgboost', data, P, [], ctl(fake));
    expect(out.bestRound).toBe(30);
    expect(out.curve).toHaveLength(80);
  });

  it('hard-caps at 2,000 rounds', async () => {
    const { fake, data } = setup();
    const out = await runTrial(fake, 'xgboost', data, P, [], ctl(fake));
    expect(out.state).toBe('done');
    expect(out.bestRound).toBe(2000);
    expect(out.curve).toHaveLength(2000);
    expect(fake.boosters[0]!.rounds).toBe(2000);
  });

  it('passes engineParams with the control seed to every fold booster', async () => {
    const { fake, data } = setup();
    await runTrial(fake, 'xgboost', data, P, [], ctl(fake, { seed: 7, deadline: 1 }));
    const want = engineParams('xgboost', 'regression', 0, P, 7);
    expect(fake.boosters.map((b) => b.params)).toEqual([want, want]);
  });

  it("returns 'pruned' when the median pruner fires, freeing its boosters", async () => {
    const history: FinishedTrial[] = Array.from({ length: 5 }, () => ({ params: {}, value: 1, curve: Array(20).fill(1) }));
    const { fake, data } = setup({ curve: () => 10 });
    const out = await runTrial(fake, 'xgboost', data, P, history, ctl(fake));
    expect(out.state).toBe('pruned');
    expect(out.curve).toHaveLength(10);
    expect(out.value).toBe(10);
    expect(fake.boostersFreed).toBe(fake.boostersCreated);
  });

  it("returns 'cut' with the best round so far when the deadline passes", async () => {
    // 2 folds x 1 ms per update -> 2 ms per round; round 11 ends at t=22 >= 21
    const { fake, data } = setup({ curve: (c) => (c.round - 5) ** 2 });
    const out = await runTrial(fake, 'xgboost', data, P, [], ctl(fake, { deadline: 21 }));
    expect(out.state).toBe('cut');
    expect(out.curve).toHaveLength(11);
    expect(out.bestRound).toBe(5);
    expect(out.value).toBe(0);
    expect(fake.boostersFreed).toBe(2);
  });

  it("returns 'cut' when cancelled", async () => {
    const { fake, data } = setup();
    const out = await runTrial(fake, 'xgboost', data, P, [], ctl(fake, { cancelled: () => fake.time >= 6 }));
    expect(out.state).toBe('cut');
    expect(out.bestRound).toBe(3);
    expect(fake.boostersFreed).toBe(2);
  });

  it('scores come from predict(valid, bestRound) per fold, averaged', async () => {
    const { fake, data } = setup({
      curve: (c) => (c.round - 3) ** 2,
      predict: (c) => Float64Array.from(c.y!, (v) => v + c.fold + 1), // MAE 1 on fold 0, 2 on fold 1
    });
    const out = await runTrial(fake, 'xgboost', data, P, [], ctl(fake));
    expect(out.bestRound).toBe(3);
    expect(out.scores.tuning).toBe(out.value);
    expect(out.scores.mae).toBeCloseTo(1.5, 12);
    for (const [i, b] of fake.boosters.entries()) {
      expect(b.predictCalls).toHaveLength(1);
      expect(b.predictCalls[0]!.numIteration).toBe(3);
      expect(b.predictCalls[0]!.dataset).toBe(data.folds[i]!.valid);
    }
  });

  it('throws EngineError on a non-finite metric and frees its boosters', async () => {
    const { fake, data } = setup({ curve: (c) => (c.round === 4 ? NaN : 1) });
    await expect(runTrial(fake, 'xgboost', data, P, [], ctl(fake))).rejects.toThrow(EngineError);
    expect(fake.boostersCreated).toBe(2);
    expect(fake.boostersFreed).toBe(2);
  });

  it('frees boosters already created when a later createBooster throws', async () => {
    const fake = new FakeEngine();
    const data = prepareData(fake, 'xgboost', enc, folds, 'regression', 0);
    const orig = fake.createBooster.bind(fake);
    let n = 0;
    fake.createBooster = (...a) => {
      if (++n === 2) throw new EngineError('boom');
      return orig(...a);
    };
    await expect(runTrial(fake, 'xgboost', data, P, [], ctl(fake))).rejects.toThrow('boom');
    expect(fake.boostersFreed).toBe(fake.boostersCreated);
  });

  it(`awaits yieldToEvents once every ${YIELD_INTERVAL_MS} ms of training`, async () => {
    expect(YIELD_INTERVAL_MS).toBe(50);
    // 2 folds x 5 ms = 10 ms per round; deadline 300 -> 30 rounds; yields after rounds 5, 10, ..., 30
    const { fake, data } = setup({ msPerUpdate: 5 });
    const at: number[] = [];
    const out = await runTrial(fake, 'xgboost', data, P, [], ctl(fake, {
      deadline: 300,
      yieldToEvents: async () => { at.push(fake.boosters[0]!.rounds); },
    }));
    expect(out.curve).toHaveLength(30);
    expect(at).toEqual([5, 10, 15, 20, 25, 30]);
  });

  it("a cancel delivered during a yield ends the trial as 'cut' at that round", async () => {
    const { fake, data } = setup({ msPerUpdate: 5 });
    let cancel = false;
    let yields = 0;
    const out = await runTrial(fake, 'xgboost', data, P, [], ctl(fake, {
      cancelled: () => cancel,
      yieldToEvents: async () => { if (++yields === 2) cancel = true; },
    }));
    expect(out.state).toBe('cut');
    expect(out.curve).toHaveLength(10);
    expect(fake.boostersFreed).toBe(2);
  });
});

import { patience } from '../../src/tuner/trial';
describe('patience', () => {
  it('scales with the learning rate and stays in 20..100', () => {
    expect(patience({ eta: 0.1 })).toBe(50);
    expect(patience({ learning_rate: 0.3 })).toBe(20);
    expect(patience({ eta: 0.01 })).toBe(100);
    expect(patience({ learning_rate: 0.05 })).toBe(100);
    expect(patience({ max_depth: 3 })).toBe(50);
  });
});

describe('LightGBM bins', () => {
  const lgb = () => {
    const fake = new FakeEngine();
    return { fake, data: prepareData(fake, 'lightgbm', enc, folds, 'regression', 0) };
  };
  it('builds the other bins only when a trial asks, once, and frees them', async () => {
    const { fake, data } = lgb();
    expect(fake.datasetsCreated).toBe(4);
    expect(data.foldsFor(255)).toBe(data.folds);
    expect(fake.datasetsCreated).toBe(4);
    await runTrial(fake, 'lightgbm', data, { ...DEFAULTS.lightgbm, max_bin: 63 }, [], ctl(fake, { rounds: 2 }));
    expect(fake.datasetsCreated).toBe(8);
    expect(fake.datasets.slice(4).every((d) => d.bins === 63)).toBe(true);
    expect(fake.datasets.slice(0, 4).every((d) => d.bins === 0)).toBe(true);
    expect(fake.maxBin).toBe(0);
    await runTrial(fake, 'lightgbm', data, { ...DEFAULTS.lightgbm, max_bin: 100 }, [], ctl(fake, { rounds: 2 }));
    expect(fake.datasetsCreated).toBe(8); // 100 snaps to 63: cached
    data.free();
    expect(fake.datasetsFreed).toBe(8);
  });
  it('does not pass max_bin to the booster', async () => {
    const { fake, data } = lgb();
    await runTrial(fake, 'lightgbm', data, { ...DEFAULTS.lightgbm, max_bin: 255 }, [], ctl(fake, { rounds: 1 }));
    expect(fake.boosters[0]!.params).not.toHaveProperty('max_bin');
    expect(fake.datasetsCreated).toBe(4);
    data.free();
  });
});
