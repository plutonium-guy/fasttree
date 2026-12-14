import { describe, it, expect } from 'vitest';
import { tune, BUDGETS, type TuneOptions, type TuneProgress, type EngineResult } from '../../src/tuner/tune';
import { DEFAULTS, engineParams } from '../../src/tuner/spaces';
import type { Encoded } from '../../src/data/encode';
import type { EngineName } from '../../src/types';
import { FakeEngine, type FakeOptions } from './fakeEngine';
import { EngineError } from '../../src/engine/types';

const ROWS = 50; // < 2000 -> 5 folds
const enc: Encoded = {
  x: Float32Array.from({ length: ROWS * 2 }, (_, i) => i % 7),
  y: Float32Array.from({ length: ROWS }, (_, i) => i),
  rows: ROWS, cols: 2, catIdx: [], droppedRows: 0,
};
const FOLDS = 5;

interface Seen extends TuneProgress { t: number; }

async function run(fakeOpts: FakeOptions, over: Partial<TuneOptions> = {}) {
  const fake = new FakeEngine(fakeOpts);
  const progress: Seen[] = [];
  const opts: TuneOptions = {
    effort: 'quick', seed: 42, now: fake.now, cancelled: () => false, discard: () => false,
    onProgress: (p) => progress.push({ ...p, bestByEngine: { ...p.bestByEngine }, t: fake.time }),
    yieldToEvents: () => new Promise<void>((r) => setTimeout(r, 0)),
    ...over,
  };
  let results: EngineResult[] | undefined;
  let error: unknown;
  try {
    results = await tune(fake, enc, 'regression', 0, opts);
  } catch (e) {
    error = e;
  }
  const trialStarts = new Map<number, Seen>();
  for (const p of progress) if (p.phase === 'tuning' && !trialStarts.has(p.trial)) trialStarts.set(p.trial, p);
  return { fake, results, error, progress, starts: [...trialStarts.values()] };
}

const expectAllFreed = (fake: FakeEngine) => {
  expect(fake.datasetsFreed).toBe(fake.datasetsCreated);
  expect(fake.boostersFreed).toBe(fake.boostersCreated);
};

describe('tune', () => {
  it('uses the effort budget, DEFAULTS for each first trial, and a quarter-budget cap on it', async () => {
    // 5 folds x 10 ms = 50 ms per round; curve 1/round never stops early.
    const { fake, results, starts, progress } = await run({ msPerUpdate: 10 });
    expect(BUDGETS.quick).toBe(30_000);
    const fold0 = fake.boosters.filter((b) => b.fold === 0);
    const first = (e: EngineName) => fold0.find((b) => b.engine === e && b.trial === 1)!;
    expect(first('xgboost').params).toEqual(engineParams('xgboost', 'regression', 0, DEFAULTS.xgboost, 42));
    expect(first('lightgbm').params).toEqual(engineParams('lightgbm', 'regression', 0, DEFAULTS.lightgbm, 42));
    // xgb starts at 0 -> deadline 7500 -> 150 rounds; lgb starts at 7500 -> deadline 15000 -> 150 rounds
    expect(first('xgboost').rounds).toBe(150);
    expect(first('lightgbm').rounds).toBe(150);
    // the third trial (xgb #2) runs to the global deadline and is not DEFAULTS
    const x2 = fold0.find((b) => b.engine === 'xgboost' && b.trial === 2)!;
    expect(x2.params).not.toEqual(first('xgboost').params);
    expect(x2.rounds).toBe(300);
    expect(starts.map((s) => s.engine)).toEqual(['xgboost', 'lightgbm', 'xgboost']);
    // tuning ends at the budget, then finishing starts
    const fin = progress.filter((p) => p.phase === 'finishing');
    expect(fin.map((p) => p.engine).sort()).toEqual(['lightgbm', 'xgboost']);
    expect(fin.every((p) => p.msLeft === 0)).toBe(true);
    expect(fin[0]!.t).toBe(30_000);
    expect(starts.every((p) => p.t < 30_000)).toBe(true);
    expect(results).toHaveLength(2);
    expectAllFreed(fake);
  });

  it('reports progress at every trial start and pruner checkpoint with msLeft', async () => {
    const { progress } = await run({ msPerUpdate: 10 });
    const t1 = progress.filter((p) => p.phase === 'tuning' && p.trial === 1);
    expect(t1).toHaveLength(1 + 15); // start + rounds 10..150
    expect(t1[0]!.msLeft).toBe(30_000);
    expect(t1[1]!.msLeft).toBe(30_000 - 500);
    const last = progress.filter((p) => p.phase === 'tuning').at(-1)!;
    expect(last.bestByEngine.xgboost).toBeCloseTo(1 / 150);
    expect(last.bestByEngine.lightgbm).toBeCloseTo(1 / 150);
  });

  it('refits each engine on all rows for bestRound rounds with its best params and sorts results', async () => {
    const { fake, results } = await run({
      msPerUpdate: 10,
      curve: (c) => (c.engine === 'lightgbm' ? 0.4 : 1) / c.round,
    });
    const fit = (e: EngineName) => fake.boosters.filter((b) => b.engine === e && b.fold === FOLDS);
    expect(fit('xgboost')).toHaveLength(1);
    expect(fit('lightgbm')).toHaveLength(1);
    const x2 = fake.boosters.find((b) => b.engine === 'xgboost' && b.trial === 2 && b.fold === 0)!;
    expect(fit('xgboost')[0]!.params).toEqual(x2.params);
    expect(fit('xgboost')[0]!.rounds).toBe(300);
    const refitData = fake.datasets.filter((d) => d.rows === ROWS);
    expect(refitData).toHaveLength(2);
    expect(results!.map((r) => r.engine)).toEqual(['lightgbm', 'xgboost']);
    const [lgb, xgb] = results!;
    expect(lgb!.scores.tuning).toBeCloseTo(0.4 / 150);
    expect(lgb!.rounds).toBe(150);
    expect(lgb!.version).toBe('4.7.0');
    expect(lgb!.params).toEqual(DEFAULTS.lightgbm);
    expect(lgb!.trials).toBe(1);
    expect(lgb!.modelText).toBe('fake:lightgbm:rounds=150');
    expect(lgb!.importance).toEqual([1, 2]);
    expect(lgb!.scores.mae).toBeDefined();
    expect(xgb!.scores.tuning).toBeCloseTo(1 / 300);
    expect(xgb!.trials).toBe(2);
    expect(xgb!.version).toBe('3.4.2');
    expect(xgb!.modelText).toBe('fake:xgboost:rounds=300');
  });

  it('alternates until each engine has 10 trials, then gives the leader 7 of every 10', async () => {
    // best at round 1, stops 20 to 100 rounds later (patience follows the rate): shorter trials than 255 ms, so the budget is generous
    const curve = (c: { engine: EngineName; round: number }) => (c.engine === 'lightgbm' ? 0.5 : 0.6) + 0.001 * c.round;
    const { starts, results } = await run({ curve }, { budgetMs: 255 * 260 });
    expect(starts.length).toBeGreaterThanOrEqual(120);
    const order = starts.map((s) => s.engine);
    for (let i = 0; i < 20; i++) expect(order[i]).toBe(i % 2 === 0 ? 'xgboost' : 'lightgbm');
    const next100 = order.slice(20, 120);
    expect(next100.filter((e) => e === 'lightgbm')).toHaveLength(70);
    for (let b = 0; b < 10; b++) {
      expect(next100.slice(b * 10, b * 10 + 10)).toEqual([...Array(7).fill('lightgbm'), ...Array(3).fill('xgboost')]);
    }
    expect(results!.map((r) => r.engine)).toEqual(['lightgbm', 'xgboost']);
  });

  it('re-evaluates the leader at the start of each block', async () => {
    // xgb trial 13 (slot 10 of the first block) becomes the best of all
    const curve = (c: { engine: EngineName; trial: number; round: number }) =>
      (c.engine === 'xgboost' && c.trial === 13 ? 0.1 : c.engine === 'lightgbm' ? 0.5 : 0.6) + 0.001 * c.round;
    const { starts } = await run({ curve }, { budgetMs: 255 * 90 });
    const order = starts.map((s) => s.engine);
    expect(order.slice(20, 30)).toEqual([...Array(7).fill('lightgbm'), ...Array(3).fill('xgboost')]);
    expect(order.slice(30, 40)).toEqual([...Array(7).fill('xgboost'), ...Array(3).fill('lightgbm')]);
  });

  it('both engines appear even when one XGBoost trial is longer than the whole quick budget', async () => {
    // xgb: 5 x 20 ms = 100 ms per round; a 2000-round trial would take 200 s
    const { results, fake } = await run({ msPerUpdate: { xgboost: 20, lightgbm: 1 } });
    expect(results!.map((r) => r.engine).sort()).toEqual(['lightgbm', 'xgboost']);
    expect(fake.boosters.find((b) => b.engine === 'xgboost' && b.trial === 1)!.rounds).toBe(75);
  });

  it('still gives the second engine its first trial when one round overruns the budget', async () => {
    const { results } = await run({ msPerUpdate: { xgboost: 40_000, lightgbm: 1 } });
    expect(results!.map((r) => r.engine).sort()).toEqual(['lightgbm', 'xgboost']);
  });

  it('cancel during tuning stops trials and refits every engine that has a trial', async () => {
    // cancelled from t = 20000 on, i.e. during xgb trial 2 (which started at t = 15000)
    const f = new FakeEngine({ msPerUpdate: 10 });
    const res = await tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => f.time >= 20_000, discard: () => false,
      onProgress: () => {}, yieldToEvents: async () => {},
    });
    expect(res.map((r) => r.engine).sort()).toEqual(['lightgbm', 'xgboost']);
    const x2 = f.boosters.find((b) => b.engine === 'xgboost' && b.trial === 2 && b.fold === 0)!;
    expect(x2.rounds).toBe((20_000 - 15_000) / 50); // stopped at the first round boundary at/after t=20000
    expect(f.boosters.filter((b) => b.fold === 0 && b.engine === 'xgboost')).toHaveLength(2);
    const xRes = res.find((r) => r.engine === 'xgboost')!;
    expect(xRes.trials).toBe(2);
    expect(xRes.rounds).toBe(150); // the cut trial 2 (1/100) is worse than trial 1 (1/150)
    expectAllFreed(f);
  });

  it('cancel before an engine has any trial leaves it out of the result', async () => {
    const f = new FakeEngine({ msPerUpdate: 10 });
    const res = await tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => f.time >= 1000, discard: () => false,
      onProgress: () => {}, yieldToEvents: async () => {},
    });
    expect(res.map((r) => r.engine)).toEqual(['xgboost']);
    expect(res[0]!.rounds).toBe(20);
    expectAllFreed(f);
  });

  it("discard during finishing (after a stop in tuning) rejects with 'cancelled' and frees everything", async () => {
    let finishing = false;
    const f = new FakeEngine({ msPerUpdate: 10 });
    await expect(tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => f.time >= 20_000,
      discard: () => finishing && f.time >= 20_100,
      onProgress: (p) => { if (p.phase === 'finishing') finishing = true; }, yieldToEvents: async () => {},
    })).rejects.toThrow(/^cancelled$/);
    const refits = f.boosters.filter((b) => b.fold === FOLDS);
    expect(refits).toHaveLength(1);
    expect(refits[0]!.rounds).toBe(10); // stopped between refit rounds
    expectAllFreed(f);
  });

  it('discard between engines rejects before the next refit', async () => {
    let finishing = 0;
    const f = new FakeEngine({ msPerUpdate: 10 });
    // turns true once the first engine's refit booster has been freed, i.e. between engines
    await expect(tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => false, discard: () => finishing >= 1 && f.boosters.some((b) => b.fold === FOLDS && b.freed),
      onProgress: (p) => { if (p.phase === 'finishing') finishing++; }, yieldToEvents: async () => {},
    })).rejects.toThrow(/^cancelled$/);
    expect(finishing).toBe(1);
    expect(f.boosters.filter((b) => b.fold === FOLDS)).toHaveLength(1);
    expectAllFreed(f);
  });

  it('discard() has no effect on tuning', async () => {
    let finishing = false;
    const discardCalls: boolean[] = [];
    const f = new FakeEngine({ msPerUpdate: 10 });
    const res = await tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => false,
      discard: () => { discardCalls.push(finishing); return !finishing; }, // true throughout tuning
      onProgress: (p) => { if (p.phase === 'finishing') finishing = true; }, yieldToEvents: async () => {},
    });
    expect(res.map((r) => r.engine).sort()).toEqual(['lightgbm', 'xgboost']);
    expect(f.boosters.find((b) => b.engine === 'xgboost' && b.trial === 2 && b.fold === 0)!.rounds).toBe(300);
    expect(f.time).toBeGreaterThanOrEqual(30_000);
    expect(discardCalls.length).toBeGreaterThan(0);
    expect(discardCalls.every((inFinishing) => inFinishing)).toBe(true); // never consulted while tuning
  });

  it('awaits yieldToEvents before every trial', async () => {
    const f = new FakeEngine({ curve: (c) => 0.5 + 0.001 * c.round });
    let resolved = 0;
    const seen: number[] = [];
    await tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => false, discard: () => false, budgetMs: 255 * 24,
      onProgress: (p) => { if (p.phase === 'tuning' && seen.length < p.trial) seen.push(resolved); },
      yieldToEvents: () => new Promise<void>((r) => setTimeout(() => { resolved++; r(); }, 0)),
    });
    expect(seen.length).toBeGreaterThanOrEqual(10);
    seen.forEach((v, i) => expect(v).toBeGreaterThanOrEqual(i + 1));
  });

  it('a non-finite defaults trial is skipped but the engine keeps getting trials', async () => {
    const { results, fake } = await run({
      msPerUpdate: 10,
      curve: (c) => (c.engine === 'lightgbm' && c.trial === 1 && c.round === 3 ? NaN : 0.5 + 0.001 * c.round),
    });
    const lgb = results!.find((r) => r.engine === 'lightgbm')!;
    expect(lgb).toBeDefined();
    expect(lgb.params).not.toEqual(DEFAULTS.lightgbm);
    expect(lgb.trials).toBeGreaterThanOrEqual(2);
    expect(Number.isFinite(lgb.scores.tuning)).toBe(true);
    expectAllFreed(fake);
  });

  it('an engine with no successful trial is absent from the result', async () => {
    const { results, fake } = await run({ msPerUpdate: 10, curve: (c) => (c.engine === 'xgboost' ? NaN : 1 / c.round) });
    expect(results!.map((r) => r.engine)).toEqual(['lightgbm']);
    expectAllFreed(fake);
  });

  it('rejects when no engine trains, naming the last engine error', async () => {
    const { error, fake } = await run({ failCreate: () => true, msPerCreate: 1000 });
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toMatch(/no model could be trained/i);
    expect((error as Error).message).toMatch(/create failed/);
    expectAllFreed(fake);
  });

  it('stops at once when the first trial of both engines failed', async () => {
    const { error, fake, starts } = await run({ failCreate: () => true });
    expect((error as Error).message).toMatch(/^No model could be trained\./);
    expect((error as Error).message).toMatch(/create failed/);
    expect(starts.map((p) => p.engine)).toEqual(['xgboost', 'lightgbm']);
    expect(fake.time).toBeLessThan(1000);
    expectAllFreed(fake);
  });

  it('keeps tuning when only one engine failed its first trial', async () => {
    const { results, starts } = await run({ msPerUpdate: 10, failCreate: (engine, trial) => engine === 'xgboost' && trial === 1 });
    expect(starts.length).toBeGreaterThan(2);
    expect(results!.map((r) => r.engine).sort()).toEqual(['lightgbm', 'xgboost']);
  });

  it.each(['std::bad_alloc', 'WASM out of memory'])('a memory error (%s) inside a trial ends tuning with that error', async (msg) => {
    const { error, fake, starts } = await run({
      curve: (c) => {
        if (c.engine === 'xgboost' && c.trial === 2 && c.round === 3) throw new EngineError(msg);
        return 1 / c.round;
      },
    });
    expect(error).toBeInstanceOf(EngineError);
    expect((error as Error).message).toBe(msg);
    expect(starts).toHaveLength(3);
    expectAllFreed(fake);
  });

  it('a memory error from the first trial is not swallowed either', async () => {
    const { error, starts } = await run({
      curve: (c) => {
        if (c.engine === 'xgboost' && c.trial === 1) throw new EngineError('std::bad_alloc');
        return 1 / c.round;
      },
    });
    expect((error as Error).message).toBe('std::bad_alloc');
    expect(starts).toHaveLength(1);
  });

  it('propagates unexpected errors and frees everything', async () => {
    const { error, fake } = await run({ curve: (c) => { if (c.trial === 2) throw new Error('bug'); return 1 / c.round; } });
    expect((error as Error).message).toBe('bug');
    expectAllFreed(fake);
  });

  it('is deterministic for a seed', async () => {
    const a = await run({ curve: (c) => 0.5 + 0.001 * c.round + Number(c.params.eta ?? c.params.learning_rate) }, { budgetMs: 255 * 30 });
    const b = await run({ curve: (c) => 0.5 + 0.001 * c.round + Number(c.params.eta ?? c.params.learning_rate) }, { budgetMs: 255 * 30 });
    expect(a.results).toEqual(b.results);
    expect(a.fake.boosters.map((x) => x.params)).toEqual(b.fake.boosters.map((x) => x.params));
  });

  it('reads the clock once per scheduling decision (clock advancing on every read)', async () => {
    // sweep budgets so that, for some of them, a read lands exactly one ms before the deadline
    for (let budgetMs = 2_000; budgetMs < 2_300; budgetMs++) {
      const f = new FakeEngine({ curve: (c) => 0.5 + 0.001 * c.round });
      const res = await tune(f, enc, 'regression', 0, {
        effort: 'quick', seed: 42, now: () => ++f.time, cancelled: () => false, discard: () => false, budgetMs,
        onProgress: () => {}, yieldToEvents: async () => {},
      });
      expect(res).toHaveLength(2);
      expectAllFreed(f);
    }
  });

  it("rejects with 'cancelled' when cancelled before any successful trial", async () => {
    const f = new FakeEngine();
    await expect(tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => true, discard: () => false,
      onProgress: () => {}, yieldToEvents: async () => {},
    })).rejects.toThrow(/^cancelled$/);
    expectAllFreed(f);

    // XGBoost's first trial fails (5 folds x 1 round = 5 ms); the stop arrives before LightGBM's first trial.
    // (When both first trials fail, tuning ends by itself: see 'stops at once when the first trial of both engines failed'.)
    const g = new FakeEngine({ curve: (c) => (c.engine === 'xgboost' ? NaN : 1 / c.round) });
    await expect(tune(g, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: g.now, cancelled: () => g.time >= 5, discard: () => false,
      onProgress: () => {}, yieldToEvents: async () => {},
    })).rejects.toThrow(/^cancelled$/);
    expectAllFreed(g);
  });

  it('a cancel delivered during a yield inside a trial cuts it at that round', async () => {
    // 5 folds x 10 ms = 50 ms per round: a yield after every round
    const f = new FakeEngine({ msPerUpdate: 10 });
    let cancel = false;
    const res = await tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => cancel, discard: () => false,
      onProgress: () => {},
      yieldToEvents: async () => { if (f.boosters.length > 0 && f.boosters[0]!.rounds === 7) cancel = true; },
    });
    expect(res.map((r) => r.engine)).toEqual(['xgboost']);
    expect(res[0]!.rounds).toBe(7);
    expectAllFreed(f);
  });

  it("a discard delivered during a yield inside the refit rejects with 'cancelled'", async () => {
    // refit booster: 10 ms per round -> yields every 5 rounds
    const f = new FakeEngine({ msPerUpdate: 10 });
    let discard = false;
    await expect(tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => false, discard: () => discard,
      onProgress: () => {},
      yieldToEvents: async () => {
        const refit = f.boosters.find((b) => b.fold === FOLDS);
        if (refit && refit.rounds === 5) discard = true;
      },
    })).rejects.toThrow(/^cancelled$/);
    expect(f.boosters.filter((b) => b.fold === FOLDS)).toHaveLength(1);
    expect(f.boosters.find((b) => b.fold === FOLDS)!.rounds).toBe(5);
    expectAllFreed(f);
  });

  it('does not start a non-first trial when the yield before it crosses the deadline', async () => {
    // 255 ms per trial; budget 10 s. Between trials 3 and 4, the yield jumps the clock to the deadline.
    const f = new FakeEngine({ curve: (c) => 0.5 + 0.001 * c.round });
    let trials = 0;
    let jumped = false;
    await tune(f, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: f.now, cancelled: () => false, discard: () => false, budgetMs: 10_000,
      onProgress: (p) => { if (p.phase === 'tuning') trials = Math.max(trials, p.trial); },
      yieldToEvents: async () => {
        const between = f.boostersCreated === f.boostersFreed;
        if (!jumped && between && trials === 3) { f.time = 10_000; jumped = true; }
      },
    });
    expect(jumped).toBe(true);
    expect(trials).toBe(3);
    expectAllFreed(f);
  });
});
