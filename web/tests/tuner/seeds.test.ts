// Averaging extra seeds of the winning settings (finish.ts `seedAverage`), on the fake engine.
import { describe, expect, it } from 'vitest';
import { subset, type Encoded, type Schema } from '../../src/data/encode';
import { evaluate, finish, seedAverage, SEED_MAX_CELLS, type FinishContext } from '../../src/tuner/finish';
import { refitModel } from '../../src/tuner/helper';
import { correct, fitCalibration, type HoldoutCheck } from '../../src/tuner/metrics';
import { likelyRange } from '../../src/tuner/likely';
import { validTargets } from '../../src/tuner/trial';
import type { EngineResult } from '../../src/tuner/tune';
import type { Task } from '../../src/types';
import { FakeEngine, type PredictCtx } from './fakeEngine';

const SEED = 42;
const ROUNDS = 5; // the fake clock moves 1 ms a round: each training costs 5 ms
type Answer = (x: number, seed: number) => number;

const noisy: Answer = (x, seed) => Math.min(0.99, Math.max(0.01, 0.1 + 0.8 * x + 0.15 * Math.sin(seed * 1.7 + x * 97)));
const worse: Answer = (x, seed) => (seed === SEED ? x : x + 0.5);
const same: Answer = (x) => x + 0.1;

function fakeOf(answer: Answer): FakeEngine {
  return new FakeEngine({ loadable: true, predict: (c: PredictCtx) => Float64Array.from({ length: c.rows }, (_, r) => answer(c.x[r * c.cols]!, Number(c.params.seed))) });
}

/** One column x in 0..1; the answer is x (regression) or x > 0.5 (binary). Every fifth row set aside. */
function data(task: Task, rows = 80): { all: Encoded; dev: Encoded; test: Int32Array } {
  const x = Float32Array.from({ length: rows }, (_, i) => (i + 0.5) / rows);
  const y = Float32Array.from(x, (v, i) => (task === 'binary' ? (v > 0.5 !== (i % 7 === 0) ? 1 : 0) : v));
  const all: Encoded = { x, y, rows, cols: 1, catIdx: [], droppedRows: 0 };
  const test = Int32Array.from({ length: rows / 5 }, (_, k) => k * 5 + 2);
  const rest = Int32Array.from({ length: rows }, (_, i) => i).filter((i) => i % 5 !== 2);
  const dev: Encoded = { ...subset(all, rest), folds: [0, 1].map((f) => ({ train: Int32Array.from({ length: rest.length }, (_, i) => i).filter((i) => i % 2 !== f), valid: Int32Array.from({ length: rest.length }, (_, i) => i).filter((i) => i % 2 === f) })) };
  return { all, dev, test };
}

const mean = (xs: number[], answer: Answer, seeds = [SEED, SEED + 1, SEED + 2]) => Float64Array.from(xs, (v) => seeds.reduce((n, s) => n + answer(v, s), 0) / seeds.length);

async function setup(answer: Answer, task: Task, over: Partial<FinishContext> = {}, rows = 80) {
  const fake = fakeOf(answer);
  const { all, dev, test } = data(task, rows);
  const ctl = { now: fake.now, yieldToEvents: async () => {}, stopped: () => false };
  const c: FinishContext = { all, dev, test, task, numClass: 1, schema: {} as Schema, seed: SEED, seedBudgetMs: 1_000_000, ctl, onStep: () => {}, ...over };
  const modelText = (await refitModel(fake, 'xgboost', dev, task, 1, {}, ROUNDS, SEED, ctl)).modelText;
  const oof = dev.folds!.map((f) => Float64Array.from(f.valid, (i) => answer(dev.x[i]!, SEED)));
  const r: EngineResult = { engine: 'xgboost', version: '3.4.2', params: {}, rounds: ROUNDS, scores: { tuning: 1 }, check: {} as HoldoutCheck, trials: 1, modelText, importance: [1], oof };
  const testData = subset(all, test);
  const rawTest = Float64Array.from(testData.x, (v) => answer(v, SEED));
  const targets = validTargets(dev, dev.folds!);
  return { fake, c, r, testData, rawTest, targets, dev };
}

describe('averaging more seeds of the best settings', () => {
  it('keeps them when the validation rows say the average does at least as well, and answers for the rows set aside as the average', async () => {
    const s = await setup(noisy, 'regression');
    const got = await seedAverage(s.fake, s.r, s.c, s.targets, s.testData, s.rawTest);
    expect(got).not.toBeNull();
    expect(got!.texts).toHaveLength(2);
    expect(got!.importance).toHaveLength(2);
    s.dev.folds!.forEach((f, i) => expect(Array.from(got!.oof[i]!)).toEqual(Array.from(mean(Array.from(f.valid, (k) => s.dev.x[k]!), noisy)).map((v) => expect.closeTo(v, 12))));
    expect(Array.from(got!.rawTest!)).toEqual(Array.from(mean(Array.from(s.testData.x), noisy)).map((v) => expect.closeTo(v, 12)));
  });

  it('drops them when the average does worse, or when the seed changes nothing', async () => {
    for (const answer of [worse, same]) {
      const s = await setup(answer, 'regression');
      const before = s.fake.boostersCreated;
      expect(await seedAverage(s.fake, s.r, s.c, s.targets, s.testData, s.rawTest)).toBeNull();
      // Only the trainings on the folds: none on every row.
      expect(s.fake.boostersCreated - before).toBe(4);
    }
  });

  it('stops when its time is up', async () => {
    const s = await setup(noisy, 'regression', { seedBudgetMs: 12 });
    const before = s.fake.boostersCreated;
    expect(await seedAverage(s.fake, s.r, s.c, s.targets, s.testData, s.rawTest)).toBeNull();
    expect(s.fake.boostersCreated - before).toBe(3);
    const none = await setup(noisy, 'regression', { seedBudgetMs: 0 });
    const at = none.fake.boostersCreated;
    expect(await seedAverage(none.fake, none.r, none.c, none.targets, none.testData, none.rawTest)).toBeNull();
    expect(none.fake.boostersCreated).toBe(at);
  });

  it('is skipped for too many cells, several labels and forecasts', async () => {
    const big = await setup(noisy, 'regression');
    const wide: Encoded = { ...big.c.all, rows: SEED_MAX_CELLS + 1 };
    const tries: [typeof big, Partial<FinishContext>][] = [
      [big, { all: wide }],
      [await setup(noisy, 'regression'), { task: 'multilabel' }],
      [await setup(noisy, 'regression'), { schema: { forecast: {} } as unknown as Schema }],
    ];
    for (const [s, over] of tries) {
      const before = s.fake.boostersCreated;
      expect(await seedAverage(s.fake, s.r, { ...s.c, ...over }, s.targets, s.testData, s.rawTest)).toBeNull();
      expect(s.fake.boostersCreated).toBe(before);
    }
  });

  it('reports, for the model it saves, the averaged answers, the correction fitted on them and the scores they get', async () => {
    const s = await setup(noisy, 'binary', {}, 200);
    const [one] = await finish(s.fake, [s.r], { ...s.c, seedBudgetMs: 0 });
    const [avg] = await finish(s.fake, [s.r], s.c);
    expect(one!.seeds).toBeUndefined();
    expect(avg!.seeds).toHaveLength(2);
    // The correction: fitted on the averaged validation answers.
    const y: number[] = [];
    const p: number[] = [];
    s.dev.folds!.forEach((f) => {
      const m = mean(Array.from(f.valid, (k) => s.dev.x[k]!), noisy);
      f.valid.forEach((k, j) => { y.push(s.dev.y[k]!); p.push(m[j]!); });
    });
    const cal = fitCalibration(y, p);
    expect(cal).not.toBeNull();
    expect(avg!.schema.calibration).toEqual(cal);
    // The answers for the rows set aside: the average of models that never saw them, then corrected.
    const want = correct(mean(Array.from(s.testData.x), noisy), 'binary', 1, cal);
    expect(Array.from(avg!.testPred!)).toEqual(Array.from(want).map((v) => expect.closeTo(v, 12)));
    expect(Array.from(avg!.testPred!)).not.toEqual(Array.from(one!.testPred!));
    const { scores, check } = evaluate('binary', [{ y: s.testData.y, pred: avg!.testPred! }], 1);
    expect(avg!.result.scores).toMatchObject(scores);
    expect(avg!.result.check).toEqual(check);
    expect(avg!.result.scores.tuning).toBeLessThan(1);
  });
});

describe('the likely range of each number', () => {
  it('is measured on the rows set aside, with the answers of the model that is saved', async () => {
    const s = await setup(noisy, 'regression', {}, 200);
    const [avg] = await finish(s.fake, [s.r], s.c);
    expect(avg!.seeds).toHaveLength(2);
    expect(avg!.schema.likely).toEqual(likelyRange(s.testData.y, avg!.testPred!, 0));
    expect(avg!.schema.likely!.rows).toBe(40);
    const [one] = await finish(s.fake, [s.r], { ...s.c, seedBudgetMs: 0 });
    expect(one!.schema.likely).toEqual(likelyRange(s.testData.y, s.rawTest, 0));
  });
  it('comes from the validation rows when none were set aside', async () => {
    const s = await setup(noisy, 'regression', {}, 200);
    const [one] = await finish(s.fake, [s.r], { ...s.c, all: s.dev, test: null, seedBudgetMs: 0 });
    expect(one!.schema.likely!.rows).toBe(s.dev.rows);
  });
  it('is left out with too few rows set aside, for answers that are not numbers, and for a forecast', async () => {
    const few = await setup(noisy, 'regression', {}, 80);
    expect((await finish(few.fake, [few.r], { ...few.c, seedBudgetMs: 0 }))[0]!.schema).not.toHaveProperty('likely');
    const yes = await setup(noisy, 'binary', {}, 200);
    expect((await finish(yes.fake, [yes.r], { ...yes.c, seedBudgetMs: 0 }))[0]!.schema).not.toHaveProperty('likely');
    const ahead = await setup(noisy, 'regression', { schema: { forecast: {} } as unknown as Schema }, 200);
    expect((await finish(ahead.fake, [ahead.r], { ...ahead.c, seedBudgetMs: 0 }))[0]!.schema).not.toHaveProperty('likely');
  });
});
