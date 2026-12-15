// After the search: score each library's best model on rows that played no part in the search,
// correct its chances, see whether a mix of the two does better, and train the models that are
// kept on every row.
import { pick, subset, targetsOf, type Encoded, type Schema } from '../data/encode';
import type { Engine } from '../engine/types';
import type { BlendPart } from '../model/modelFile';
import { mix, mixEach, openText } from '../model/open';
import type { Task } from '../types';
import { refitModel } from './helper';
import { calibrate, computeScores, correct, fitCalibration, holdoutCheck, lossOf, reliability, scorecard, snapCut, type Calibration, type CheckSet, type Correction, type HoldoutCheck, type Scores } from './metrics';
import { likelyRange } from './likely';
import { validTargets } from './trial';
import type { EngineResult } from './tune';

/** Where a model's numbers come from: rows set aside before the search, or the rows the search itself validated on. */
export interface CheckedOn {
  kind: 'test' | 'validation'; rows: number;
  /** The rows set aside are the latest ones by this date column, from this date on. Absent: picked at random. */
  latest?: { column: string; from: string };
}

export interface Candidate {
  /** With the final model, its scores and its check. For a blend: the main model's fields. */
  result: EngineResult;
  schema: Schema;
  blend?: BlendPart;
  /** Texts of the same model trained with other seeds, to be averaged with `result.modelText` (see `seedAverage`). */
  seeds?: string[];
  checkedOn: CheckedOn;
  /** Its answers for the test rows (corrected chances), rows * outputs. */
  testPred?: Float64Array;
}

export interface FinishContext {
  /** Every row, and the part the search ran on (with its folds). The same object when nothing was set aside. */
  all: Encoded;
  dev: Encoded;
  /** Rows of `all` set aside, or null. */
  test: Int32Array | null;
  task: Task;
  numClass: number;
  schema: Schema;
  /** Set when the rows set aside are the latest by date. */
  latest?: { column: string; from: string };
  seed: number;
  /** Time left for training extra seeds of the winning settings. Absent or 0: none are trained. */
  seedBudgetMs?: number;
  ctl: { now(): number; yieldToEvents(): Promise<void>; stopped(): boolean };
  onStep(note: string): void;
}

const outputsOf = (task: Task, numClass: number): number => (task === 'multiclass' || task === 'multilabel' ? numClass : 1);

/** The cut-off, as the page keeps it: whole percents, tenths of a percent near the ends, never 0 or 1. */
export const roundCut = snapCut;

/** One column of side-by-side label answers. */
function column(pred: Float64Array, k: number, width: number): Float64Array {
  if (width === 1) return pred;
  const out = new Float64Array(pred.length / width);
  for (let r = 0; r < out.length; r++) out[r] = pred[r * width + k]!;
  return out;
}

/** Scores and the check from true answers and given ones. `sets`: one per label for several labels, else as many as there are. */
export function evaluate(task: Task, sets: CheckSet[], numOutputs: number): { scores: Omit<Scores, 'tuning'>; check: HoldoutCheck } {
  const sums: Record<string, number> = {};
  const counts: Record<string, number> = {};
  for (const s of sets) {
    for (const [k, v] of Object.entries(computeScores(task, s.y, s.pred, numOutputs))) {
      if (v === undefined) continue;
      sums[k] = (sums[k] ?? 0) + v;
      counts[k] = (counts[k] ?? 0) + 1;
    }
  }
  const scores: Omit<Scores, 'tuning'> = {};
  for (const k of Object.keys(sums) as (keyof Omit<Scores, 'tuning'>)[]) scores[k] = sums[k]! / counts[k]!;
  const check = holdoutCheck(task, sets, numOutputs);
  if (task === 'binary' && check.kind === 'table' && sets.length === 1) {
    const card = scorecard(sets[0]!.y, sets[0]!.pred);
    const rel = reliability(sets[0]!.y, sets[0]!.pred);
    if (card) check.card = card;
    if (rel) check.reliability = rel;
  }
  return { scores, check };
}

/** The share of the first model, in tenths, that gives the lowest loss on validation answers; 1 or 0 when mixing does not help. */
export function blendShare(task: Task, numOutputs: number, targets: { y: Float32Array; weights?: Float32Array }[], a: Float64Array[], b: Float64Array[]): { share: number; value: number } {
  const at = (share: number): number => {
    let sum = 0;
    targets.forEach((t, i) => {
      sum += lossOf(task, t.y, share === 1 ? a[i]! : share === 0 ? b[i]! : mix(a[i]!, b[i]!, share), numOutputs, t.weights);
    });
    return sum / targets.length;
  };
  const alone = Math.min(at(1), at(0));
  let best = { share: at(1) <= at(0) ? 1 : 0, value: alone };
  for (let tenth = 1; tenth <= 9; tenth++) {
    const value = at(tenth / 10);
    if (value < best.value) best = { share: tenth / 10, value };
  }
  // A gain this small is noise: keep to one model.
  return best.value < alone * (1 - 1e-3) ? best : { share: at(1) <= at(0) ? 1 : 0, value: alone };
}

/** Most categories for which each is given a share of its own in a mix. */
export const MAX_SHARE_CLASSES = 12;

/**
 * A share per category or label, in tenths, starting from the one share that suits all of them.
 * Null unless that lowers the validation loss by more than noise.
 */
export function sharesEach(
  task: Task, numOutputs: number, targets: { y: Float32Array; weights?: Float32Array; label?: number }[], a: Float64Array[], b: Float64Array[], share: number, value: number,
): { shares: number[]; value: number } | null {
  const shares = new Array<number>(numOutputs).fill(share);
  const tenths = Array.from({ length: 11 }, (_, i) => i / 10);
  let total: number;
  if (task === 'multilabel') {
    // Each label has a model of its own: its share is chosen on its own rows.
    let sum = 0;
    for (let k = 0; k < numOutputs; k++) {
      const mine = targets.map((t, i) => ({ t, i })).filter((x) => (x.t.label ?? 0) === k);
      const at = (s: number): number => mine.reduce((n, x) => n + lossOf('binary', x.t.y, mix(a[x.i]!, b[x.i]!, s), 1, x.t.weights), 0) / Math.max(1, mine.length);
      let best = at(share);
      for (const s of tenths) {
        const v = at(s);
        if (v < best) {
          best = v;
          shares[k] = s;
        }
      }
      sum += best;
    }
    total = sum / numOutputs;
  } else if (task === 'multiclass') {
    // Every try rescores every row: with many categories that is too slow for what it gains.
    if (numOutputs > MAX_SHARE_CLASSES) return null;
    const at = (): number => targets.reduce((n, t, i) => n + lossOf('multiclass', t.y, mixEach(a[i]!, b[i]!, shares, 1, true), numOutputs, t.weights), 0) / targets.length;
    total = at();
    for (let k = 0; k < numOutputs; k++) {
      const start = shares[k]!;
      let best = start;
      for (const s of tenths) {
        shares[k] = s;
        const v = at();
        if (v < total) {
          total = v;
          best = s;
        }
      }
      shares[k] = best;
    }
  } else return null;
  if (shares.every((s) => s === share) || !(total < value * (1 - 1e-3))) return null;
  return { shares, value: total };
}

function normalised(v: number[]): number[] {
  let sum = 0;
  for (const x of v) sum += x;
  return sum > 0 ? v.map((x) => x / sum) : v;
}

/** Seed averaging is skipped when rows x columns pass this: each extra seed costs a full training (and 5 more on the folds to check it). */
export const SEED_MAX_CELLS = 1_000_000;
/** Extra seeds trained and averaged with the main one. */
const EXTRA_SEEDS = 2;

/** What averaging extra seeds gives, measured the way a single model is. */
interface SeedRun {
  /** Texts of the extra seeds trained on every row, to save beside the main one. */
  texts: string[];
  /** The averaged answers for the search's validation rows, fold by fold (as `EngineResult.oof`). */
  oof: Float64Array[];
  /** The averaged answers for the rows set aside, of models that learned from the search's rows only; null when none were set aside. */
  rawTest: Float64Array | null;
  /** Mean validation loss of the average (as `Scores.tuning`). */
  tuning: number;
  /** Importance of each extra seed trained on every row. */
  importance: number[][];
}

/**
 * Trains `EXTRA_SEEDS` more seeds of `r`'s settings. They are first tried on the search's own validation rows
 * (trained on each fold's training rows, averaged with the answers `r.oof` already holds); they are kept only
 * when that is at least as good as one seed and the seeds change anything at all. Kept: trained again on the
 * search's rows (to answer for the rows set aside, as `r.modelText` does) and on every row (to be saved).
 * The rows set aside play no part in the choice. Null: not kept, or out of time, rows or columns too many,
 * several labels, or a forecast.
 */
export async function seedAverage(engine: Engine, r: EngineResult, c: FinishContext, targets: ReturnType<typeof validTargets>, testData: Encoded | null, rawTest: Float64Array | null): Promise<SeedRun | null> {
  const { task, numClass, dev } = c;
  const folds = dev.folds ?? [];
  const budget = c.seedBudgetMs ?? 0;
  if (budget <= 0 || task === 'multilabel' || c.schema.forecast || folds.length === 0 || !r.oof || r.oof.length !== targets.length || targets.length !== folds.length) return null;
  if (c.all.rows * c.all.cols > SEED_MAX_CELLS) return null;
  if (testData && !rawTest) return null;
  const t0 = c.ctl.now();
  const out = () => c.ctl.stopped() || c.ctl.now() - t0 >= budget;
  const numOutputs = outputsOf(task, numClass);
  const seeds = Array.from({ length: EXTRA_SEEDS }, (_, k) => c.seed + 1 + k);
  const ask = (text: string, rows: Encoded): Float64Array => {
    const m = openText(engine, r.engine, text, task, numClass);
    try {
      return m.ask({ x: rows.x, rows: rows.rows, cols: rows.cols, catIdx: rows.catIdx }).raw;
    } finally {
      m.free();
    }
  };
  const fit = async (rows: Encoded, seed: number) => {
    await c.ctl.yieldToEvents();
    return refitModel(engine, r.engine, rows, task, numClass, r.params, r.rounds, seed, c.ctl);
  };
  c.onStep('Trying more seeds of the best settings');
  let single = 0;
  let averaged = 0;
  // Settings with nothing random in them give the same model whatever the seed: nothing to average.
  let differs = false;
  const oof: Float64Array[] = [];
  for (const [i, f] of folds.entries()) {
    const train = subset(dev, f.train);
    const valid = subset(dev, f.valid);
    const own = r.oof[i]!;
    const sum = Float64Array.from(own);
    for (const seed of seeds) {
      if (out()) return null;
      const raw = ask((await fit(train, seed)).modelText, valid);
      if (raw.length !== sum.length) return null;
      for (let j = 0; j < sum.length; j++) {
        if (Math.abs(raw[j]! - own[j]!) > 1e-12) differs = true;
        sum[j]! += raw[j]!;
      }
    }
    const mean = sum.map((v) => v / (seeds.length + 1));
    oof.push(mean);
    const t = targets[i]!;
    single += lossOf(task, t.y, own, numOutputs, t.weights);
    averaged += lossOf(task, t.y, mean, numOutputs, t.weights);
  }
  if (!differs || !(averaged <= single)) return null;
  let test: Float64Array | null = null;
  if (testData && rawTest) {
    const sum = Float64Array.from(rawTest);
    for (const seed of seeds) {
      if (out()) return null;
      const raw = ask((await fit(dev, seed)).modelText, testData);
      if (raw.length !== sum.length) return null;
      for (let j = 0; j < sum.length; j++) sum[j]! += raw[j]!;
    }
    test = sum.map((v) => v / (seeds.length + 1));
  }
  const texts: string[] = [];
  const importance: number[][] = [];
  for (const seed of seeds) {
    if (out()) return null;
    const refit = await fit(c.all, seed);
    texts.push(refit.modelText);
    importance.push(refit.importance);
  }
  return { texts, oof, rawTest: test, tuning: averaged / folds.length, importance };
}

/** `results` best first, as the search returns them. Returns what to keep, best first. */
export async function finish(engine: Engine, results: EngineResult[], c: FinishContext): Promise<Candidate[]> {
  const { task, numClass, all, dev } = c;
  const numOutputs = outputsOf(task, numClass);
  const lossTask: Task = task === 'multilabel' ? 'binary' : task;
  const folds = dev.folds ?? [];
  const targets = validTargets(dev, folds);
  const haveOof = results.every((r) => r.oof && r.oof.length === targets.length) && targets.length > 0;

  // What each model, having learned from the search's rows only, says about the rows set aside.
  const testData = c.test ? subset(all, c.test) : null;
  const rawTest: Float64Array[] = [];
  if (testData) {
    for (const r of results) {
      const m = openText(engine, r.engine, r.modelText, task, numClass);
      try {
        rawTest.push(m.ask(testData).raw);
      } finally {
        m.free();
      }
    }
  }

  const calibrationOf = (oof: Float64Array[] | undefined): Correction | null => {
    // Only where it can be checked afterwards on rows it was not fitted on.
    if (task === 'regression' || !testData || !oof || !haveOof) return null;
    if (task === 'binary') {
      const y: number[] = [];
      const p: number[] = [];
      targets.forEach((t, i) => {
        for (let r = 0; r < t.y.length; r++) {
          y.push(t.y[r]!);
          p.push(oof[i]![r]!);
        }
      });
      const cal = fitCalibration(y, p);
      if (!cal || !c.schema.balanced) return cal;
      // An answer so rare that the cut-off training aimed at would fall under 0.1%: leave the chances as the model gives them.
      const aimed = calibrate(0.5, cal);
      return aimed < 0.001 || aimed > 0.999 ? null : cal;
    }
    // Weighted-up answers are picked by the largest chance (or from 50% on): correcting the chances
    // would change which answers are given, so they are left to lean.
    if (c.schema.balanced) return null;
    const each: (Calibration | null)[] = [];
    for (let k = 0; k < numOutputs; k++) {
      const y: number[] = [];
      const p: number[] = [];
      targets.forEach((t, i) => {
        if (task === 'multilabel') {
          if ((t.label ?? 0) !== k) return;
          for (let r = 0; r < t.y.length; r++) {
            y.push(t.y[r]!);
            p.push(oof[i]![r]!);
          }
        } else {
          for (let r = 0; r < t.y.length; r++) {
            y.push(Math.round(t.y[r]!) === k ? 1 : 0);
            p.push(oof[i]![r * numOutputs + k]!);
          }
        }
      });
      each.push(fitCalibration(y, p));
    }
    if (each.every((x) => x === null)) return null;
    if (task === 'multiclass') {
      // Each category is corrected on its own and the row rescaled: keep it only if the rows it was fitted on agree.
      let before = 0;
      let after = 0;
      targets.forEach((t, i) => {
        before += lossOf('multiclass', t.y, oof[i]!, numOutputs);
        after += lossOf('multiclass', t.y, correct(oof[i]!, 'multiclass', numOutputs, each), numOutputs);
      });
      if (!(after < before)) return null;
    }
    return each;
  };

  const schemaWith = (cal: Correction | null): Schema => {
    if (!cal) return c.schema;
    if (Array.isArray(cal)) return { ...c.schema, calibrations: cal };
    // Trained with rare answers weighted up: keep giving the answers that training aimed at,
    // which is the corrected chance a model's own 50% turns into.
    const cut = c.schema.balanced ? roundCut(calibrate(0.5, cal)) : 0.5;
    return { ...c.schema, calibration: cal, ...(cut !== 0.5 ? { threshold: cut } : {}) };
  };

  // A number: the likely range around each answer, from the misses on rows the model had not learned
  // from: the rows set aside, or else the search's own validation rows (models of the folds, so the range
  // comes out a little wide rather than narrow). Never below 0 when no true answer was.
  const floor = task === 'regression' && all.y.every((v) => v >= 0) ? 0 : undefined;
  const withLikely = (s: Schema, testPred: Float64Array | undefined, oof: Float64Array[] | undefined): Schema => {
    const { likely: _old, ...rest } = s;
    if (task !== 'regression' || s.forecast) return rest;
    let r = null;
    if (testData) {
      if (testPred) r = likelyRange(testData.y, testPred, floor);
    } else if (oof && oof.length === targets.length && targets.length > 0) {
      const y: number[] = [];
      const p: number[] = [];
      targets.forEach((t, i) => {
        for (let k = 0; k < t.y.length; k++) {
          y.push(t.y[k]!);
          p.push(oof[i]![k]!);
        }
      });
      r = likelyRange(y, p, floor);
    }
    return r ? { ...rest, likely: r } : rest;
  };

  const testSets = (pred: Float64Array): CheckSet[] => {
    const t = targetsOf(testData!);
    return task === 'multilabel' ? t.map((x, l) => ({ y: x.y, pred: column(pred, l, numOutputs), label: l })) : [{ y: testData!.y, pred }];
  };
  const corrected = (raw: Float64Array, cal: Correction | null): Float64Array => correct(raw, task, numOutputs, cal);

  interface Draft { result: EngineResult; cal: Correction | null; testPred?: Float64Array; oof?: Float64Array[]; blendWith?: { index: number; share: number; shares?: number[] } }
  const drafts: Draft[] = results.map((r, i) => {
    const cal = calibrationOf(r.oof);
    if (!testData) return { result: r, cal: null };
    const testPred = corrected(rawTest[i]!, cal);
    const { scores, check } = evaluate(task, testSets(testPred), numOutputs);
    return { result: { ...r, scores: { tuning: r.scores.tuning, ...scores }, check }, cal, testPred };
  });

  // A mix of the two libraries' answers, where the validation rows say it does better than either.
  let mixed: Draft | null = null;
  if (results.length === 2 && haveOof) {
    const [a, b] = results as [EngineResult, EngineResult];
    const { share, value } = blendShare(lossTask, numOutputs, targets, a.oof!, b.oof!);
    if (share > 0 && share < 1) {
      // Several categories or labels: one may be better served by one library than another.
      const each = numOutputs > 1 ? sharesEach(task, numOutputs, targets, a.oof!, b.oof!, share, value) : null;
      const blendOf = (x: Float64Array, y: Float64Array): Float64Array => (each ? mixEach(x, y, each.shares, 1, task === 'multiclass') : mix(x, y, share));
      const oof = task === 'multilabel' && each
        ? a.oof!.map((p, i) => mix(p, b.oof![i]!, each.shares[targets[i]!.label ?? 0]!))
        : a.oof!.map((p, i) => blendOf(p, b.oof![i]!));
      const cal = calibrationOf(oof);
      let scored: { scores: Omit<Scores, 'tuning'>; check: HoldoutCheck };
      let testPred: Float64Array | undefined;
      if (testData) {
        testPred = corrected(blendOf(rawTest[0]!, rawTest[1]!), cal);
        scored = evaluate(task, testSets(testPred), numOutputs);
      } else {
        scored = evaluate(task, targets.map((t, i) => ({ y: t.y, pred: oof[i]!, label: t.label })), numOutputs);
      }
      const mean = each ? Math.min(0.99, Math.max(0.01, Number((each.shares.reduce((x, y) => x + y, 0) / each.shares.length).toFixed(2)))) : share;
      mixed = {
        result: { ...a, scores: { tuning: each ? each.value : value, ...scored.scores }, check: scored.check, trials: a.trials + b.trials },
        cal, oof, ...(testPred ? { testPred } : {}), blendWith: { index: 1, share: mean, ...(each ? { shares: each.shares } : {}) },
      };
    }
  }

  // The models that are kept learn from every row, with the settings and rounds the search chose.
  const finals: EngineResult[] = [];
  for (const [i, d] of drafts.entries()) {
    if (!testData) {
      finals.push(d.result);
      continue;
    }
    c.onStep(`Training the final model on every row (${i + 1} of ${drafts.length})`);
    await c.ctl.yieldToEvents();
    const r = await refitModel(engine, d.result.engine, all, task, numClass, d.result.params, d.result.rounds, c.seed, c.ctl);
    finals.push({ ...d.result, modelText: r.modelText, importance: r.importance });
  }

  const checkedOn: CheckedOn = testData
    ? { kind: 'test', rows: testData.rows, ...(c.latest ? { latest: c.latest } : {}) }
    : { kind: 'validation', rows: folds.reduce((n, f) => n + f.valid.length, 0) };
  const out: Candidate[] = [];
  if (mixed && mixed.blendWith) {
    const [a, b] = finals as [EngineResult, EngineResult];
    const share = mixed.blendWith.share;
    const ia = normalised(a.importance);
    // (Importance is mixed with the average share.)
    const ib = normalised(b.importance);
    out.push({
      result: { ...mixed.result, modelText: a.modelText, importance: ia.map((v, i) => share * v + (1 - share) * (ib[i] ?? 0)) },
      schema: withLikely(schemaWith(mixed.cal), mixed.testPred, mixed.oof),
      blend: { engine: b.engine, engineVersion: b.version, nativeModel: b.modelText, params: b.params, rounds: b.rounds, weight: share, ...(mixed.blendWith.shares ? { weights: mixed.blendWith.shares } : {}) },
      checkedOn,
      ...(mixed.testPred ? { testPred: mixed.testPred } : {}),
    });
  }
  // The best single-library model, when time remains, averages several seeds. Kept, everything the page
  // reports for it (scores, check, correction, cut-off, answers for the rows set aside) is the average's.
  const avg = finals.length > 0 && haveOof ? await seedAverage(engine, results[0]!, c, targets, testData, rawTest[0] ?? null) : null;
  drafts.forEach((d, i) => {
    if (i === 0 && avg) {
      const cal = calibrationOf(avg.oof);
      let scored: { scores: Omit<Scores, 'tuning'>; check: HoldoutCheck };
      let testPred: Float64Array | undefined;
      if (testData && avg.rawTest) {
        testPred = corrected(avg.rawTest, cal);
        scored = evaluate(task, testSets(testPred), numOutputs);
      } else {
        scored = evaluate(task, targets.map((t, k) => ({ y: t.y, pred: avg.oof[k]!, label: t.label })), numOutputs);
      }
      const f = finals[0]!;
      const each = [f.importance, ...avg.importance].map(normalised);
      const importance = each[0]!.map((_, k) => each.reduce((n, v) => n + (v[k] ?? 0), 0) / each.length);
      out.push({
        result: { ...f, scores: { tuning: avg.tuning, ...scored.scores }, check: scored.check, importance },
        schema: withLikely(schemaWith(cal), testPred, avg.oof), checkedOn, seeds: avg.texts, ...(testPred ? { testPred } : {}),
      });
      return;
    }
    out.push({ result: finals[i]!, schema: withLikely(schemaWith(d.cal), d.testPred, d.result.oof), checkedOn, ...(d.testPred ? { testPred: d.testPred } : {}) });
  });
  return out;
}

/** The true answers of the test rows, for comparing groups of them. */
export function testTruth(all: Encoded, test: Int32Array): Float32Array {
  return pick(all.y, test);
}
