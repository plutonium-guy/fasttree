// After the search: score each library's best model on rows that played no part in the search,
// correct its chances, see whether a mix of the two does better, and train the models that are
// kept on every row.
import { pick, subset, targetsOf, type Encoded, type Schema } from '../data/encode';
import type { Engine } from '../engine/types';
import type { BlendPart } from '../model/modelFile';
import { mix, openText } from '../model/open';
import type { Task } from '../types';
import { refitModel } from './helper';
import { calibrate, computeScores, fitCalibration, holdoutCheck, lossOf, reliability, scorecard, type Calibration, type CheckSet, type HoldoutCheck, type Scores } from './metrics';
import { validTargets } from './trial';
import type { EngineResult } from './tune';

/** Where a model's numbers come from: rows set aside before the search, or the rows the search itself validated on. */
export interface CheckedOn { kind: 'test' | 'validation'; rows: number }

export interface Candidate {
  /** With the final model, its scores and its check. For a blend: the main model's fields. */
  result: EngineResult;
  schema: Schema;
  blend?: BlendPart;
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
  seed: number;
  ctl: { now(): number; yieldToEvents(): Promise<void>; stopped(): boolean };
  onStep(note: string): void;
}

const outputsOf = (task: Task, numClass: number): number => (task === 'multiclass' || task === 'multilabel' ? numClass : 1);

/** The cut-off, as the page keeps it: whole percents, never 0 or 1. */
export const roundCut = (v: number): number => Math.min(0.99, Math.max(0.01, Math.round(v * 100) / 100));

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

function normalised(v: number[]): number[] {
  let sum = 0;
  for (const x of v) sum += x;
  return sum > 0 ? v.map((x) => x / sum) : v;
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

  const calibrationOf = (oof: Float64Array[] | undefined): Calibration | null => {
    // Only where it can be checked afterwards on rows it was not fitted on.
    if (task !== 'binary' || !testData || !oof || !haveOof) return null;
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
    // An answer so rare that the cut-off training aimed at would fall under 1%, finer than the
    // page keeps: leave the chances as the model gives them.
    const aimed = calibrate(0.5, cal);
    return aimed < 0.01 || aimed > 0.99 ? null : cal;
  };

  const schemaWith = (cal: Calibration | null): Schema => {
    if (!cal) return c.schema;
    // Trained with rare answers weighted up: keep giving the answers that training aimed at,
    // which is the corrected chance a model's own 50% turns into.
    const cut = c.schema.balanced ? roundCut(calibrate(0.5, cal)) : 0.5;
    return { ...c.schema, calibration: cal, ...(cut !== 0.5 ? { threshold: cut } : {}) };
  };

  const testSets = (pred: Float64Array): CheckSet[] => {
    const t = targetsOf(testData!);
    return task === 'multilabel' ? t.map((x, l) => ({ y: x.y, pred: column(pred, l, numOutputs), label: l })) : [{ y: testData!.y, pred }];
  };
  const corrected = (raw: Float64Array, cal: Calibration | null): Float64Array => (cal ? raw.map((p) => calibrate(p, cal)) : raw);

  interface Draft { result: EngineResult; cal: Calibration | null; testPred?: Float64Array; blendWith?: { index: number; share: number } }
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
      const oof = a.oof!.map((p, i) => mix(p, b.oof![i]!, share));
      const cal = calibrationOf(oof);
      let scored: { scores: Omit<Scores, 'tuning'>; check: HoldoutCheck };
      let testPred: Float64Array | undefined;
      if (testData) {
        testPred = corrected(mix(rawTest[0]!, rawTest[1]!, share), cal);
        scored = evaluate(task, testSets(testPred), numOutputs);
      } else {
        scored = evaluate(task, targets.map((t, i) => ({ y: t.y, pred: oof[i]!, label: t.label })), numOutputs);
      }
      mixed = {
        result: { ...a, scores: { tuning: value, ...scored.scores }, check: scored.check, trials: a.trials + b.trials },
        cal, ...(testPred ? { testPred } : {}), blendWith: { index: 1, share },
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
    ? { kind: 'test', rows: testData.rows }
    : { kind: 'validation', rows: folds.reduce((n, f) => n + f.valid.length, 0) };
  const out: Candidate[] = [];
  if (mixed && mixed.blendWith) {
    const [a, b] = finals as [EngineResult, EngineResult];
    const share = mixed.blendWith.share;
    const ia = normalised(a.importance);
    const ib = normalised(b.importance);
    out.push({
      result: { ...mixed.result, modelText: a.modelText, importance: ia.map((v, i) => share * v + (1 - share) * (ib[i] ?? 0)) },
      schema: schemaWith(mixed.cal),
      blend: { engine: b.engine, engineVersion: b.version, nativeModel: b.modelText, params: b.params, rounds: b.rounds, weight: share },
      checkedOn,
      ...(mixed.testPred ? { testPred: mixed.testPred } : {}),
    });
  }
  drafts.forEach((d, i) => {
    out.push({ result: finals[i]!, schema: schemaWith(d.cal), checkedOn, ...(d.testPred ? { testPred: d.testPred } : {}) });
  });
  return out;
}

/** The true answers of the test rows, for comparing groups of them. */
export function testTruth(all: Encoded, test: Int32Array): Float32Array {
  return pick(all.y, test);
}
