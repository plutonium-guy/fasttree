// Forecasting, after the search: a model per look-ahead, each checked on the held-back end of
// the history by walking forward through it (learn from the dates before a period, forecast the
// period, move on), then trained on the whole history.
import { encodeTraining, pick, subset, type Encoded, type Schema } from '../data/encode';
import { isoDate, periodsOf, quantile, rowsBetween, rowsKnownBefore, stepRows, stepWords, type History, type Moment, type StepModel, type TimeSplit } from '../data/forecast';
import type { Engine } from '../engine/types';
import type { EngineName } from '../types';
import { blendShare, type Candidate } from './finish';
import { refitModel } from './helper';
import type { HoldoutCheck } from './metrics';
import { DEFAULTS, type Params } from './spaces';
import { prepareData, runTrial } from './trial';
import type { EngineResult } from './tune';

/** Points drawn at most. */
const SHOWN = 300;
/** Held-back rows needed before a range is given. */
const BAND_ROWS = 20;
/** Periods the held-back part is walked through. */
const PERIODS = 3;

export interface ForecastContext {
  history: History;
  schema: Schema;
  /** The longest look-ahead's rows, as the search saw them: every row, with its moments and the split in time. */
  rows: { e: Encoded; moments: Moment[] };
  split: TimeSplit;
  /** The part the search ran on, with its fold. */
  dev: Encoded;
  /** The look-aheads to give a model each, nearest first, ending with the longest. */
  steps: number[];
  /** Large data: walk through the held-back part once only for the shorter look-aheads. */
  heavy: boolean;
  seed: number;
  ctl: { now(): number; yieldToEvents(): Promise<void>; stopped(): boolean };
  onStep(note: string): void;
}

type Ctl = ForecastContext['ctl'];

interface Tried { params: Params; rounds: number; value: number; valid: Float64Array }

/**
 * Settings for a shorter look-ahead: the search's own or the library's defaults, whichever does
 * better on the rows held back for choosing settings, with rounds by early stopping on them.
 * (Settings found for the longest look-ahead do not always suit a near one.)
 */
async function settingsFor(engine: Engine, name: EngineName, e: Encoded, train: Int32Array, valid: Int32Array, tuned: Params, seed: number, ctl: Ctl): Promise<Tried> {
  const data = prepareData(engine, name, e, [{ train, valid }], 'regression', 1);
  try {
    let best: Tried | null = null;
    for (const params of [tuned, { ...DEFAULTS[name] }]) {
      const out = await runTrial(engine, name, data, params, [], { deadline: Infinity, now: ctl.now, cancelled: ctl.stopped, yieldToEvents: ctl.yieldToEvents, seed });
      if (ctl.stopped()) throw new Error('cancelled');
      if (!best || out.value < best.value) best = { params, rounds: Math.max(1, out.bestRound), value: out.value, valid: out.oof?.[0] ?? new Float64Array(0) };
    }
    return best!;
  } finally {
    data.free();
  }
}

/** Learns from the rows `fit` and gives the change it expects for the rows `ask`. */
async function fitAndAsk(engine: Engine, name: EngineName, e: Encoded, fit: Int32Array, ask: Int32Array, params: Params, rounds: number, seed: number, ctl: Ctl): Promise<Float64Array> {
  const model = await refitModel(engine, name, subset(e, fit), 'regression', 1, params, rounds, seed, ctl);
  const rows = subset(e, ask);
  const data = engine.createDataset(name, rows.x, rows.rows, e.cols, null, e.catIdx);
  try {
    const booster = engine.loadBooster(name, model.modelText);
    try {
      return booster.predict(data);
    } finally {
      booster.free();
    }
  } finally {
    data.free();
  }
}

/** One look-ahead of one library: the final model, and what it would have forecast for the held-back rows. */
interface Fitted { text: string; importance: number[]; change: Float64Array; /** What it gave for the rows held back for choosing settings. */ valid: Float64Array | null }
/** One look-ahead: its held-back rows (the same for both libraries). */
interface StepData { horizon: number; moments: Moment[]; truth: Float32Array; periods: { from: number; to: number }[]; validTruth: Float32Array }

/** A smaller gain than this from holding the model back, or from listening to it at all, is noise. */
const KEEP_GAIN = 0.01;

/**
 * How much of the change a model expects to act on, in tenths: the part that came closest on dates
 * it had not learned from. Prices and other wandering series are often best left where they are,
 * and a model's full swings would then only add to the miss.
 */
export function keepShare(truth: ArrayLike<number>, change: ArrayLike<number>): number {
  const miss = (part: number): number => {
    let sum = 0;
    for (let i = 0; i < truth.length; i++) sum += Math.abs(truth[i]! - part * change[i]!);
    return sum;
  };
  const full = miss(1);
  let best = { part: 1, miss: full };
  for (let tenth = 1; tenth <= 9; tenth++) {
    const m = miss(tenth / 10);
    if (m < best.miss) best = { part: tenth / 10, miss: m };
  }
  if (best.miss > full * (1 - KEEP_GAIN)) best = { part: 1, miss: full };
  return best.miss > miss(0) * (1 - KEEP_GAIN) ? 0 : best.part;
}

const range = (m: number[]): [number, number] => [quantile(m, 0.1), quantile(m, 0.9)];

function describe(step: StepData, change: Float64Array, history: History): { model: StepModel; mae: number; naive: number } {
  const all: number[] = [];
  const per = new Map<number, number[]>();
  let off = 0;
  let naive = 0;
  step.moments.forEach((m, i) => {
    const miss = step.truth[i]! - change[i]!;
    all.push(miss);
    off += Math.abs(miss);
    naive += Math.abs(step.truth[i]!);
    let own = per.get(m.series);
    if (!own) per.set(m.series, (own = []));
    own.push(miss);
  });
  const model: StepModel = { horizon: step.horizon };
  // Series of different sizes miss by different amounts: a range pooled over them would fit none.
  if (history.series.length === 1) {
    if (all.length >= BAND_ROWS) model.band = range(all.sort((a, b) => a - b));
  } else {
    const bands: Record<string, [number, number]> = {};
    for (const [s, own] of per) {
      const key = history.series[s]?.key;
      if (key !== undefined && own.length >= BAND_ROWS) bands[key] = range(own.sort((a, b) => a - b));
    }
    if (Object.keys(bands).length > 0) model.bands = bands;
  }
  const n = Math.max(1, step.moments.length);
  return { model, mae: off / n, naive: naive / n };
}

function checkOf(steps: StepData[], expected: Float64Array[], keeps: number[], c: ForecastContext): { check: Extract<HoldoutCheck, { kind: 'backtest' }>; models: StepModel[] } {
  const { history } = c;
  const changes = expected.map((x, i) => (keeps[i] === 1 ? x : x.map((v) => v * keeps[i]!)));
  const described = steps.map((s, i) => describe(s, changes[i]!, history));
  const last = steps[steps.length - 1]!;
  const change = changes[changes.length - 1]!;
  // The picture shows the series with the most held-back rows.
  const perSeries = new Map<number, number>();
  for (const m of last.moments) perSeries.set(m.series, (perSeries.get(m.series) ?? 0) + 1);
  let shown = last.moments[0]?.series ?? 0;
  for (const [s, n] of perSeries) if (n > (perSeries.get(shown) ?? 0)) shown = s;
  const points: { day: number; actual: number; predicted: number }[] = [];
  last.moments.forEach((m, i) => {
    if (m.series === shown) points.push({ day: m.day, actual: m.base + last.truth[i]!, predicted: m.base + change[i]! });
  });
  points.sort((a, b) => a.day - b.day);
  const kept = points.slice(-SHOWN);
  const periods = last.periods.flatMap((p) => {
    let off = 0, naive = 0, rows = 0, from = Infinity, to = -Infinity;
    last.moments.forEach((m, i) => {
      if (m.day < p.from || m.day >= p.to) return;
      rows++;
      off += Math.abs(last.truth[i]! - change[i]!);
      naive += Math.abs(last.truth[i]!);
      from = Math.min(from, m.day);
      to = Math.max(to, m.day);
    });
    return rows === 0 ? [] : [{ from: isoDate(from), to: isoDate(to), rows, mae: off / rows, naiveMae: naive / rows }];
  });
  const whole = described[described.length - 1]!;
  return {
    models: described.map((d, i) => (keeps[i] === 1 ? d.model : { ...d.model, keep: keeps[i]! })),
    check: {
      kind: 'backtest',
      series: history.series.length > 1 ? (history.series[shown]?.key ?? null) : null,
      when: kept.map((p) => isoDate(p.day)),
      actual: kept.map((p) => p.actual),
      predicted: kept.map((p) => p.predicted),
      mae: whole.mae,
      naiveMae: whole.naive,
      ahead: stepWords(history.spec.step, history.spec.horizon),
      rows: last.moments.length,
      gaps: history.gaps,
      filled: history.filled,
      ...(history.spec.fill === 'zero' ? { zero: true } : {}),
      ...(keeps[keeps.length - 1] !== 1 ? { keep: keeps[keeps.length - 1]! } : {}),
      periods,
      steps: steps.map((s, i) => ({ ahead: s.horizon, rows: s.moments.length, mae: described[i]!.mae, naiveMae: described[i]!.naive })),
    },
  };
}

/** `results` best first, as the search returns them. Returns what to keep, best first. */
export async function finishForecast(engine: Engine, results: EngineResult[], c: ForecastContext): Promise<Candidate[]> {
  const { history, split, seed, ctl } = c;
  const longest = history.spec.horizon;
  const steps: StepData[] = [];
  const fitted: Fitted[][] = results.map(() => []);
  for (const [si, h] of c.steps.entries()) {
    c.onStep(c.steps.length > 1 ? `Checking the forecast on held-back dates (look-ahead ${si + 1} of ${c.steps.length})` : 'Checking the forecast on held-back dates');
    await ctl.yieldToEvents();
    if (ctl.stopped()) throw new Error('cancelled');
    const own = h === longest ? { e: c.rows.e, moments: c.rows.moments } : (() => {
      const r = stepRows(history, h);
      return { e: encodeTraining(r.table, c.schema), moments: r.moments };
    })();
    if (own.e.rows !== own.moments.length) throw new Error('forecast rows lost in encoding');
    const train = rowsKnownBefore(own.moments, split.validFrom);
    const valid = rowsBetween(own.moments, split.validFrom, split.testFrom);
    const test = rowsBetween(own.moments, split.testFrom, Infinity);
    const periods = periodsOf(own.moments, split.testFrom, h === longest || !c.heavy ? PERIODS : 1);
    steps.push({ horizon: h, moments: Array.from(test, (i) => own.moments[i]!), truth: pick(own.e.y, test), periods, validTruth: pick(own.e.y, valid) });
    for (const [ri, r] of results.entries()) {
      const chosen: { params: Params; rounds: number; valid: Float64Array | null } = h === longest
        ? { params: r.params, rounds: r.rounds, valid: r.oof?.[0] ?? null }
        : await settingsFor(engine, r.engine, own.e, train, valid, r.params, seed, ctl);
      const { params, rounds } = chosen;
      const change = new Float64Array(test.length);
      const where = new Map(Array.from(test, (row, i) => [row, i] as const));
      for (const p of periods) {
        // Only rows whose value was known when the period's first forecast had to be made.
        const fit = rowsKnownBefore(own.moments, p.from);
        const ask = rowsBetween(own.moments, p.from, p.to);
        const got = await fitAndAsk(engine, r.engine, own.e, fit, ask, params, rounds, seed, ctl);
        ask.forEach((row, i) => {
          change[where.get(row)!] = got[i]!;
        });
      }
      const final = await refitModel(engine, r.engine, own.e, 'regression', 1, params, rounds, seed, ctl);
      const ok = chosen.valid && chosen.valid.length === valid.length ? chosen.valid : null;
      fitted[ri]!.push({ text: final.modelText, importance: final.importance, change, valid: ok });
    }
  }

  const keepOf = (valid: (Float64Array | null)[]): number[] => valid.map((v, i) => (v && v.length >= BAND_ROWS ? keepShare(steps[i]!.validTruth, v) : 1));
  const candidateOf = (r: EngineResult, changes: Float64Array[], valid: (Float64Array | null)[], texts: string[], importance: number[], tuning: number, shares?: number[]): Candidate => {
    const { check, models } = checkOf(steps, changes, keepOf(valid), c);
    return {
      result: { ...r, modelText: JSON.stringify(texts), importance, scores: { tuning, mae: check.mae }, check },
      schema: { ...c.schema, forecast: { ...history.spec, steps: shares ? models.map((m, i) => ({ ...m, weight: shares[i]! })) : models } },
      checkedOn: { kind: 'test', rows: check.rows ?? 0 },
    };
  };
  const out: Candidate[] = results.map((r, ri) => {
    const mine = fitted[ri]!;
    return candidateOf(r, mine.map((f) => f.change), mine.map((f) => f.valid), mine.map((f) => f.text), mine[mine.length - 1]!.importance, r.scores.tuning);
  });

  // A mix of the two libraries' forecasts, in the share that did best for each look-ahead on the
  // rows the settings were chosen on. Offered when it differs from using one library throughout.
  if (results.length === 2) {
    const [a, b] = results as [EngineResult, EngineResult];
    const [fa, fb] = fitted as [Fitted[], Fitted[]];
    const picked = steps.map((st, i) => {
      const va = fa[i]!.valid;
      const vb = fb[i]!.valid;
      if (!va || !vb || va.length !== st.validTruth.length) return null;
      return blendShare('regression', 1, [{ y: st.validTruth }], [va], [vb]);
    });
    if (picked.every((x) => x !== null) && picked.some((x) => x!.share > 0) && picked.some((x) => x!.share < 1)) {
      const shares = picked.map((x) => x!.share);
      const mixed = fa.map((f, i) => f.change.map((v, k) => shares[i]! * v + (1 - shares[i]!) * fb[i]!.change[k]!));
      const total = (v: number[]) => v.reduce((x, y) => x + y, 0) || 1;
      const last = shares[shares.length - 1]!;
      const ia = fa[fa.length - 1]!.importance;
      const ib = fb[fb.length - 1]!.importance;
      const importance = ia.map((v, i) => (last * v) / total(ia) + ((1 - last) * (ib[i] ?? 0)) / total(ib));
      const blend = candidateOf({ ...a, trials: a.trials + b.trials }, mixed, fa.map((f, i) => f.valid!.map((v, k) => shares[i]! * v + (1 - shares[i]!) * fb[i]!.valid![k]!)), fa.map((f) => f.text), importance, picked[picked.length - 1]!.value, shares);
      // The share shown for the whole is the average over the look-aheads; each one keeps its own.
      const mean = shares.reduce((x, y) => x + y, 0) / shares.length;
      blend.blend = { engine: b.engine, engineVersion: b.version, nativeModel: JSON.stringify(fb.map((f) => f.text)), params: b.params, rounds: b.rounds, weight: Math.min(0.99, Math.max(0.01, Number(mean.toFixed(2)))) };
      out.unshift(blend);
    }
  }
  return out;
}
