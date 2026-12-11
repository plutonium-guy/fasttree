// Forecasting only: what the chosen settings would have forecast for the latest part of the
// history, having learned from the part before it. The same split the search validated on, done
// once more so every held-back row is kept with its date and series.
import { pick, takeRows, type Encoded } from '../data/encode';
import { isoDate, quantile, stepWords, type ForecastSpec, type Moment, type Series } from '../data/forecast';
import type { Fold } from '../data/split';
import type { Engine } from '../engine/types';
import type { EngineName } from '../types';
import { refitModel } from './helper';
import type { HoldoutCheck } from './metrics';
import type { Params } from './spaces';

/** Points drawn at most. */
const SHOWN = 300;

/** Held-back rows needed before a range is given. */
const BAND_ROWS = 20;

export interface Backtest { check: Extract<HoldoutCheck, { kind: 'backtest' }>; band: [number, number] | null; bands: Record<string, [number, number]> }

export async function backtest(
  engine: Engine, name: EngineName, e: Encoded, fold: Fold, params: Params, rounds: number, seed: number,
  about: { spec: ForecastSpec; moments: Moment[]; series: Series[]; gaps: number },
  ctl: { now(): number; yieldToEvents(): Promise<void>; stopped(): boolean },
): Promise<Backtest> {
  const tr = takeRows(e, fold.train);
  const earlier: Encoded = { x: tr.x, y: tr.y, rows: tr.rows, cols: e.cols, catIdx: e.catIdx, droppedRows: 0 };
  const model = await refitModel(engine, name, earlier, 'regression', 1, params, rounds, seed, ctl);
  const va = takeRows(e, fold.valid);
  const data = engine.createDataset(name, va.x, va.rows, e.cols, null, e.catIdx);
  let change: Float64Array;
  try {
    const booster = engine.loadBooster(name, model.modelText);
    try {
      change = booster.predict(data);
    } finally {
      booster.free();
    }
  } finally {
    data.free();
  }
  const truth = pick(e.y, fold.valid);
  const misses: number[] = [];
  const missesOf = new Map<number, number[]>();
  let off = 0;
  let naive = 0;
  const perSeries = new Map<number, number>();
  for (let i = 0; i < truth.length; i++) {
    misses.push(truth[i]! - change[i]!);
    off += Math.abs(truth[i]! - change[i]!);
    naive += Math.abs(truth[i]!);
    const s = about.moments[fold.valid[i]!]!.series;
    perSeries.set(s, (perSeries.get(s) ?? 0) + 1);
    let own = missesOf.get(s);
    if (!own) missesOf.set(s, (own = []));
    own.push(truth[i]! - change[i]!);
  }
  // The picture shows the series with the most held-back rows.
  let shown = 0;
  for (const [s, n] of perSeries) if (n > (perSeries.get(shown) ?? 0)) shown = s;
  const points: { day: number; actual: number; predicted: number }[] = [];
  for (let i = 0; i < truth.length; i++) {
    const m = about.moments[fold.valid[i]!]!;
    if (m.series === shown) points.push({ day: m.day, actual: m.base + truth[i]!, predicted: m.base + change[i]! });
  }
  points.sort((a, b) => a.day - b.day);
  const kept = points.slice(-SHOWN);
  misses.sort((a, b) => a - b);
  const range = (m: number[]): [number, number] => [quantile(m, 0.1), quantile(m, 0.9)];
  const bands: Record<string, [number, number]> = {};
  if (about.series.length > 1) {
    for (const [s, own] of missesOf) {
      const key = about.series[s]?.key;
      if (key !== undefined && own.length >= BAND_ROWS) bands[key] = range(own.sort((a, b) => a - b));
    }
  }
  return {
    check: {
      kind: 'backtest',
      series: about.series.length > 1 ? (about.series[shown]?.key ?? null) : null,
      when: kept.map((p) => isoDate(p.day)),
      actual: kept.map((p) => p.actual),
      predicted: kept.map((p) => p.predicted),
      mae: off / truth.length,
      naiveMae: naive / truth.length,
      ahead: stepWords(about.spec.step, about.spec.horizon),
      rows: truth.length,
      gaps: about.gaps,
    },
    // Series of different sizes miss by different amounts: the pooled range is only for a single history.
    band: about.series.length === 1 && misses.length >= BAND_ROWS ? range(misses) : null,
    bands,
  };
}
