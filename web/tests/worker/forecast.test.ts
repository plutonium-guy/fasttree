// Forecasting through the worker's handlers with the real engine.
import Papa from 'papaparse';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { addSteps, isoDate, stepOf, stepWords } from '../../src/data/forecast';
import { loadEngine } from '../../src/engine/engine';
import type { Engine } from '../../src/engine/engine';
import { parseModelFile, rawModelDownload } from '../../src/model/modelFile';
import { Handlers } from '../../src/worker/handlers';
import type { Request, Response } from '../../src/worker/protocol';

let sharedEngine: Promise<Engine> | null = null;
const realEngine = (): Promise<Engine> => (sharedEngine ??= loadEngine({ quiet: true }));
const make = () => new Handlers({ loadEngine: realEngine, now: () => performance.now(), yieldToEvents: () => new Promise<void>((r) => setTimeout(r, 0)), budgetMs: 2500 });

async function send<T extends Response['type']>(h: Handlers, req: Request, want: T): Promise<Extract<Response, { type: T }>> {
  const out: Response[] = [];
  await h.handle(req, (r) => out.push(r));
  const r = out[out.length - 1];
  if (!r || r.type !== want) throw new Error(`expected ${want}, got ${JSON.stringify(r).slice(0, 300)}`);
  return r as Extract<Response, { type: T }>;
}
function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}
const file = (text: string) => new File([text], 'data.csv', { type: 'text/csv' });
const rowsOf = (csv: string) => Papa.parse<Record<string, string>>(csv, { header: true, skipEmptyLines: true }).data;
const DAY0 = Date.UTC(2023, 0, 2) / 86_400_000; // a Monday

/** Daily sales: a steady climb, a weekly rhythm (weekends high) and a little noise. */
const sales = (i: number, level = 100) => level + 0.5 * i + [0, 2, 4, 6, 10, 30, 25][i % 7]!;
function daily(n: number, seed: number, shops: [string, number][] = [['', 100]]): string {
  const rnd = lcg(seed);
  const several = shops.length > 1;
  const lines = [several ? 'day,shop,promo,sales' : 'day,promo,sales'];
  for (let i = 0; i < n; i++) {
    for (const [shop, level] of shops) {
      const v = (sales(i, level) + (rnd() - 0.5) * 4).toFixed(2);
      lines.push(several ? `${isoDate(DAY0 + i)},${shop},${i % 5 === 0 ? 'yes' : 'no'},${v}` : `${isoDate(DAY0 + i)},${i % 5 === 0 ? 'yes' : 'no'},${v}`);
    }
  }
  return lines.join('\n');
}
const FEATURES = [
  { name: 'promo', kind: 'categorical' as const },
  { name: 'day (weekday)', kind: 'numeric' as const },
  { name: 'day (month)', kind: 'numeric' as const },
];

describe('forecasting one series', () => {
  it('learns from the past, is checked on the latest part, and forecasts the days after the end', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(daily(400, 1)) }, 'csvLoaded');
    const trained = await send(h, {
      type: 'train', target: 'sales', task: 'regression', features: FEATURES, effort: 'quick', forecast: { date: 'day', series: null, horizon: 7 },
    }, 'trained');
    const best = trained.results[0]!;
    const check = best.check;
    if (check?.kind !== 'backtest') throw new Error('kind');
    // Held back: the last fifth of the 393 moments that can look 7 days back.
    expect(check.when.length).toBeGreaterThan(70);
    expect(check.rows).toBe(check.when.length);
    expect(check.when[check.when.length - 1]).toBe(isoDate(DAY0 + 399));
    expect(check.ahead).toBe('1 week');
    // The climb and the weekly rhythm are both followed: far better than repeating last week's value.
    expect(check.mae).toBeLessThan(3);
    expect(check.naiveMae).toBeGreaterThan(3);
    expect(best.scores.mae).toBe(check.mae);
    expect(best.scores.r2).toBeUndefined();
    // Held-back values lie above everything in the training part, and are still reached.
    expect(Math.max(...check.predicted)).toBeGreaterThan(sales(310));

    const model = trained.models[0]!;
    expect(model.schema.forecast).toMatchObject({ date: 'day', series: null, horizon: 7, order: 'ymd', step: { unit: 'day', n: 1 }, carried: ['promo'], calendar: ['day (weekday)', 'day (month)'] });
    // A model per look-ahead of 1 to 7 days, each with the range of its own misses.
    const steps = model.schema.forecast!.steps!;
    expect(steps.map((x) => x.horizon)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    for (const x of steps) {
      expect(x.band![0]).toBeLessThan(0);
      expect(x.band![1]).toBeGreaterThan(0);
    }
    expect(model.schema.forecast!.grid).toBe(true);
    // The held-back end was walked through in three periods, and nearer steps were no harder than far ones.
    expect(check.periods).toHaveLength(3);
    expect(check.periods!.reduce((n, p) => n + p.rows, 0)).toBe(check.rows);
    expect(check.steps!.map((x) => x.ahead)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    for (const x of check.steps!) expect(x.mae).toBeLessThan(3);
    expect(best.checkedOn).toEqual({ kind: 'test', rows: check.rows });
    // Earlier values are measured against the one 7 days back, which is therefore not a column itself.
    expect(model.schema.forecast!.relative).toBe(true);
    expect(model.schema.features.map((f) => f.name)).toContain('sales, 8 back');
    expect(model.schema.features.map((f) => f.name)).not.toContain('sales, 7 back');
    expect(rawModelDownload(model).note).toMatch(/"sales, N back": the value N steps before, MINUS the value 7 steps before/);
    expect(parseModelFile(JSON.stringify(model)).schema.forecast).toEqual(model.schema.forecast);
    expect(rawModelDownload(model).note).toMatch(/outputs the CHANGE of "sales"/);
    expect(rawModelDownload(model).note).toMatch(/one per look-ahead, in this order: 1, 2, 3, 4, 5, 6, 7 steps/);

    const { result } = await send(h, { type: 'forecast', modelIndex: 0 }, 'predicted');
    const rows = rowsOf(result.csv);
    expect(rows.map((r) => r.day)).toEqual(Array.from({ length: 7 }, (_, k) => isoDate(DAY0 + 400 + k)));
    rows.forEach((r, k) => {
      expect(Math.abs(Number(r.sales) - sales(400 + k))).toBeLessThan(6);
      expect(Number(r['sales (low)'])).toBeLessThan(Number(r.sales));
      expect(Number(r['sales (high)'])).toBeGreaterThan(Number(r.sales));
    });
    expect(result.forecast).toMatchObject({ target: 'sales', ahead: '1 week', seriesCount: 1 });
    expect(result.forecast!.series[0]!.next).toHaveLength(7);
    expect(result.forecast!.series[0]!.history.at(-1)!.when).toBe(isoDate(DAY0 + 399));

    // The saved model forecasts from a later history file just the same.
    const fresh = make();
    await send(fresh, { type: 'loadModel', text: JSON.stringify(model) }, 'modelLoaded');
    const later = await send(fresh, { type: 'forecast', modelIndex: 'loaded', file: file(daily(430, 1)) }, 'predicted');
    expect(rowsOf(later.result.csv)[0]!.day).toBe(isoDate(DAY0 + 430));
    const short = await send(fresh, { type: 'forecast', modelIndex: 'loaded', file: file(daily(3, 1)) }, 'error');
    expect(short.message).toMatch(/history is too short/);
  }, 90_000);

  it('says plainly what is wrong with the history', async () => {
    const h = make();
    const train = (forecast: { date: string; series: string | null; horizon: number }) =>
      send(h, { type: 'train', target: 'sales', task: 'regression', features: FEATURES, effort: 'quick', forecast }, 'error');
    await send(h, { type: 'loadCsv', file: file(daily(60, 2, [['north', 100], ['south', 300]])) }, 'csvLoaded');
    expect((await train({ date: 'day', series: null, horizon: 7 })).message).toMatch(/more than one row for 2023-01-02.*choose the column that tells them apart/);
    expect((await train({ date: 'promo', series: null, horizon: 7 })).message).toMatch(/"promo" is not read as a date/);
    expect((await train({ date: 'day', series: 'shop', horizon: 55 })).message).toMatch(/not enough history to forecast 55 steps ahead/);
    expect((await train({ date: 'day', series: 'shop', horizon: 0 })).message).toMatch(/whole number of steps/);
  });
});

describe('forecasting several series', () => {
  it('keeps each series apart and forecasts each of them', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(daily(250, 3, [['north', 100], ['south', 300]])) }, 'csvLoaded');
    const trained = await send(h, {
      type: 'train', target: 'sales', task: 'regression', features: FEATURES, effort: 'quick', forecast: { date: 'day', series: 'shop', horizon: 3 },
    }, 'trained');
    const check = trained.results[0]!.check;
    if (check?.kind !== 'backtest') throw new Error('kind');
    expect(['north', 'south']).toContain(check.series);
    expect(check.mae).toBeLessThan(check.naiveMae);
    const { result } = await send(h, { type: 'forecast', modelIndex: 0 }, 'predicted');
    const rows = rowsOf(result.csv);
    expect(rows).toHaveLength(6);
    for (const shop of ['north', 'south']) {
      const mine = rows.filter((r) => r.shop === shop);
      expect(mine.map((r) => r.day)).toEqual([0, 1, 2].map((k) => isoDate(DAY0 + 250 + k)));
      mine.forEach((r, k) => expect(Math.abs(Number(r.sales) - sales(250 + k, shop === 'north' ? 100 : 300))).toBeLessThan(8));
    }
    expect(result.forecast!.seriesCount).toBe(2);
  }, 90_000);
});

describe('steps in time', () => {
  it('recognises months and keeps the day of the month', () => {
    const days = (list: string[]) => list.map((d) => Date.parse(`${d}T00:00:00Z`) / 86_400_000);
    const monthly = days(['2024-01-31', '2024-02-29', '2024-03-31', '2024-04-30']);
    const step = stepOf([{ days: monthly }]);
    expect(step).toEqual({ unit: 'month', n: 1, dom: 31 });
    expect(isoDate(addSteps(days(['2024-01-31'])[0]!, 1, step))).toBe('2024-02-29');
    expect(isoDate(addSteps(days(['2024-11-15'])[0]!, 3, { unit: 'month', n: 1, dom: 15 }))).toBe('2025-02-15');
    expect(stepWords(step, 12)).toBe('1 year');
    expect(stepWords({ unit: 'day', n: 7 }, 4)).toBe('4 weeks');
    expect(stepWords({ unit: 'day', n: 1 }, 5)).toBe('5 days');
    expect(stepOf([{ days: days(['2024-01-01', '2024-01-08', '2024-01-15']) }])).toEqual({ unit: 'day', n: 7 });
  });
});

describe('histories that are not one row per calendar day', () => {
  it('market days: steps are working days, and the forecast skips the weekend', async () => {
    const lines = ['day,close'];
    let i = 0;
    for (let d = DAY0; lines.length <= 300; d++) {
      const w = new Date(d * 86_400_000).getUTCDay();
      if (w === 0 || w === 6) continue;
      lines.push(`${isoDate(d)},${(50 + 0.2 * i + [0, 1, 2, 3, 6][i % 5]!).toFixed(2)}`);
      i++;
    }
    const lastDay = lines[lines.length - 1]!.split(',')[0]!;
    const h = make();
    await send(h, { type: 'loadCsv', file: file(lines.join('\n')) }, 'csvLoaded');
    const trained = await send(h, {
      type: 'train', target: 'close', task: 'regression', features: [{ name: 'day (weekday)', kind: 'numeric' }], effort: 'quick', forecast: { date: 'day', series: null, horizon: 5 },
    }, 'trained');
    expect(trained.models[0]!.schema.forecast!.step).toEqual({ unit: 'weekday', n: 1 });
    const check = trained.results[0]!.check;
    if (check?.kind !== 'backtest') throw new Error('kind');
    expect(check).toMatchObject({ ahead: '5 working days', gaps: 0 });
    const { result } = await send(h, { type: 'forecast', modelIndex: 0 }, 'predicted');
    const days = rowsOf(result.csv).map((r) => r.day!);
    expect(days).toHaveLength(5);
    expect(new Date(`${lastDay}T00:00:00Z`).getUTCDay()).toBe(5); // the history ends on a Friday
    expect(days.map((d) => new Date(`${d}T00:00:00Z`).getUTCDay())).toEqual([1, 2, 3, 4, 5]);
    expect(result.forecast).toMatchObject({ gaps: 0, short: 0, dropped: 0 });
  }, 60_000);

  it('missing dates and short histories are counted and reported', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(daily(300, 6)) }, 'csvLoaded');
    const trained = await send(h, {
      type: 'train', target: 'sales', task: 'regression', features: FEATURES, effort: 'quick', forecast: { date: 'day', series: null, horizon: 7 },
    }, 'trained');
    const model = trained.models[0]!;
    const fresh = make();
    await send(fresh, { type: 'loadModel', text: JSON.stringify(model) }, 'modelLoaded');
    const holes = daily(120, 6).split('\n').filter((_, i) => i !== 50 && i !== 80).join('\n');
    const gappy = await send(fresh, { type: 'forecast', modelIndex: 'loaded', file: file(`${holes}\nnot a date,no,5\n`) }, 'predicted');
    // Missing dates are steps of their own, holding the value before them.
    expect(gappy.result.forecast).toMatchObject({ gaps: 0, filled: 2, dropped: 1, short: 0 });
    expect(rowsOf(gappy.result.csv)[0]!.day).toBe(isoDate(DAY0 + 120));
    const brief = await send(fresh, { type: 'forecast', modelIndex: 'loaded', file: file(daily(10, 6)) }, 'predicted');
    expect(brief.result.forecast).toMatchObject({ short: 1 });
    expect((await send(fresh, { type: 'forecast', modelIndex: 'loaded', file: file('day,promo,sales\n2024-01-01 09:00,no,1\n2024-01-01 10:00,no,2\n') }, 'error')).message).toMatch(/times of day/);
  }, 60_000);

  it('month ends stay month ends, and four-weekly data is not taken for monthly', () => {
    const day = (d: string) => Date.parse(`${d}T00:00:00Z`) / 86_400_000;
    expect(isoDate(addSteps(day('2024-02-29'), 1, { unit: 'month', n: 1 }))).toBe('2024-03-31');
    expect(isoDate(addSteps(day('2024-02-28'), 1, { unit: 'month', n: 1 }))).toBe('2024-03-28');
    expect(stepOf([{ days: [0, 28, 56, 84].map((x) => day('2024-01-01') + x) }])).toEqual({ unit: 'day', n: 28 });
    expect(isoDate(addSteps(day('2024-10-04'), 1, { unit: 'weekday', n: 1 }))).toBe('2024-10-07');
  });
});

describe('a forecasting model saved by the first version', () => {
  // One model for the whole look-ahead, earlier values as they are, steps counted in rows.
  const saved = JSON.parse(readFileSync(new URL('../fixtures/forecast-v1.json', import.meta.url), 'utf8')) as { model: unknown; csv: string };

  it('still opens and forecasts what it forecast then', async () => {
    const model = parseModelFile(JSON.stringify(saved.model));
    expect(model.schema.forecast).toMatchObject({ horizon: 3, offsets: expect.arrayContaining([0]), band: expect.any(Array) });
    expect(model.schema.forecast!.relative).toBeUndefined();
    expect(model.schema.forecast!.steps).toBeUndefined();
    const h = make();
    await send(h, { type: 'loadModel', text: JSON.stringify(saved.model) }, 'modelLoaded');
    const { result } = await send(h, { type: 'forecast', modelIndex: 'loaded', file: file(daily(160, 1)) }, 'predicted');
    const now = rowsOf(result.csv);
    const then = rowsOf(saved.csv);
    expect(now.map((r) => r.day)).toEqual(then.map((r) => r.day));
    for (const [i, r] of now.entries()) {
      for (const col of ['sales', 'sales (low)', 'sales (high)']) expect(Number(r[col])).toBeCloseTo(Number(then[i]![col]), 4);
    }
  }, 60_000);
});
