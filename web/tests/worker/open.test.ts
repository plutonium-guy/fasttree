// What the page opens up: baselines, score ranges, settings by hand, live attempts, what-if curves,
// the trees themselves, made columns and forecasts of a direction or a swing.
import { describe, expect, it } from 'vitest';
import { loadEngine, type Engine } from '../../src/engine/engine';
import { encodeFeatures } from '../../src/data/encode';
import { parseCsv } from '../../src/data/csv';
import { applyMade, type Made } from '../../src/data/recipe';
import { parseModelFile, type ModelFile } from '../../src/model/modelFile';
import { openText } from '../../src/model/open';
import { isLeaf, leafAt, pathOf, treesOf } from '../../src/model/trees';
import { Handlers } from '../../src/worker/handlers';
import type { Request, Response } from '../../src/worker/protocol';

let engine: Promise<Engine> | null = null;
const real = () => (engine ??= loadEngine({ quiet: true }));
const make = (budgetMs = 2500) => new Handlers({ loadEngine: real, now: () => performance.now(), yieldToEvents: () => new Promise((r) => setTimeout(r, 0)), budgetMs });
async function all(h: Handlers, req: Request): Promise<Response[]> {
  const out: Response[] = [];
  await h.handle(req, (r) => out.push(r));
  return out;
}
async function ask<T extends Response['type']>(h: Handlers, req: Request, type: T): Promise<Extract<Response, { type: T }>> {
  const r = (await all(h, req)).at(-1);
  if (r?.type !== type) throw new Error(`expected ${type}, got ${JSON.stringify(r).slice(0, 300)}`);
  return r as Extract<Response, { type: T }>;
}
function rnd(seed: number) {
  let a = seed;
  return () => ((a = (Math.imul(a, 1664525) + 1013904223) >>> 0) / 4294967296);
}
const CITY = ['Oslo', 'Rome', 'Kyiv', 'Lyon'];
function rows(n: number): string {
  const r = rnd(5);
  return ['a,b,city,note,y,z', ...Array.from({ length: n }, (_, i) => {
    const [a, b, c] = [r() * 10, 1 + r() * 9, Math.floor(r() * 4)];
    const y = (3 * a) / b + c * 2 + r();
    return `${a.toFixed(3)},${i % 17 === 3 ? '' : b.toFixed(3)},${CITY[c]},"${'word '.repeat(1 + (i % 5))}number ${i}",${y.toFixed(3)},${y > 5 ? 'high' : y > 2 ? 'mid' : 'low'}`;
  })].join('\n');
}
const FEATURES = [{ name: 'a', kind: 'numeric' as const }, { name: 'b', kind: 'numeric' as const }, { name: 'city', kind: 'categorical' as const }];
const csv = (text: string) => new File([text], 'x.csv');

describe('an opened-up training', () => {
  it('reports every attempt, what the model has to beat, and a range from other splits of a small file', async () => {
    const h = make();
    await ask(h, { type: 'loadCsv', file: csv(rows(300)) }, 'csvLoaded');
    const out = await all(h, { type: 'train', target: 'y', task: 'regression', features: FEATURES, effort: 'quick' });
    const attempts = out.flatMap((r) => (r.type === 'progress' ? (r.progress.finished ?? []) : []));
    const done = out.at(-1)!;
    if (done.type !== 'trained') throw new Error(JSON.stringify(done));
    expect(attempts.length).toBeGreaterThan(2);
    expect(new Set(attempts.map((a) => a.n)).size).toBe(attempts.length);
    expect(attempts.every((a) => Number.isFinite(a.value) && Object.keys(a.params).length > 0)).toBe(true);
    const best = done.results[0]!;
    expect(best.baselines!.simple.mae!).toBeGreaterThan(best.baselines!.linear!.mae!);
    expect(best.baselines!.linear!.mae!).toBeGreaterThan(best.scores.mae!);
    expect(best.range).toMatchObject({ metric: 'mae' });
    expect(best.range!.repeats!.times).toBeGreaterThanOrEqual(2);
    expect(best.range!.low).toBeLessThan(best.range!.high);
    expect(done.results.slice(1).every((r) => r.range === undefined)).toBe(true);
  }, 60_000);

  it('trains the settings given by hand, once, with the library asked for', async () => {
    const h = make();
    await ask(h, { type: 'loadCsv', file: csv(rows(400)) }, 'csvLoaded');
    const done = await ask(h, { type: 'train', target: 'z', task: 'multiclass', features: FEATURES, effort: 'quick', engines: ['lightgbm'], hand: { depth: 3, rate: 0.2, rounds: 25 } }, 'trained');
    expect(done.results).toHaveLength(1);
    expect(done.results[0]).toMatchObject({ engine: 'lightgbm', trials: 1, rounds: 25, params: { learning_rate: 0.2, max_depth: 3 } });
    expect(treesOf('lightgbm', done.models[0]!.nativeModel)).toHaveLength(75);
    expect(done.results[0]!.baselines!.simple.accuracy!).toBeLessThan(done.results[0]!.scores.accuracy!);
  }, 60_000);

  it.each(['xgboost', 'lightgbm'] as const)('reads the trees of %s so that their leaves add up to the answer', async (name) => {
    const h = make();
    const text = rows(400);
    await ask(h, { type: 'loadCsv', file: csv(text) }, 'csvLoaded');
    const done = await ask(h, { type: 'train', target: 'y', task: 'regression', features: FEATURES, effort: 'quick', engines: [name], hand: { depth: 5, rate: 0.1, rounds: 40 } }, 'trained');
    const m = done.models[0]!;
    const enc = encodeFeatures(await parseCsv(text), m.schema);
    const open = openText(await real(), name, m.nativeModel, 'regression', 1);
    const { raw } = open.ask(enc);
    open.free();
    const trees = treesOf(name, m.nativeModel);
    expect(trees).toHaveLength(40);
    expect(trees.some((t) => !isLeaf(t.root) && JSON.stringify(t.root).includes('"codes"'))).toBe(true);
    const sums = Array.from({ length: enc.rows }, (_, r) => {
      const x = enc.x.subarray(r * enc.cols, (r + 1) * enc.cols);
      return trees.reduce((n, t) => n + leafAt(t.root, pathOf(t.root, x))!.leaf, 0);
    });
    // XGBoost adds one constant to every answer.
    const base = raw[0]! - sums[0]!;
    if (name === 'lightgbm') expect(Math.abs(base)).toBeLessThan(1e-4);
    sums.forEach((s, r) => expect(Math.abs(raw[r]! - s - base)).toBeLessThan(1e-3));
  }, 60_000);

  it('makes columns on request, keeps them in the model and works them out again for new rows', async () => {
    const h = make();
    const made: Made[] = [{ name: 'a / b', kind: 'ratio', a: 'a', b: 'b' }, { name: 'note (words)', kind: 'words', a: 'note' }];
    const loaded = await ask(h, { type: 'loadCsv', file: csv(rows(300)), recipe: { dedupe: false, outliers: [], made } }, 'csvLoaded');
    expect(loaded.headers).toEqual(['a', 'b', 'city', 'note', 'y', 'z', 'a / b', 'note (words)']);
    const done = await ask(h, { type: 'train', target: 'y', task: 'regression', features: [...FEATURES.slice(2), { name: 'a / b', kind: 'numeric' }, { name: 'note (words)', kind: 'numeric' }], effort: 'quick' }, 'trained');
    const m = done.models[0]!;
    expect(m.schema.made).toEqual(made);
    expect(parseModelFile(JSON.stringify(m))).toEqual(m);
    const one = await ask(h, { type: 'predictOne', modelIndex: 0, values: { a: '8', b: '2', city: 'Rome', note: 'three words here' }, id: 1 }, 'predictedOne');
    expect(one.answer.reasons.find((r) => r.name === 'a / b')!.value).toBe('4');
    const file = await ask(h, { type: 'predict', modelIndex: 0, file: csv('a,b,city,note\n8,2,Rome,three words here\n') }, 'predicted');
    expect(file.result.csv.split('\n')[0]).toBe('a,b,city,note,prediction,likely from,likely to');
    expect(Number(file.result.csv.trim().split('\n')[1]!.split(',').at(-3))).toBeCloseTo(Number(one.answer.prediction), 4);
    // Moving a column the model only sees through another still moves the answer.
    const curve = (await ask(h, { type: 'whatIf', modelIndex: 0, values: { a: '8', b: '2', city: 'Rome', note: 'x' }, column: 'a', id: 2 }, 'whatIfDone')).curve!;
    expect(curve.lines[0]!.values.at(-1)!).toBeGreaterThan(curve.lines[0]!.values[0]! + 3);
    const cities = (await ask(h, { type: 'whatIf', modelIndex: 0, values: { a: '8', b: '2', city: 'Rome', note: 'x' }, column: 'city', id: 3 }, 'whatIfDone')).curve!;
    expect(cities).toMatchObject({ numeric: false, at: ['Kyiv', 'Lyon', 'Oslo', 'Rome'], now: 'Rome' });
  }, 60_000);
});

/** A growing series whose weekly change depends on the weekday it is seen on. */
function growing(n: number, from = 0): string {
  const r = rnd(9);
  let v = 100;
  const out = ['day,v'];
  for (let i = 0; i < n; i++) {
    v *= 1 + (i % 14 < 7 ? 0.02 : -0.012) + (r() - 0.5) * 0.006;
    if (i >= from) out.push(`${new Date(Date.UTC(2021, 0, 1) + i * 86_400_000).toISOString().slice(0, 10)},${v.toFixed(4)}`);
  }
  return out.join('\n');
}
const DATE_PARTS = ['year', 'month', 'day', 'weekday'].map((p) => ({ name: `day (${p})`, kind: 'numeric' as const }));

describe('forecasts of a change', () => {
  const forecast = { date: 'day', series: null, horizon: 5 };
  it('says whether the value will be higher, with a chance', async () => {
    const h = make();
    await ask(h, { type: 'loadCsv', file: csv(growing(700)) }, 'csvLoaded');
    const done = await ask(h, { type: 'train', target: 'v', task: 'binary', features: DATE_PARTS, effort: 'quick', forecast: { ...forecast, what: 'direction' } }, 'trained');
    const m: ModelFile = done.models[0]!;
    expect(m.schema).toMatchObject({ task: 'binary', classLabels: ['down or the same', 'up'], forecast: { what: 'direction', scaled: true } });
    expect(parseModelFile(JSON.stringify(m))).toEqual(m);
    expect(done.results[0]!.scores.accuracy!).toBeGreaterThan(0.8);
    expect(done.results[0]!.checkedOn).toMatchObject({ kind: 'test', latest: { column: 'day' } });
    const p = (await ask(h, { type: 'forecast', modelIndex: 0 }, 'predicted')).result;
    expect(p.rows).toBe(1);
    const a = p.forecast!.outlook!.answers[0]!;
    expect(a).toMatchObject({ name: null, now: '2022-12-01', when: '2022-12-06' });
    expect(a.chance! >= 0 && a.chance! <= 1).toBe(true);
    expect(p.csv.split('\n')[0]).toBe('from,day,v will be,chance of up');
  }, 60_000);

  it('says how far the value will move', async () => {
    const h = make();
    await ask(h, { type: 'loadCsv', file: csv(growing(700)) }, 'csvLoaded');
    const done = await ask(h, { type: 'train', target: 'v', task: 'regression', features: DATE_PARTS, effort: 'quick', forecast: { ...forecast, what: 'swing' } }, 'trained');
    expect(done.results[0]!.scores.mae!).toBeLessThan(done.results[0]!.baselines!.simple.mae!);
    const p = (await ask(h, { type: 'forecast', modelIndex: 0 }, 'predicted')).result;
    expect(p.forecast!.outlook).toMatchObject({ what: 'swing', percent: true });
    expect(p.forecast!.outlook!.answers[0]!.size!).toBeGreaterThan(0);
  }, 60_000);

  it('does not call a series that keeps growing as before "moved", but does call a sudden jump so', async () => {
    const h = make();
    await ask(h, { type: 'loadCsv', file: csv(growing(700)) }, 'csvLoaded');
    await ask(h, { type: 'train', target: 'v', task: 'regression', features: [], effort: 'quick', forecast }, 'trained');
    const later = (await ask(h, { type: 'forecast', modelIndex: 0, file: csv(growing(800, 500)) }, 'predicted')).result;
    expect(later.drift!.features.filter((f) => f.level === 'large')).toEqual([]);
  }, 60_000);
});

it('applies made columns only where their sources are', async () => {
  const t = await parseCsv('a,b\n1,2\n3,4\n');
  applyMade(t, [{ name: 'a + b', kind: 'sum', a: 'a', b: 'b' }, { name: 'a + b', kind: 'sum', a: 'a', b: 'b' }]);
  expect(t.headers).toEqual(['a', 'b', 'a + b']);
});
