// The whole flow with the real engine: rows set aside, corrected chances, the mix, rules, moved
// data, groups, and columns known in advance for a forecast.
import Papa from 'papaparse';
import { describe, expect, it } from 'vitest';
import { PSI_LARGE } from '../../src/data/drift';
import { isoDate } from '../../src/data/forecast';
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

/** Loans: the chance of default falls with income and rises with debt; the region changes nothing. */
function loans(n: number, seed: number, shift = 0): string {
  const rnd = lcg(seed);
  const lines = ['income,debt,region,default'];
  for (let i = 0; i < n; i++) {
    const income = 20 + rnd() * 80 + shift;
    const debt = rnd() * 50;
    const p = 1 / (1 + Math.exp(-(-1.2 - 0.06 * (income - shift - 60) + 0.08 * (debt - 25))));
    lines.push(`${income.toFixed(1)},${debt.toFixed(1)},${['north', 'south', 'east'][i % 3]},${rnd() < p ? 'yes' : 'no'}`);
  }
  return lines.join('\n');
}
const LOAN_FEATURES = [{ name: 'income', kind: 'numeric' as const }, { name: 'debt', kind: 'numeric' as const }];

describe('two answers, checked on rows set aside', () => {
  it('scores once on a fifth of the rows, corrects the chances, and offers scorecard numbers', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(loans(3000, 1)) }, 'csvLoaded');
    const trained = await send(h, { type: 'train', target: 'default', task: 'binary', features: LOAN_FEATURES, effort: 'quick' }, 'trained');
    expect(trained.results.filter((r) => !r.blend)).toHaveLength(2);
    for (const [i, r] of trained.results.entries()) {
      expect(r.checkedOn).toEqual({ kind: 'test', rows: 600 });
      const check = r.check;
      if (check?.kind !== 'table' || !check.cut || !check.card || !check.reliability) throw new Error('check');
      expect(check.cut.pos + check.cut.neg).toBe(600);
      expect(check.card.deciles.reduce((s, d) => s + d.rows, 0)).toBe(600);
      expect(check.card.gini).toBeCloseTo(2 * r.scores.auc! - 1, 9);
      expect(check.card.ks).toBeGreaterThan(0.2);
      // Tenths by score: the top one holds a larger share of defaults than the bottom one.
      expect(check.card.deciles[0]!.hits).toBeGreaterThan(check.card.deciles[9]!.hits);
      // Stated chances come true to within a few points, on rows the correction never saw.
      let gap = 0;
      for (const b of check.reliability) gap += (b.rows / 600) * Math.abs(b.stated - b.rate);
      expect(gap).toBeLessThan(0.09); // ten bins of about 60 rows each are noisy by themselves
      const model = trained.models[i]!;
      expect(model.schema.calibration!.a).toBeGreaterThan(0);
      expect(model.schema.threshold).toBeUndefined();
      // How the training rows were spread is kept for later comparison.
      expect(model.schema.features[0]!.seen!.shares.length).toBeGreaterThan(5);
      expect(parseModelFile(JSON.stringify(model))).toEqual(model);
      if (r.blend) {
        expect(model.blend).toMatchObject({ engine: r.blend.engine, weight: r.blend.weight });
        expect(r.blend.engine).not.toBe(r.engine);
        expect(rawModelDownload(model).note).toMatch(/This is a mix of two models/);
        expect(JSON.parse(rawModelDownload(model).text).models).toHaveLength(2);
      }
      expect(rawModelDownload(model).note).toMatch(/corrects the model's probability/);
    }

    // Every model answers, the mix included, with a chance between 0 and 1.
    for (let i = 0; i < trained.models.length; i++) {
      const one = await send(h, { type: 'predictOne', modelIndex: i, values: { income: '25', debt: '45' }, id: i }, 'predictedOne');
      const safe = await send(h, { type: 'predictOne', modelIndex: i, values: { income: '95', debt: '5' }, id: i }, 'predictedOne');
      expect(one.answer.reasons.map((r) => r.name).sort()).toEqual(['debt', 'income']);
      expect(safe.answer.prediction).toBe('no');
      expect(safe.answer.probability).toBeGreaterThan(0.9);
    }

    // New rows like the old ones raise no alarm; rows with incomes far higher do.
    const same = await send(h, { type: 'predict', modelIndex: 0, file: file(loans(500, 2)) }, 'predicted');
    expect(same.result.drift!.rows).toBe(500);
    expect(same.result.drift!.features.every((f) => f.psi < PSI_LARGE)).toBe(true);
    const moved = await send(h, { type: 'predict', modelIndex: 0, file: file(loans(500, 2, 40)) }, 'predicted');
    expect(moved.result.drift!.features[0]).toMatchObject({ name: 'income' });
    expect(moved.result.drift!.features[0]!.psi).toBeGreaterThan(PSI_LARGE);
    expect(moved.result.drift!.features.find((f) => f.name === 'debt')!.psi).toBeLessThan(PSI_LARGE);
    expect(rowsOf(moved.result.csv)).toHaveLength(500);

    // Groups of the rows set aside, by a column the model never learned from.
    const groups = await send(h, { type: 'compare', column: 'region', modelIndex: 0, id: 7 }, 'compared');
    expect(groups.id).toBe(7);
    expect(groups.summary).toMatchObject({ column: 'region', task: 'binary', rows: 600, second: 'yes', unlisted: 0 });
    expect(groups.summary.groups.map((g) => g.group).sort()).toEqual(['east', 'north', 'south']);
    expect(groups.summary.groups.reduce((s, g) => s + g.rows, 0)).toBe(600);
    for (const g of groups.summary.groups) expect(g.right).toBeGreaterThan(0.6);
    // Once the rows are read afresh the answers for the old ones are gone.
    await send(h, { type: 'loadCsv', file: file(loans(3000, 1)) }, 'csvLoaded');
    const gone = await send(h, { type: 'compare', column: 'region', modelIndex: 0, id: 8 }, 'error');
    expect(gone).toMatchObject({ aside: true, fatal: false });
    expect(gone.message).toMatch(/right after training/);
  }, 120_000);

  it('with too few rows nothing is set aside, and the page is told so', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(loans(150, 3)) }, 'csvLoaded');
    const trained = await send(h, { type: 'train', target: 'default', task: 'binary', features: LOAN_FEATURES, effort: 'quick' }, 'trained');
    for (const [i, r] of trained.results.entries()) {
      expect(r.checkedOn).toEqual({ kind: 'validation', rows: 150 });
      expect(trained.models[i]!.schema.calibration).toBeUndefined();
    }
    expect((await send(h, { type: 'compare', column: 'region', modelIndex: 0, id: 1 }, 'error')).aside).toBe(true);
  }, 60_000);
});

describe('rules the model must follow', () => {
  it('a higher value never lowers the answer where that was demanded, whatever the data say', async () => {
    // The price rises and falls with size (a wave); the rule says it may only rise.
    const rnd = lcg(4);
    const lines = ['size,rooms,price'];
    for (let i = 0; i < 1500; i++) {
      const size = rnd() * 10;
      const rooms = 1 + Math.floor(rnd() * 5);
      lines.push(`${size.toFixed(3)},${rooms},${(10 * size + 25 * Math.sin(size * 2) + 5 * rooms + (rnd() - 0.5) * 4).toFixed(2)}`);
    }
    const features = [{ name: 'size', kind: 'numeric' as const }, { name: 'rooms', kind: 'numeric' as const }];
    const sweep = async (monotone?: Record<string, 1 | -1>) => {
      const h = make();
      await send(h, { type: 'loadCsv', file: file(lines.join('\n')) }, 'csvLoaded');
      const trained = await send(h, { type: 'train', target: 'price', task: 'regression', features, effort: 'quick', ...(monotone ? { monotone } : {}) }, 'trained');
      const falls: number[] = [];
      for (let m = 0; m < trained.models.length; m++) {
        let before = -Infinity;
        let fell = 0;
        for (let s = 0; s <= 10; s += 0.25) {
          const one = await send(h, { type: 'predictOne', modelIndex: m, values: { size: String(s), rooms: '3' }, id: 1 }, 'predictedOne');
          const v = Number(one.answer.prediction);
          if (v < before - 1e-6) fell++;
          before = v;
        }
        falls.push(fell);
      }
      return { falls, trained };
    };
    const free = await sweep();
    expect(Math.max(...free.falls)).toBeGreaterThan(3); // left alone, it follows the wave down
    expect(free.trained.models[0]!.schema.monotone).toBeUndefined();
    const ruled = await sweep({ size: 1 });
    expect(ruled.falls.every((f) => f === 0)).toBe(true); // both libraries and their mix
    const model = ruled.trained.models[0]!;
    expect(model.schema.monotone).toEqual({ size: 1 });
    expect(parseModelFile(JSON.stringify(model)).schema.monotone).toEqual({ size: 1 });
    expect(rawModelDownload(model).note).toMatch(/Made to keep to a direction: size \(never lowers\)/);
    // The price of the rule shows on the rows set aside.
    expect(ruled.trained.results[0]!.scores.mae!).toBeGreaterThan(free.trained.results[0]!.scores.mae!);
  }, 180_000);
});

describe('a forecast with a column known in advance', () => {
  const DAY0 = Date.UTC(2023, 0, 2) / 86_400_000;
  // Promotions on about a third of the days, in no pattern, so that only the plan says when the next one is.
  const PROMO = (() => {
    const rnd = lcg(77);
    return Array.from({ length: 600 }, () => rnd() < 0.3);
  })();
  const promoOn = (i: number) => PROMO[i]!;
  function history(n: number, future: { promo: boolean }[] | null): string {
    const rnd = lcg(6);
    const lines = ['day,promo,sales'];
    for (let i = 0; i < n; i++) lines.push(`${isoDate(DAY0 + i)},${promoOn(i) ? 'yes' : 'no'},${(200 + 0.1 * i + (promoOn(i) ? 60 : 0) + (rnd() - 0.5) * 6).toFixed(2)}`);
    (future ?? []).forEach((f, k) => lines.push(`${isoDate(DAY0 + n + k)},${f.promo ? 'yes' : 'no'},`));
    return lines.join('\n');
  }
  const FEATURES = [{ name: 'promo', kind: 'categorical' as const }];

  it('uses the planned value of the day itself, read from rows after the end of the history', async () => {
    const plan = [true, false, false, true, false];
    const h = make();
    await send(h, { type: 'loadCsv', file: file(history(500, plan.map((promo) => ({ promo })))) }, 'csvLoaded');
    const trained = await send(h, {
      type: 'train', target: 'sales', task: 'regression', features: FEATURES, effort: 'quick', forecast: { date: 'day', series: null, horizon: 5, known: ['promo'] },
    }, 'trained');
    const model = trained.models[0]!;
    expect(model.schema.forecast).toMatchObject({ known: ['promo'], carried: ['promo'], grid: true });
    expect(model.schema.features.map((f) => f.name)).toContain('promo, known ahead');
    // The rows after the end are the future, not rows that were left out.
    expect(trained.droppedRows).toBe(5);
    const check = trained.results[0]!.check;
    if (check?.kind !== 'backtest') throw new Error('kind');
    // Promotions come and go: repeating an earlier value is far off, knowing the plan is not.
    expect(check.mae).toBeLessThan(6);
    expect(check.naiveMae).toBeGreaterThan(15);

    const { result } = await send(h, { type: 'forecast', modelIndex: 0 }, 'predicted');
    const rows = rowsOf(result.csv);
    expect(rows.map((r) => r.day)).toEqual(plan.map((_, k) => isoDate(DAY0 + 500 + k)));
    rows.forEach((r, k) => expect(Math.abs(Number(r.sales) - (250 + (plan[k] ? 60 : 0)))).toBeLessThan(12));
    expect(result.forecast).toMatchObject({ known: ['promo'], blind: 0 });

    // Without the plan the forecast is still made, and says what it lacked.
    const fresh = make();
    await send(fresh, { type: 'loadModel', text: JSON.stringify(model) }, 'modelLoaded');
    const blind = await send(fresh, { type: 'forecast', modelIndex: 'loaded', file: file(history(500, null)) }, 'predicted');
    expect(blind.result.forecast).toMatchObject({ known: ['promo'], blind: 5 });
    expect((await send(fresh, { type: 'forecast', modelIndex: 'loaded', file: file('day,sales\n2024-01-01,5\n') }, 'error')).message).toMatch(/"promo" is missing/);
  }, 120_000);
});
