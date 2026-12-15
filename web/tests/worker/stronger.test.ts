// The whole flow with the real engine: rare answers, corrections per category and label, the
// latest rows set aside, a predicted file that holds the answers, example rows for the report,
// and forecasts with zero-filled dates, public holidays and a check for moved data.
import Papa from 'papaparse';
import { describe, expect, it } from 'vitest';
import { PSI_LARGE } from '../../src/data/drift';
import { isoDate } from '../../src/data/forecast';
import { isHoliday } from '../../src/data/holidays';
import { loadEngine } from '../../src/engine/engine';
import type { Engine } from '../../src/engine/engine';
import { parseModelFile } from '../../src/model/modelFile';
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
const DAY0 = Date.UTC(2022, 0, 3) / 86_400_000;

/** Loans granted day after day: the chance of default falls with income and rises with debt. */
function loans(n: number, seed: number, days = 400): string {
  const rnd = lcg(seed);
  const lines = ['granted,income,debt,region,default'];
  for (let i = 0; i < n; i++) {
    const income = 20 + rnd() * 80;
    const debt = rnd() * 50;
    const p = 1 / (1 + Math.exp(-(-1.2 - 0.06 * (income - 60) + 0.08 * (debt - 25))));
    lines.push(`${isoDate(DAY0 + Math.floor((i / n) * days))},${income.toFixed(1)},${debt.toFixed(1)},${['north', 'south', 'east'][i % 3]},${rnd() < p ? 'yes' : 'no'}`);
  }
  return lines.join('\n');
}
const LOAN_FEATURES = [{ name: 'income', kind: 'numeric' as const }, { name: 'debt', kind: 'numeric' as const }];

describe('the latest rows set aside', () => {
  it('checks the model on the last dates of the file and says from when', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(loans(3000, 1)) }, 'csvLoaded');
    const trained = await send(h, { type: 'train', target: 'default', task: 'binary', features: LOAN_FEATURES, effort: 'quick', testBy: 'granted' }, 'trained');
    const r = trained.results[0]!;
    // Day 320 of 400 on: the last fifth.
    expect(r.checkedOn).toMatchObject({ kind: 'test', latest: { column: 'granted', from: isoDate(DAY0 + 320) } });
    expect(r.checkedOn!.rows).toBeGreaterThan(590);
    expect(r.checkedOn!.rows).toBeLessThan(610);
    expect(r.scores.auc!).toBeGreaterThan(0.75);
    if (r.check?.kind !== 'table' || !r.check.cut) throw new Error('check');
    expect(r.check.cut.pos + r.check.cut.neg).toBe(r.checkedOn!.rows);
    // Groups are compared on those same rows.
    const groups = await send(h, { type: 'compare', column: 'region', modelIndex: 0, id: 1 }, 'compared');
    expect(groups.summary.rows).toBe(r.checkedOn!.rows);

    // Three rows of the check, each with its reasons, for the report.
    const ex = r.examples!;
    expect(ex.map((e) => e.title)).toEqual(['The lowest chance', 'A middle chance', 'The highest chance']);
    for (const e of ex) {
      expect(['yes', 'no']).toContain(e.actual);
      expect(e.answer.reasons.map((x) => x.name).sort()).toEqual(['debt', 'income']);
      expect(e.answer.reasons[0]!.value).not.toBe('');
    }
    const chance = (i: number) => (ex[i]!.answer.prediction === 'yes' ? ex[i]!.answer.probability! : 1 - ex[i]!.answer.probability!);
    expect(chance(0)).toBeLessThan(chance(1));
    expect(chance(1)).toBeLessThan(chance(2));
    expect(trained.results.slice(1).every((x) => x.examples === undefined)).toBe(true);
  }, 120_000);

  it('refuses a column that is not a date, and a file whose dates are too few', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(loans(3000, 1)) }, 'csvLoaded');
    expect((await send(h, { type: 'train', target: 'default', task: 'binary', features: LOAN_FEATURES, effort: 'quick', testBy: 'region' }, 'error')).message).toMatch(/not a date column/);
    const few = make();
    await send(few, { type: 'loadCsv', file: file(loans(150, 1)) }, 'csvLoaded');
    expect((await send(few, { type: 'train', target: 'default', task: 'binary', features: LOAN_FEATURES, effort: 'quick', testBy: 'granted' }, 'error')).message).toMatch(/Too few rows have a date/);
  }, 60_000);
});

describe('rows it got most wrong', () => {
  it('lists the planted typing mistakes first, by their row in the whole file', async () => {
    const rnd = lcg(7);
    const lines = ['size,rooms,city,price'];
    for (let i = 0; i < 1200; i++) {
      const size = 40 + rnd() * 160;
      const rooms = 1 + Math.floor(rnd() * 5);
      // One row in 25: the price typed with two zeros too many.
      const price = (size * 3 + rooms * 20) * (i % 25 === 0 ? 100 : 1);
      lines.push(`${size.toFixed(1)},${rooms},${['oslo', 'bergen'][i % 2]},${price.toFixed(0)}`);
    }
    // The file has a blank line after every 100th row, which the reader skips.
    const fileLines: string[] = [];
    const dataAt = new Map<number, number>(); // line number in the file (from 1) -> data row
    lines.forEach((l, i) => {
      fileLines.push(l);
      if (i > 0) dataAt.set(fileLines.length, i - 1);
      if (i > 0 && i % 100 === 0) fileLines.push('');
    });
    // A filtered copy: every other row of the file, with where each one was among the rows read.
    const kept = Array.from({ length: 1200 }, (_, i) => i).filter((i) => i % 2 === 0);
    const filtered = [lines[0]!, ...kept.map((i) => lines[i + 1]!)].join('\n');
    const h = make();
    await send(h, { type: 'loadCsv', file: file(fileLines.join('\n')) }, 'csvLoaded');
    await send(h, { type: 'loadCsv', file: file(filtered), fileRows: Int32Array.from(kept) }, 'csvLoaded');
    const trained = await send(h, { type: 'train', target: 'price', task: 'regression', features: [{ name: 'size', kind: 'numeric' }, { name: 'rooms', kind: 'numeric' }], effort: 'quick' }, 'trained');
    const s = trained.results[0]!.surprises!;
    expect(s.rows.length).toBe(10);
    expect([...s.columns].sort()).toEqual(['rooms', 'size']);
    // Row n of a spreadsheet is line n of the file, the column names being line 1.
    for (const r of s.rows) {
      const cells = fileLines[r.row - 1]!.split(',');
      expect(cells[3]).toBe(r.actual);
      expect(r.cells).toEqual(s.columns.map((c) => cells[['size', 'rooms', 'city', 'price'].indexOf(c)]));
    }
    // The planted mistakes in the rows set aside come first.
    const planted = s.rows.filter((r) => dataAt.get(r.row)! % 25 === 0);
    expect(s.rows.some((r) => r.row > 102)).toBe(true);
    expect(planted.length).toBeGreaterThan(0);
    expect(s.rows.slice(0, planted.length)).toEqual(planted);
    expect(trained.results.slice(1).every((x) => x.surprises === undefined)).toBe(true);
  }, 120_000);
});

describe('a predicted file that also holds the answers', () => {
  it('scores a loaded model on it and compares its groups', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(loans(2000, 1)) }, 'csvLoaded');
    const trained = await send(h, { type: 'train', target: 'default', task: 'binary', features: LOAN_FEATURES, effort: 'quick' }, 'trained');
    // Another computer, another day: only the model file and a newer file.
    const later = make();
    await send(later, { type: 'loadModel', text: JSON.stringify(trained.models[0]) }, 'modelLoaded');
    expect((await send(later, { type: 'compare', column: 'region', modelIndex: 0, id: 1, on: 'file' }, 'error')).message).toMatch(/holds the answers/);
    const { result } = await send(later, { type: 'predict', modelIndex: 'loaded', file: file(loans(900, 5)) }, 'predicted');
    const c = result.checked!;
    expect(c).toMatchObject({ target: 'default', rows: 900, columns: ['granted', 'income', 'debt', 'region'] });
    expect(c.scores.auc!).toBeGreaterThan(0.75);
    if (c.check.kind !== 'table' || !c.check.cut || !c.check.card) throw new Error('check');
    expect(c.check.cut.pos + c.check.cut.neg).toBe(900);
    // The same numbers as the file's own prediction column gives.
    const rows = rowsOf(result.csv);
    const right = rows.filter((r) => r.prediction === r.default).length;
    expect(c.scores.accuracy!).toBeCloseTo(right / 900, 9);

    const groups = await send(later, { type: 'compare', column: 'region', modelIndex: 0, id: 2, on: 'file' }, 'compared');
    expect(groups.on).toBe('file');
    expect(groups.summary.groups.map((g) => g.group).sort()).toEqual(['east', 'north', 'south']);
    expect(groups.summary.rows).toBe(900);
    expect((await send(later, { type: 'compare', column: 'nope', modelIndex: 0, id: 3, on: 'file' }, 'error')).message).toMatch(/not in that file/);

    // A file without answers, or with a handful, is predicted and nothing more.
    const plain = await send(later, { type: 'predict', modelIndex: 'loaded', file: file('income,debt\n30,40\n80,5\n') }, 'predicted');
    expect(plain.result.checked).toBeUndefined();
    expect((await send(later, { type: 'compare', column: 'income', modelIndex: 0, id: 4, on: 'file' }, 'error')).message).toMatch(/holds the answers/);
    const handful = await send(later, { type: 'predict', modelIndex: 'loaded', file: file(loans(20, 2)) }, 'predicted');
    expect(handful.result.checked).toBeUndefined();
  }, 120_000);

  it('does the same for a number', async () => {
    const rnd = lcg(8);
    const make1 = (n: number) => ['size,rooms,price', ...Array.from({ length: n }, () => {
      const size = 40 + rnd() * 160;
      const rooms = 1 + Math.floor(rnd() * 5);
      return `${size.toFixed(0)},${rooms},${(50 + 2 * size + 10 * rooms + (rnd() - 0.5) * 20).toFixed(1)}`;
    })].join('\n');
    const h = make();
    await send(h, { type: 'loadCsv', file: file(make1(1200)) }, 'csvLoaded');
    await send(h, { type: 'train', target: 'price', task: 'regression', features: [{ name: 'size', kind: 'numeric' }, { name: 'rooms', kind: 'numeric' }], effort: 'quick' }, 'trained');
    const { result } = await send(h, { type: 'predict', modelIndex: 0, file: file(make1(300)) }, 'predicted');
    expect(result.checked).toMatchObject({ target: 'price', rows: 300 });
    expect(result.checked!.scores.r2!).toBeGreaterThan(0.95);
    expect(result.checked!.scores.mae!).toBeLessThan(15);
    const groups = await send(h, { type: 'compare', column: 'rooms', modelIndex: 0, id: 1, on: 'file' }, 'compared');
    expect(groups.summary.groups).toHaveLength(5);
  }, 120_000);
});

describe('a rare answer', () => {
  it('weighted up, keeps corrected chances with a cut-off under 1%', async () => {
    // Fraud in about 0.5% of payments, well told apart by the amount and the hour.
    const rnd = lcg(11);
    const lines = ['amount,hour,fraud'];
    for (let i = 0; i < 24_000; i++) {
      const amount = rnd() * 1000;
      const hour = Math.floor(rnd() * 24);
      const p = 1 / (1 + Math.exp(-(-8.2 + 0.004 * amount + (hour < 5 ? 1.5 : 0))));
      lines.push(`${amount.toFixed(0)},${hour},${rnd() < p ? 'yes' : 'no'}`);
    }
    const h = make();
    await send(h, { type: 'loadCsv', file: file(lines.join('\n')) }, 'csvLoaded');
    const trained = await send(h, {
      type: 'train', target: 'fraud', task: 'binary', features: [{ name: 'amount', kind: 'numeric' }, { name: 'hour', kind: 'numeric' }], effort: 'quick', balance: true,
    }, 'trained');
    const s = trained.models[0]!.schema;
    // The chances are honest again (a payment is rarely fraud), and the cut-off sits where training aimed: under 1%.
    expect(s.calibration).toBeDefined();
    expect(s.threshold!).toBeLessThan(0.01);
    expect(s.threshold!).toBeGreaterThanOrEqual(0.001);
    const check = trained.results[0]!.check;
    if (check?.kind !== 'table' || !check.cut || !check.reliability) throw new Error('check');
    expect(check.cut.at).toHaveLength(117);
    const stated = check.reliability.reduce((n, b) => n + b.stated * b.rows, 0) / check.reliability.reduce((n, b) => n + b.rows, 0);
    const rate = check.cut.pos / (check.cut.pos + check.cut.neg);
    expect(Math.abs(stated - rate)).toBeLessThan(0.004);
    expect(parseModelFile(JSON.stringify(trained.models[0]))).toEqual(trained.models[0]);
  }, 180_000);
});

describe('several categories and several labels', () => {
  it('keeps chances that add up to 1, corrected per category where that helps, in a file that reads back', async () => {
    const rnd = lcg(21);
    const lines = ['x,z,grade'];
    for (let i = 0; i < 2400; i++) {
      const x = rnd() * 10;
      const z = rnd() * 10;
      const v = x + 0.5 * z + (rnd() - 0.5) * 6;
      lines.push(`${x.toFixed(2)},${z.toFixed(2)},${v < 5 ? 'low' : v < 9 ? 'mid' : 'high'}`);
    }
    const h = make();
    await send(h, { type: 'loadCsv', file: file(lines.join('\n')) }, 'csvLoaded');
    const trained = await send(h, { type: 'train', target: 'grade', task: 'multiclass', features: [{ name: 'x', kind: 'numeric' }, { name: 'z', kind: 'numeric' }], effort: 'quick' }, 'trained');
    for (const model of trained.models) {
      const cal = model.schema.calibrations;
      if (cal) expect(cal).toHaveLength(3);
      if (model.blend?.weights) expect(model.blend.weights).toHaveLength(3);
      expect(parseModelFile(JSON.stringify(model))).toEqual(model);
    }
    for (let i = 0; i < trained.models.length; i++) {
      const { result } = await send(h, { type: 'predict', modelIndex: i, file: file('x,z\n1,1\n5,5\n9,9\n4.4,2.2\n') }, 'predicted');
      for (const r of rowsOf(result.csv)) {
        expect(Number(r.probability_low) + Number(r.probability_mid) + Number(r.probability_high)).toBeCloseTo(1, 4);
        const best = (['low', 'mid', 'high'] as const).reduce((a, b) => (Number(r[`probability_${b}`]) > Number(r[`probability_${a}`]) ? b : a));
        expect(r.prediction).toBe(best);
      }
    }
    // The check the page shows was made with the same corrected chances the file gives.
    const one = await send(h, { type: 'predictOne', modelIndex: 0, values: { x: '9', z: '9' }, id: 1 }, 'predictedOne');
    expect(one.answer.prediction).toBe('high');
  }, 180_000);

  it('corrects each label on its own', async () => {
    const rnd = lcg(31);
    const lines = ['a,b,tags'];
    for (let i = 0; i < 2000; i++) {
      const a = rnd() * 10;
      const b = rnd() * 10;
      const tags = [a + (rnd() - 0.5) * 5 > 5 ? 'big' : '', b + (rnd() - 0.5) * 5 > 7 ? 'top' : ''].filter((x) => x !== '').join(';');
      lines.push(`${a.toFixed(2)},${b.toFixed(2)},${tags === '' ? 'none' : tags}`);
    }
    const h = make();
    await send(h, { type: 'loadCsv', file: file(lines.join('\n')) }, 'csvLoaded');
    const trained = await send(h, { type: 'train', target: 'tags', task: 'multilabel', features: [{ name: 'a', kind: 'numeric' }, { name: 'b', kind: 'numeric' }], effort: 'quick' }, 'trained');
    const model = trained.models[0]!;
    const labels = model.schema.classLabels;
    expect(model.schema.calibrations).toHaveLength(labels.length);
    expect(model.schema.calibrations!.some((c) => c !== null && c.a > 0)).toBe(true);
    expect(parseModelFile(JSON.stringify(model))).toEqual(model);
    const { result } = await send(h, { type: 'predict', modelIndex: 0, file: file('a,b\n9.5,9.5\n0.5,0.5\n') }, 'predicted');
    const rows = rowsOf(result.csv);
    expect(Number(rows[0]!.probability_big)).toBeGreaterThan(0.8);
    expect(Number(rows[1]!.probability_big)).toBeLessThan(0.2);
    expect(Number(rows[0]!.probability_top)).toBeGreaterThan(0.7);
  }, 180_000);
});

describe('a forecast of daily amounts', () => {
  /** A shop closed on public holidays (no row at all) and on some other days; busy before a holiday. */
  function shop(n: number, withDate = (d: number) => !isHoliday('US', d)): string {
    const rnd = lcg(41);
    const lines = ['day,sales'];
    for (let i = 0; i < n; i++) {
      const d = DAY0 + i;
      const noise = (rnd() - 0.5) * 8;
      if (!withDate(d)) continue;
      lines.push(`${isoDate(d)},${(300 + 40 * Math.sin((2 * Math.PI * (i % 7)) / 7) + noise).toFixed(1)}`);
    }
    return lines.join('\n');
  }

  it('counts a missing date as 0, knows the public holidays, and tells when the history has moved', async () => {
    const n = 1100; // three years, about 33 holidays
    const h = make();
    await send(h, { type: 'loadCsv', file: file(shop(n)) }, 'csvLoaded');
    const trained = await send(h, {
      type: 'train', target: 'sales', task: 'regression', features: [], effort: 'quick', forecast: { date: 'day', series: null, horizon: 7, fill: 'zero', holidays: 'US' },
    }, 'trained');
    const model = trained.models[0]!;
    expect(model.schema.forecast).toMatchObject({ fill: 'zero', holidays: 'US', grid: true });
    expect(model.schema.features.map((f) => f.name)).toEqual(expect.arrayContaining(['public holiday', 'days to the next public holiday']));
    expect(model.schema.features.some((f) => f.seen !== undefined)).toBe(true);
    expect(parseModelFile(JSON.stringify(model))).toEqual(model);
    const check = trained.results[0]!.check;
    if (check?.kind !== 'backtest') throw new Error('kind');
    expect(check).toMatchObject({ zero: true });
    expect(check.filled).toBeGreaterThan(25);

    // The end of the history is 7 January 2025 … find a holiday inside the next week by cutting the history before one.
    const upTo = (last: number) => shop(n, (d) => d <= last && !isHoliday('US', d));
    const jul4 = Date.UTC(2024, 6, 4) / 86_400_000;
    const { result } = await send(h, { type: 'forecast', modelIndex: 0, file: file(upTo(jul4 - 3)) }, 'predicted');
    const rows = rowsOf(result.csv);
    expect(rows.map((r) => r.day)).toEqual(Array.from({ length: 7 }, (_, k) => isoDate(jul4 - 2 + k)));
    const at = (d: number) => Number(rows.find((r) => r.day === isoDate(d))!.sales);
    // Closed on the holiday: next to nothing; open the days around it.
    expect(at(jul4)).toBeLessThan(80);
    expect(at(jul4 - 1)).toBeGreaterThan(220);
    expect(at(jul4 + 1)).toBeGreaterThan(220);
    expect(result.forecast).toMatchObject({ zero: true });
    // The same shop: its history looks like the one the model learned from.
    expect(result.drift!.features[0]!.psi).toBeLessThan(PSI_LARGE);

    // A history ten times as large: its week-to-week changes are nothing like before.
    const big = upTo(jul4 - 3).split('\n').map((l, i) => (i === 0 ? l : `${l.split(',')[0]},${(Number(l.split(',')[1]) * 10).toFixed(1)}`)).join('\n');
    const moved = await send(h, { type: 'forecast', modelIndex: 0, file: file(big) }, 'predicted');
    expect(moved.result.drift!.features[0]!.psi).toBeGreaterThan(PSI_LARGE);
  }, 240_000);

  it('leaves both out unless asked, and holidays out of a monthly history', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(shop(500)) }, 'csvLoaded');
    const plain = await send(h, { type: 'train', target: 'sales', task: 'regression', features: [], effort: 'quick', forecast: { date: 'day', series: null, horizon: 3 } }, 'trained');
    expect(plain.models[0]!.schema.forecast!.fill).toBeUndefined();
    expect(plain.models[0]!.schema.forecast!.holidays).toBeUndefined();
    expect(plain.models[0]!.schema.features.map((f) => f.name)).not.toContain('public holiday');

    const months = ['month,sales', ...Array.from({ length: 80 }, (_, i) => `${2015 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01,${100 + i + 10 * (i % 12)}`)].join('\n');
    const m = make();
    await send(m, { type: 'loadCsv', file: file(months) }, 'csvLoaded');
    const monthly = await send(m, { type: 'train', target: 'sales', task: 'regression', features: [], effort: 'quick', forecast: { date: 'month', series: null, horizon: 3, holidays: 'US' } }, 'trained');
    expect(monthly.models[0]!.schema.forecast!.holidays).toBeUndefined();
  }, 180_000);
});
