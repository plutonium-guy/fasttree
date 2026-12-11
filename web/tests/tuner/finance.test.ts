// The pieces behind the final check: the set-aside rows, corrected chances, scorecard numbers,
// the mix of two models, data that has moved, groups, and the money view.
import { describe, expect, it } from 'vitest';
import type { Table } from '../../src/data/csv';
import { detectColumns, detectTask } from '../../src/data/detect';
import { driftOf, withSeen } from '../../src/data/drift';
import type { Schema } from '../../src/data/encode';
import { onGrid, readSeries, stepsFor } from '../../src/data/forecast';
import { compareGroups } from '../../src/data/groups';
import { testSplit } from '../../src/data/split';
import { dataWarnings } from '../../src/data/warnings';
import { blendShare } from '../../src/tuner/finish';
import { calibrate, fitCalibration, lossOf, reliability, scorecard } from '../../src/tuner/metrics';
import { Rng } from '../../src/tuner/rng';
import { bestCut, moneyCurve } from '../../src/ui/Finance';

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
const logit = (p: number) => Math.log(p / (1 - p));

describe('correcting chances', () => {
  it('finds the correction that makes overconfident chances come true', () => {
    const rnd = lcg(1);
    const n = 6000;
    const y = new Float32Array(n);
    const stated = new Float64Array(n);
    const truth: number[] = [];
    for (let i = 0; i < n; i++) {
      const p = 0.05 + 0.9 * rnd();
      truth.push(p);
      y[i] = rnd() < p ? 1 : 0;
      stated[i] = sigmoid(2 * logit(p) + 1); // too sure, and leaning towards yes
    }
    const c = fitCalibration(y, stated)!;
    expect(c.a).toBeCloseTo(0.5, 1);
    expect(c.b).toBeCloseTo(-0.5, 0);
    let off = 0;
    for (let i = 0; i < n; i++) off += Math.abs(calibrate(stated[i]!, c) - truth[i]!);
    expect(off / n).toBeLessThan(0.03);
    expect(calibrate(0.3, null)).toBe(0.3);
  });

  it('says nothing on too few rows or a single answer', () => {
    expect(fitCalibration(new Float32Array(50).fill(1), new Float64Array(50).fill(0.5))).toBeNull();
    expect(fitCalibration(new Float32Array(500).fill(0), new Float64Array(500).fill(0.2))).toBeNull();
  });
});

describe('scorecard numbers', () => {
  it('a perfect order has KS and Gini of 1, and the first tenths hold every yes', () => {
    const n = 1000;
    const y = Float32Array.from({ length: n }, (_, i) => (i < 200 ? 1 : 0));
    const p = Float64Array.from({ length: n }, (_, i) => 1 - i / n);
    const card = scorecard(y, p)!;
    expect(card.ks).toBeCloseTo(1, 6);
    expect(card.gini).toBeCloseTo(1, 6);
    expect(card.deciles).toHaveLength(10);
    expect(card.deciles.map((d) => d.hits)).toEqual([100, 100, 0, 0, 0, 0, 0, 0, 0, 0]);
    expect(card.deciles.reduce((s, d) => s + d.rows, 0)).toBe(n);
    expect(card.deciles[0]!.to).toBeGreaterThan(card.deciles[0]!.from);
  });

  it('guessing has both near 0, and stated chances are set against what happened', () => {
    const rnd = lcg(3);
    const n = 4000;
    const y = Float32Array.from({ length: n }, () => (rnd() < 0.3 ? 1 : 0));
    const p = Float64Array.from({ length: n }, () => rnd());
    const card = scorecard(y, p)!;
    expect(card.ks).toBeLessThan(0.06);
    expect(Math.abs(card.gini)).toBeLessThan(0.06);
    const bins = reliability(y, p)!;
    expect(bins).toHaveLength(10);
    for (const b of bins) expect(b.rate).toBeCloseTo(0.3, 0);
    expect(bins[0]!.stated).toBeCloseTo(0.05, 1);
    expect(scorecard(y.subarray(0, 50), p.subarray(0, 50))).toBeUndefined();
  });
});

describe('the search’s measure, and a mix of two models', () => {
  it('computes RMSE and log loss, with weights', () => {
    expect(lossOf('regression', Float32Array.of(1, 3), Float64Array.of(2, 5), 1)).toBeCloseTo(Math.sqrt(2.5), 9);
    expect(lossOf('binary', Float32Array.of(1, 0), Float64Array.of(0.8, 0.4), 1)).toBeCloseTo(-(Math.log(0.8) + Math.log(0.6)) / 2, 9);
    expect(lossOf('binary', Float32Array.of(1, 0), Float64Array.of(0.8, 0.4), 1, Float32Array.of(3, 1))).toBeCloseTo(-(3 * Math.log(0.8) + Math.log(0.6)) / 4, 9);
    expect(lossOf('multiclass', Float32Array.of(2, 0), Float64Array.of(0.1, 0.2, 0.7, 0.5, 0.25, 0.25), 3)).toBeCloseTo(-(Math.log(0.7) + Math.log(0.5)) / 2, 9);
  });

  it('mixes two models that err in different ways, and keeps to one that is simply better', () => {
    const rnd = lcg(5);
    const n = 2000;
    const y = Float32Array.from({ length: n }, () => rnd() * 10);
    const a = Float64Array.from(y, (v) => v + (rnd() - 0.5) * 4);
    const b = Float64Array.from(y, (v) => v + (rnd() - 0.5) * 4);
    const mixed = blendShare('regression', 1, [{ y }], [a], [b]);
    expect(mixed.share).toBeGreaterThanOrEqual(0.4);
    expect(mixed.share).toBeLessThanOrEqual(0.6);
    expect(mixed.value).toBeLessThan(lossOf('regression', y, a, 1) * 0.8);
    const exact = Float64Array.from(y);
    expect(blendShare('regression', 1, [{ y }], [exact], [b]).share).toBe(1);
    expect(blendShare('regression', 1, [{ y }], [b], [exact]).share).toBe(0);
  });
});

describe('rows set aside for the final check', () => {
  it('takes a fifth, keeps each answer’s share, and leaves a rare answer enough rows to validate on', () => {
    const y = Float32Array.from({ length: 1000 }, (_, i) => (i < 6 ? 2 : i < 300 ? 1 : 0));
    const s = testSplit(y, 'multiclass', new Rng(1))!;
    expect(s.test.length + s.dev.length).toBe(1000);
    expect(new Set([...s.test, ...s.dev]).size).toBe(1000);
    const inTest = (c: number) => Array.from(s.test).filter((r) => y[r] === c).length;
    expect(inTest(0)).toBe(140);
    expect(inTest(1)).toBe(59);
    expect(inTest(2)).toBe(1); // 6 rows: five stay for the search
    expect(testSplit(y.subarray(0, 199), 'multiclass', new Rng(1))).toBeNull();
    const numbers = testSplit(Float32Array.from({ length: 500 }, (_, i) => i), 'regression', new Rng(1))!;
    expect(numbers.test.length).toBe(100);
  });
});

describe('has the data moved?', () => {
  const schema: Schema = { target: 'y', task: 'regression', classLabels: [], features: [{ name: 'n', kind: 'numeric' }, { name: 'c', kind: 'categorical', categories: ['a', 'b', 'c'] }] };
  const matrix = (rows: number, num: (i: number) => number, cat: (i: number) => number) => {
    const x = new Float32Array(rows * 2);
    for (let i = 0; i < rows; i++) {
      x[i * 2] = num(i);
      x[i * 2 + 1] = cat(i);
    }
    return { x, rows, cols: 2 };
  };
  it('keeps how the training rows were spread, and measures new rows against it', () => {
    const rnd = lcg(7);
    const seen = withSeen(schema, matrix(2000, () => rnd() * 100, (i) => i % 3));
    expect(seen.features[0]!.seen!.edges).toHaveLength(9);
    expect(seen.features[0]!.seen!.shares).toHaveLength(11);
    expect(seen.features[1]!.seen!.shares).toEqual([0.3335, 0.3335, 0.333, 0]);
    const same = driftOf(seen, matrix(800, () => rnd() * 100, (i) => (i + 1) % 3))!;
    expect(same.rows).toBe(800);
    for (const f of same.features) expect(f.psi).toBeLessThan(0.05);
    const moved = driftOf(seen, matrix(800, () => 60 + rnd() * 100, (i) => (i % 10 === 0 ? NaN : 0)))!;
    expect(moved.features.map((f) => f.name).sort()).toEqual(['c', 'n']);
    for (const f of moved.features) expect(f.psi).toBeGreaterThan(0.25);
    expect(driftOf(seen, matrix(20, () => 1, () => 0))).toBeNull();
    expect(driftOf(schema, matrix(800, () => 1, () => 0))).toBeNull();
  });
});

describe('comparing groups', () => {
  it('two answers: who is given the answer, who is caught, who is wrongly flagged', () => {
    const cells: string[] = [];
    const y: number[] = [];
    const p: number[] = [];
    const add = (group: string, n: number, truth: number, chance: number) => {
      for (let i = 0; i < n; i++) {
        cells.push(group);
        y.push(truth);
        p.push(chance);
      }
    };
    add('north', 20, 1, 0.9); add('north', 20, 1, 0.1); add('north', 60, 0, 0.1);
    add('south', 30, 1, 0.9); add('south', 10, 0, 0.9); add('south', 60, 0, 0.1);
    add('rare', 3, 0, 0.1);
    const s = compareGroups('region', cells, Float32Array.from(y), Float64Array.from(p), 'binary', 1, 0.5, 'yes');
    expect(s).toMatchObject({ column: 'region', rows: 203, unlisted: 3, second: 'yes' });
    expect(s.groups).toEqual([
      { group: 'north', rows: 100, given: 0.2, caught: 0.5, falseAlarms: 0, right: 0.8 },
      { group: 'south', rows: 100, given: 0.4, caught: 1, falseAlarms: 10 / 70, right: 0.9 },
    ]);
  });

  it('a number: the miss and the lean per group; a column of many numbers is cut into bands', () => {
    const n = 400;
    const cells = Array.from({ length: n }, (_, i) => String(i));
    const y = Float32Array.from({ length: n }, () => 10);
    const pred = Float64Array.from({ length: n }, (_, i) => (i < 200 ? 12 : 9));
    const s = compareGroups('age', cells, y, pred, 'regression', 1, 0.5, null);
    expect(s.groups).toHaveLength(4);
    expect(s.groups.map((g) => g.rows).reduce((a, b) => a + b, 0)).toBe(n);
    const low = s.groups.find((g) => g.group.startsWith('up to'))!;
    expect(low).toMatchObject({ mae: 2, bias: 2 });
    expect(s.groups.find((g) => g.group.startsWith('above'))).toMatchObject({ mae: 1, bias: -1 });
  });
});

describe('the cut-off by money', () => {
  it('earns most where catches outweigh false alarms', () => {
    // 100 yes rows and 900 others; lower cut-offs catch more of both.
    const tp = Array.from({ length: 99 }, (_, i) => Math.round(100 - i * 0.8));
    const fp = Array.from({ length: 99 }, (_, i) => Math.round(900 * (1 - i / 98) ** 3));
    const cut = { pos: 100, neg: 900, tp, fp };
    const dear = moneyCurve(cut, 100, 1, 0);
    expect(bestCut(dear)).toBeLessThan(0.2); // a catch is worth far more than an alarm costs
    const cheap = moneyCurve(cut, 1, 100, 0);
    expect(bestCut(cheap)).toBeGreaterThan(0.9);
    expect(dear[0]).toBe(100 * 100 - 900);
  });
});

describe('columns that give the answer away', () => {
  const tableOf = (headers: string[], rows: string[][]): Table => ({ headers, columns: headers.map((_, c) => rows.map((r) => r[c]!)), rows: rows.length });
  const warned = (t: Table, target: string) => {
    const col = t.columns[t.headers.indexOf(target)]!;
    return dataWarnings(t, detectColumns(t), target, detectTask(col)).filter((w) => w.kind === 'leak').map((w) => w.column);
  };
  it('a number that splits the answers cleanly is flagged, an honest one is not', () => {
    const rnd = lcg(11);
    const rows = Array.from({ length: 600 }, () => {
      const bad = rnd() < 0.3;
      return [bad ? 'yes' : 'no', (bad ? 200 + rnd() * 100 : rnd() * 150).toFixed(2), (rnd() * 100 + (bad ? 10 : 0)).toFixed(2)];
    });
    expect(warned(tableOf(['default', 'days overdue', 'income'], rows), 'default')).toEqual(['days overdue']);
  });

  it('a column is not blamed for an answer that is nearly always the same', () => {
    const rnd = lcg(12);
    const rows = Array.from({ length: 1000 }, (_, i) => [i % 200 === 0 ? 'yes' : 'no', ['a', 'b', 'c'][Math.floor(rnd() * 3)]!]);
    expect(warned(tableOf(['fraud', 'branch'], rows), 'fraud')).toEqual([]);
  });

  it('a text column that fixes a number is flagged', () => {
    const rnd = lcg(13);
    const rows = Array.from({ length: 300 }, () => {
      const band = Math.floor(rnd() * 4);
      return [String(1000 * (band + 1) + rnd()), ['bronze', 'silver', 'gold', 'top'][band]!, ['x', 'y'][Math.floor(rnd() * 2)]!];
    });
    expect(warned(tableOf(['limit', 'tier', 'other'], rows), 'limit')).toEqual(['tier']);
  });
});

describe('histories on the calendar', () => {
  const t: Table = {
    headers: ['day', 'promo', 'sales'],
    columns: [
      ['2024-01-01', '2024-01-02', '2024-01-04', '2024-01-05', '2024-01-06', '2024-01-07', 'x'],
      ['no', 'yes', 'no', 'no', 'yes', 'yes', 'no'],
      ['10', '11', '13', '14', '', '', '5'],
    ],
    rows: 7,
  };
  it('a missing date becomes a step holding the value before it; rows after the end are the future', () => {
    const raw = readSeries(t, 'sales', { date: 'day', series: null, order: 'ymd' });
    expect(raw).toMatchObject({ dropped: 1, future: 2 });
    const g = onGrid(raw.series, { unit: 'day', n: 1 })!;
    expect(g.filled).toBe(1);
    expect(g.series[0]).toMatchObject({ y: [10, 11, 11, 13, 14], real: [true, true, false, true, true], rows: [0, 1, 1, 2, 3] });
    // The future rows are found by their date, for columns known in advance.
    expect(raw.series[0]!.byDay.get(Date.UTC(2024, 0, 6) / 86_400_000)).toBe(4);
    // Weekly data with a date off the week's day does not fit the calendar.
    expect(onGrid(raw.series, { unit: 'day', n: 7 })).toBeNull();
  });

  it('gives a model to every near look-ahead and thins out the far ones', () => {
    expect(stepsFor(5, 8)).toEqual([1, 2, 3, 4, 5]);
    expect(stepsFor(1, 8)).toEqual([1]);
    const far = stepsFor(90, 8);
    expect(far).toHaveLength(8);
    expect(far[0]).toBe(1);
    expect(far[far.length - 1]).toBe(90);
    expect(stepsFor(30, 4)).toEqual([1, 5, 10, 30]);
  });
});

describe('what a forecast may learn from', () => {
  it('leaves out rows whose value came after the forecast had to be made', async () => {
    const { rowsKnownBefore } = await import('../../src/data/forecast');
    // One series, a look-ahead of 3: the row for day d is forecast on day d - 3.
    const moments = Array.from({ length: 20 }, (_, i) => ({ series: 0, p: i + 3, day: 100 + i, base: 0, origin: 97 + i }));
    // Forecasting from day 110 on: its first forecast is made on day 107, so days 108 and 109 were not known yet.
    expect(Array.from(rowsKnownBefore(moments, 110), (r) => moments[r]!.day)).toEqual([100, 101, 102, 103, 104, 105, 106, 107]);
    expect(rowsKnownBefore(moments, 100)).toHaveLength(0);
  });

  it('keeps a monthly history on its own day of the month', async () => {
    const { addSteps, stepOf } = await import('../../src/data/forecast');
    const day = (y: number, m: number, d: number) => Date.UTC(y, m - 1, d) / 86_400_000;
    const iso = (d: number) => new Date(d * 86_400_000).toISOString().slice(0, 10);
    const on28 = stepOf([{ days: [day(2020, 11, 28), day(2020, 12, 28), day(2021, 1, 28), day(2021, 2, 28)] }]);
    expect(on28).toEqual({ unit: 'month', n: 1, dom: 28 });
    // The history ends on February's last day, and still the next dates are the 28th.
    expect([1, 2, 3].map((k) => iso(addSteps(day(2021, 2, 28), k, on28)))).toEqual(['2021-03-28', '2021-04-28', '2021-05-28']);
    const ends = stepOf([{ days: [day(2020, 11, 30), day(2020, 12, 31), day(2021, 1, 31), day(2021, 2, 28)] }]);
    expect(ends).toEqual({ unit: 'month', n: 1, dom: 31 });
    expect([1, 2].map((k) => iso(addSteps(day(2021, 2, 28), k, ends)))).toEqual(['2021-03-31', '2021-04-30']);
    const on30 = stepOf([{ days: [day(2020, 9, 30), day(2020, 10, 30), day(2020, 11, 30)] }]);
    expect(on30.unit === 'month' && on30.dom).toBe(30);
    expect([1, 3, 4].map((k) => iso(addSteps(day(2020, 11, 30), k, on30)))).toEqual(['2020-12-30', '2021-02-28', '2021-03-30']);
    // A file of an older version does not say: a date at a month's end stays at month ends.
    expect(iso(addSteps(day(2021, 2, 28), 1, { unit: 'month', n: 1 }))).toBe('2021-03-31');
  });
});
