// Finer cut-offs, corrections per category, a share per category in a mix, the latest rows set
// aside, missing dates counted as zero, and public holidays worked out from the calendar.
import { describe, expect, it } from 'vitest';
import type { Table } from '../../src/data/csv';
import { onGrid, readSeries } from '../../src/data/forecast';
import { HOLIDAY_COUNTRIES, daysToHoliday, easter, isHoliday } from '../../src/data/holidays';
import { timeTestSplit } from '../../src/data/split';
import { mixEach } from '../../src/model/open';
import { sharesEach } from '../../src/tuner/finish';
import { CUT_POINTS, correct, cutCurve, cutIndex, cutText, snapCut, tableAt } from '../../src/tuner/metrics';

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}
const day = (y: number, m: number, d: number) => Date.UTC(y, m - 1, d) / 86_400_000;

describe('cut-offs under 1%', () => {
  it('offers tenths of a percent at both ends and whole percents between', () => {
    expect(CUT_POINTS).toHaveLength(9 + 99 + 9);
    expect(CUT_POINTS[0]).toBeCloseTo(0.001, 12);
    expect(CUT_POINTS[CUT_POINTS.length - 1]).toBeCloseTo(0.999, 12);
    for (let i = 1; i < CUT_POINTS.length; i++) expect(CUT_POINTS[i]!).toBeGreaterThan(CUT_POINTS[i - 1]!);
    expect(snapCut(0.0034)).toBeCloseTo(0.003, 12);
    expect(snapCut(0.254)).toBeCloseTo(0.25, 12);
    expect(snapCut(0.9999)).toBeCloseTo(0.999, 12);
    expect(snapCut(0)).toBeCloseTo(0.001, 12);
    expect(cutText(0.003)).toBe('0.3%');
    expect(cutText(0.25)).toBe('25%');
  });

  it('counts a rare answer at a cut-off of 0.3% exactly', () => {
    // Fraud at about 0.4%: chances mostly well under 1%.
    const rnd = lcg(3);
    const y = new Float32Array(20_000);
    const p = new Float64Array(20_000);
    for (let i = 0; i < y.length; i++) {
      p[i] = 0.0005 + rnd() * rnd() * 0.012;
      y[i] = rnd() < p[i]! ? 1 : 0;
    }
    const cut = cutCurve([{ y, pred: p }]);
    expect(cut.at).toEqual(CUT_POINTS);
    for (const t of [0.001, 0.003, 0.007, 0.01, 0.5]) {
      let tp = 0, fp = 0, fn = 0, tn = 0;
      for (let i = 0; i < y.length; i++) {
        if (p[i]! >= t) (y[i] === 1 ? tp++ : fp++);
        else (y[i] === 1 ? fn++ : tn++);
      }
      expect(tableAt(cut, t)).toEqual([[tn, fp], [fn, tp]]);
    }
    // Between 0.1% and 1% the cut-off changes who is flagged; with whole percents only it could not.
    expect(tableAt(cut, 0.003)[0]![1]).toBeGreaterThan(tableAt(cut, 0.007)[0]![1]!);
  });

  it('reads a curve kept by an older version, which had whole percents only', () => {
    const old = { pos: 2, neg: 2, tp: Array.from({ length: 99 }, (_, i) => (i < 50 ? 2 : 1)), fp: Array.from({ length: 99 }, (_, i) => (i < 30 ? 2 : 0)) };
    expect(tableAt(old, 0.2)).toEqual([[0, 2], [0, 2]]);
    expect(tableAt(old, 0.6)).toEqual([[2, 0], [1, 1]]);
    // A cut-off finer than it holds falls on its nearest point.
    expect(tableAt(old, 0.004)).toEqual(tableAt(old, 0.01));
    expect(cutIndex([0.01, 0.02, 0.03], 0.021)).toBe(1);
  });
});

describe('correcting the chances of several categories', () => {
  it('corrects each category and makes a row add up to 1 again', () => {
    const raw = Float64Array.from([0.7, 0.2, 0.1, 0.2, 0.2, 0.6]);
    // Category 0 is overstated (pulled to the middle), the others are left alone.
    const out = correct(raw, 'multiclass', 3, [{ a: 0.5, b: 0 }, null, null]);
    for (let r = 0; r < 2; r++) expect(out[r * 3]! + out[r * 3 + 1]! + out[r * 3 + 2]!).toBeCloseTo(1, 12);
    expect(out[0]!).toBeLessThan(0.7);
    expect(out[0]!).toBeGreaterThan(0.5);
    // The untouched categories keep their order.
    expect(out[1]!).toBeGreaterThan(out[2]!);
    expect(Array.from(raw)).toEqual([0.7, 0.2, 0.1, 0.2, 0.2, 0.6]);
  });

  it('corrects labels one by one without touching the others, and leaves numbers alone', () => {
    const raw = Float64Array.from([0.9, 0.9, 0.1, 0.1]);
    const out = correct(raw, 'multilabel', 2, [{ a: 0.5, b: 0 }, null]);
    expect(out[0]!).toBeCloseTo(0.75, 6);
    expect(out[1]).toBe(0.9);
    expect(out[2]!).toBeCloseTo(0.25, 6);
    expect(out[3]).toBe(0.1);
    expect(correct(raw, 'regression', 1, { a: 2, b: 1 })).toBe(raw);
    expect(correct(raw, 'binary', 1, null)).toBe(raw);
    expect(correct(Float64Array.from([0.9]), 'binary', 1, { a: 0.5, b: 0 })[0]!).toBeCloseTo(0.75, 6);
  });
});

describe('a share of its own per category in a mix', () => {
  it('mixes output by output, for answers and for reasons', () => {
    const a = Float64Array.from([1, 0, 0, 1]);
    const b = Float64Array.from([0, 1, 1, 0]);
    expect(Array.from(mixEach(a, b, [1, 0]))).toEqual([1, 1, 0, 0]);
    // Reasons lie in blocks of columns + 1 per output.
    expect(Array.from(mixEach(a, b, [1, 0], 2))).toEqual([1, 0, 1, 0]);
    const sum = mixEach(Float64Array.from([0.8, 0.4]), Float64Array.from([0.2, 0.2]), [1, 1], 1, true);
    expect(sum[0]! + sum[1]!).toBeCloseTo(1, 12);
    expect(sum[0]!).toBeCloseTo(2 / 3, 12);
  });

  it('gives each label the library that is better at it, and stays with one share when nothing is gained', () => {
    const rnd = lcg(9);
    const n = 400;
    const y0 = new Float32Array(n);
    const y1 = new Float32Array(n);
    // Library A knows label 0 and guesses label 1; library B the other way round.
    const a0 = new Float64Array(n), a1 = new Float64Array(n), b0 = new Float64Array(n), b1 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      y0[i] = rnd() < 0.5 ? 1 : 0;
      y1[i] = rnd() < 0.5 ? 1 : 0;
      a0[i] = y0[i] ? 0.9 : 0.1;
      b0[i] = 0.2 + rnd() * 0.6;
      a1[i] = 0.2 + rnd() * 0.6;
      b1[i] = y1[i] ? 0.9 : 0.1;
    }
    const targets = [{ y: y0, label: 0 }, { y: y1, label: 1 }];
    const got = sharesEach('multilabel', 2, targets, [a0, a1], [b0, b1], 0.5, 0.45)!;
    expect(got.shares).toEqual([1, 0]);
    expect(got.value).toBeLessThan(0.2);
    // Both libraries alike: no share per label.
    expect(sharesEach('multilabel', 2, targets, [a0, b1], [a0, b1], 0.5, 0.105)).toBeNull();
    expect(sharesEach('binary', 1, [{ y: y0 }], [a0], [b0], 0.5, 1)).toBeNull();
  });
});

describe('setting the latest rows aside', () => {
  it('takes the latest fifth by date, validates on the latest of the rest, and leaves undated rows to learn from', () => {
    const rnd = lcg(4);
    // 1000 rows over 250 days in no order; every 50th has no date.
    const days = Float64Array.from({ length: 1000 }, (_, i) => (i % 50 === 7 ? NaN : 19_000 + Math.floor(rnd() * 250)));
    const s = timeTestSplit(days)!;
    const dated = Array.from(days).filter((d) => Number.isFinite(d)).length;
    expect(s.test.length + s.dev.length).toBe(1000);
    expect(s.test.length / dated).toBeGreaterThan(0.17);
    expect(s.test.length / dated).toBeLessThan(0.21);
    for (const i of s.test) expect(days[i]!).toBeGreaterThanOrEqual(s.from);
    const train = Array.from(s.fold.train, (i) => s.dev[i]!);
    const valid = Array.from(s.fold.valid, (i) => s.dev[i]!);
    expect(train.length + valid.length).toBe(s.dev.length);
    const lastTrain = Math.max(...train.map((i) => days[i]!).filter((d) => Number.isFinite(d)));
    const firstValid = Math.min(...valid.map((i) => days[i]!));
    const lastValid = Math.max(...valid.map((i) => days[i]!));
    // Strictly in time order: learn, then validate, then the final check; a date is never split.
    expect(lastTrain).toBeLessThan(firstValid);
    expect(lastValid).toBeLessThan(s.from);
    expect(train.filter((i) => Number.isNaN(days[i]!)).length).toBe(20);
  });

  it('says no with too few dated rows or a single date', () => {
    expect(timeTestSplit(Float64Array.from({ length: 150 }, (_, i) => i))).toBeNull();
    expect(timeTestSplit(new Float64Array(500).fill(19_000))).toBeNull();
    expect(timeTestSplit(Float64Array.from({ length: 500 }, (_, i) => (i < 100 ? i : NaN)))).toBeNull();
  });
});

describe('a missing date that means nothing happened', () => {
  const t: Table = {
    headers: ['day', 'sales'],
    columns: [['2024-01-01', '2024-01-02', '2024-01-05', '2024-01-06'], ['10', '11', '13', '14']],
    rows: 4,
  };
  it('counts as 0 when asked, and takes the value before it otherwise', () => {
    const raw = readSeries(t, 'sales', { date: 'day', series: null, order: 'ymd' });
    const zero = onGrid(raw.series, { unit: 'day', n: 1 }, true)!;
    expect(zero.filled).toBe(2);
    // A zero happened, so it is learned from; a repeated value is not.
    expect(zero.series[0]).toMatchObject({ y: [10, 11, 0, 0, 13, 14], real: [true, true, true, true, true, true] });
    expect(onGrid(raw.series, { unit: 'day', n: 1 })!.series[0]!.real).toEqual([true, true, false, false, true, true]);
    expect(onGrid(raw.series, { unit: 'day', n: 1 })!.series[0]!.y).toEqual([10, 11, 11, 11, 13, 14]);
  });

  it('lays out a history that is mostly empty days, which carrying a value forward would refuse', () => {
    // A sale every tenth day for a year.
    const days = Array.from({ length: 36 }, (_, i) => new Date(Date.UTC(2023, 0, 1) + i * 10 * 86_400_000).toISOString().slice(0, 10));
    const sparse: Table = { headers: ['day', 'sales'], columns: [days, days.map((_, i) => String(5 + i))], rows: 36 };
    const raw = readSeries(sparse, 'sales', { date: 'day', series: null, order: 'ymd' });
    expect(onGrid(raw.series, { unit: 'day', n: 1 })).toBeNull();
    const zero = onGrid(raw.series, { unit: 'day', n: 1 }, true)!;
    expect(zero.series[0]!.y).toHaveLength(351);
    expect(zero.filled).toBe(315);
    expect(zero.series[0]!.y.filter((v) => v === 0)).toHaveLength(315);
  });
});

describe('public holidays from the calendar', () => {
  it('finds Easter', () => {
    expect(easter(2024)).toBe(day(2024, 3, 31));
    expect(easter(2025)).toBe(day(2025, 4, 20));
    expect(easter(2019)).toBe(day(2019, 4, 21));
    expect(easter(2038)).toBe(day(2038, 4, 25));
  });

  it('knows the holidays of the United States, with the day off for one on a weekend', () => {
    const us = (y: number, m: number, d: number) => isHoliday('US', day(y, m, d));
    // 2024: New Year, King, Presidents, Memorial, Juneteenth, Independence, Labor, Columbus, Veterans, Thanksgiving, Christmas.
    for (const [m, d] of [[1, 1], [1, 15], [2, 19], [5, 27], [6, 19], [7, 4], [9, 2], [10, 14], [11, 11], [11, 28], [12, 25]] as const) expect(us(2024, m, d)).toBe(true);
    let count = 0;
    for (let d = day(2024, 1, 1); d <= day(2024, 12, 31); d++) if (isHoliday('US', d)) count++;
    expect(count).toBe(11);
    // 4 July 2026 is a Saturday: Friday the 3rd is the day off. New Year 2022 fell on a Saturday: the day off was 31 December 2021.
    expect(us(2026, 7, 3)).toBe(true);
    expect(us(2021, 12, 31)).toBe(true);
    expect(us(2020, 6, 19)).toBe(false);
    expect(us(2024, 7, 5)).toBe(false);
  });

  it('knows the others', () => {
    // England and Wales 2024: Good Friday, Easter Monday, the May and August Mondays, Christmas and Boxing Day.
    for (const [m, d] of [[1, 1], [3, 29], [4, 1], [5, 6], [5, 27], [8, 26], [12, 25], [12, 26]] as const) expect(isHoliday('GB', day(2024, m, d))).toBe(true);
    // Christmas 2021 on a Saturday: Monday and Tuesday were given.
    expect(isHoliday('GB', day(2021, 12, 27))).toBe(true);
    expect(isHoliday('GB', day(2021, 12, 28))).toBe(true);
    // Germany: Ascension and Whit Monday 2024, Unity Day.
    for (const [m, d] of [[5, 9], [5, 20], [10, 3], [5, 1]] as const) expect(isHoliday('DE', day(2024, m, d))).toBe(true);
    for (const [m, d] of [[7, 14], [8, 15], [11, 1], [5, 8]] as const) expect(isHoliday('FR', day(2024, m, d))).toBe(true);
    // Canada: Victoria Day is the Monday before 25 May; Thanksgiving the second Monday of October.
    expect(isHoliday('CA', day(2024, 5, 20))).toBe(true);
    expect(isHoliday('CA', day(2026, 5, 18))).toBe(true);
    expect(isHoliday('CA', day(2024, 10, 14))).toBe(true);
    // Christmas on a Sunday (2022): Monday and Tuesday are given; on a Saturday (2021): Monday and Tuesday too.
    for (const c of ['CA', 'AU', 'GB']) {
      expect(isHoliday(c, day(2022, 12, 26))).toBe(true);
      expect(isHoliday(c, day(2022, 12, 27))).toBe(true);
      expect(isHoliday(c, day(2021, 12, 27))).toBe(true);
      expect(isHoliday(c, day(2021, 12, 28))).toBe(true);
      expect(isHoliday(c, day(2022, 12, 28))).toBe(false);
    }
    // The United Kingdom moved a May holiday in 2020 and in 2022.
    expect(isHoliday('GB', day(2020, 5, 8))).toBe(true);
    expect(isHoliday('GB', day(2020, 5, 4))).toBe(false);
    expect(isHoliday('GB', day(2022, 6, 2))).toBe(true);
    expect(isHoliday('GB', day(2022, 6, 3))).toBe(true);
    expect(isHoliday('GB', day(2022, 5, 30))).toBe(false);
    for (const [m, d] of [[1, 26], [4, 25], [3, 29]] as const) expect(isHoliday('AU', day(2024, m, d))).toBe(true);
    for (const [m, d] of [[1, 26], [8, 15], [10, 2]] as const) expect(isHoliday('IN', day(2024, m, d))).toBe(true);
    expect(isHoliday('IN', day(2024, 12, 25))).toBe(false);
    expect(isHoliday('ZZ', day(2024, 1, 1))).toBe(false);
    expect(Object.keys(HOLIDAY_COUNTRIES)).toEqual(['US', 'GB', 'DE', 'FR', 'CA', 'AU', 'IN']);
  });

  it('counts the days to the next one', () => {
    expect(daysToHoliday('US', day(2024, 7, 4))).toBe(0);
    expect(daysToHoliday('US', day(2024, 7, 1))).toBe(3);
    expect(daysToHoliday('US', day(2024, 3, 1))).toBe(30);
    expect(daysToHoliday('US', day(2024, 12, 30))).toBe(2);
  });
});
