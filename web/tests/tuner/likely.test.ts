import { describe, expect, it } from 'vitest';
import { LIKELY_MIN_ROWS, conformalCut, isLikelyRange, likelyAt, likelyRange } from '../../src/tuner/likely';
import { Rng } from '../../src/tuner/rng';

/** Rows where the miss is `noise` × (fixed part + share of the answer). */
function rows(n: number, seed: number, fixed: number, share: number) {
  const rng = new Rng(seed);
  const y: number[] = [];
  const pred: number[] = [];
  for (let i = 0; i < n; i++) {
    const p = 1000 + rng.next() * 99_000;
    pred.push(p);
    y.push(p + rng.normal() * (fixed + share * p));
  }
  return { y, pred };
}

const covered = (r: NonNullable<ReturnType<typeof likelyRange>>, y: number[], pred: number[]) =>
  y.filter((v, i) => {
    const [lo, hi] = likelyAt(r, pred[i]!);
    return v >= lo && v <= hi;
  }).length / y.length;

describe('conformalCut', () => {
  it('takes the ceil((n + 1) * 0.8)-th smallest score', () => {
    const scores = Array.from({ length: 20 }, (_, i) => 20 - i);
    expect(conformalCut(scores)).toBe(17);
    expect(conformalCut(Array.from({ length: 100 }, (_, i) => i + 1))).toBe(81);
  });
  it('gives nothing when there are too few to reach the share', () => {
    expect(conformalCut([1, 2, 3])).toBeNull();
    expect(conformalCut([])).toBeNull();
  });
});

describe('likelyRange', () => {
  it('gives nothing on too few rows', () => {
    const { y, pred } = rows(LIKELY_MIN_ROWS - 1, 1, 100, 0);
    expect(likelyRange(y, pred)).toBeNull();
    expect(likelyRange(rows(LIKELY_MIN_ROWS, 1, 100, 0).y, rows(LIKELY_MIN_ROWS, 1, 100, 0).pred)).not.toBeNull();
  });
  it('gives nothing for answers that are not numbers', () => {
    const { y, pred } = rows(50, 1, 100, 0);
    pred[3] = NaN;
    expect(likelyRange(y, pred)).toBeNull();
  });
  it('keeps a fixed width when misses do not grow with the answer', () => {
    const { y, pred } = rows(400, 2, 2000, 0);
    const r = likelyRange(y, pred)!;
    expect(r).toMatchObject({ cover: 0.8, rows: 400, times: 0 });
    // 1.28 standard deviations either side hold 80% of a normal spread.
    expect(r.plus).toBeGreaterThan(2000 * 1.1);
    expect(r.plus).toBeLessThan(2000 * 1.5);
  });
  it('scales with the answer when misses grow with it, and is narrower for small answers', () => {
    const { y, pred } = rows(400, 3, 0, 0.1);
    const r = likelyRange(y, pred)!;
    expect(r.times).toBeGreaterThan(0.1);
    expect(r.times).toBeLessThan(0.16);
    const [lo, hi] = likelyAt(r, 2000);
    const [lo2, hi2] = likelyAt(r, 90_000);
    expect(hi - lo).toBeLessThan((hi2 - lo2) / 10);
  });
  it('holds about 8 in 10 new rows like the ones measured on', () => {
    for (const [fixed, share] of [[2000, 0], [0, 0.1], [500, 0.05]] as const) {
      const fit = rows(300, 4, fixed, share);
      const r = likelyRange(fit.y, fit.pred)!;
      const fresh = rows(20_000, 5, fixed, share);
      const c = covered(r, fresh.y, fresh.pred);
      expect(c).toBeGreaterThan(0.75);
      expect(c).toBeLessThan(0.87);
    }
  });
  it('holds at least 8 in 10 of the rows it was measured on', () => {
    const { y, pred } = rows(57, 6, 300, 0.02);
    expect(covered(likelyRange(y, pred)!, y, pred)).toBeGreaterThanOrEqual(0.8);
  });
  it('never goes under the floor', () => {
    const y = Array.from({ length: 40 }, (_, i) => i);
    const pred = y.map((v, i) => v + (i % 2 ? 5 : -5));
    const r = likelyRange(y, pred, 0)!;
    expect(r.floor).toBe(0);
    expect(likelyAt(r, 1)[0]).toBe(0);
    expect(likelyAt(r, -20)).toEqual([0, 0]);
    expect(likelyAt({ ...r, floor: undefined } as typeof r, 1)[0]).toBeLessThan(0);
  });
});

describe('likelyAt', () => {
  it('is the answer ± the larger of the two widths', () => {
    const r = { cover: 0.8, plus: 10, times: 0.1, rows: 50 };
    expect(likelyAt(r, 50)).toEqual([40, 60]);
    expect(likelyAt(r, 1000)).toEqual([900, 1100]);
    expect(likelyAt(r, -1000)).toEqual([-1100, -900]);
  });
});

describe('isLikelyRange', () => {
  it('accepts a range and turns down broken ones', () => {
    const ok = { cover: 0.8, plus: 10, times: 0, rows: 50 };
    expect(isLikelyRange(ok)).toBe(true);
    expect(isLikelyRange({ ...ok, floor: 0 })).toBe(true);
    for (const bad of [null, 3, [], { ...ok, cover: 1 }, { ...ok, plus: -1 }, { ...ok, times: 'x' }, { ...ok, rows: 0 }, { ...ok, floor: null }, { ...ok, plus: Infinity }]) {
      expect(isLikelyRange(bad)).toBe(false);
    }
  });
});
