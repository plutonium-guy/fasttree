import { describe, expect, it } from 'vitest';
import { DOMINANT_SHARE, ID_UNIQUE_SHARE, nearPerfect, tooGoodCheck, type TooGoodInput } from '../../src/ui/tooGood';

const base = (over: Partial<TooGoodInput>): TooGoodInput => ({
  scores: { accuracy: 0.8 },
  importance: [{ name: 'a', gain: 50 }, { name: 'b', gain: 50 }],
  rows: 500,
  columns: [{ name: 'a', distinct: 20, numeric: true }, { name: 'b', distinct: 30, numeric: true }],
  ...over,
});

describe('tooGoodCheck', () => {
  it('stays quiet on Iris: near perfect, weight spread over the petal columns', () => {
    const iris = base({
      scores: { accuracy: 1, auc: 1 },
      rows: 150,
      importance: [
        { name: 'PetalLengthCm', gain: 52 }, { name: 'PetalWidthCm', gain: 38 },
        { name: 'SepalLengthCm', gain: 6 }, { name: 'SepalWidthCm', gain: 4 },
      ],
      columns: ['PetalLengthCm', 'PetalWidthCm', 'SepalLengthCm', 'SepalWidthCm'].map((name) => ({ name, distinct: 40, numeric: true })),
    });
    expect(tooGoodCheck(iris)).toBeNull();
  });

  it('flags a near-perfect result resting on one column', () => {
    const r = tooGoodCheck(base({ scores: { auc: 0.999, accuracy: 0.99 }, importance: [{ name: 'a', gain: 92 }, { name: 'b', gain: 8 }] }));
    expect(r).toMatchObject({ column: 'a', why: 'leak' });
    expect(r!.share).toBeCloseTo(0.92);
  });

  it('needs both: one dominant column on a modest score is normal', () => {
    expect(tooGoodCheck(base({ scores: { auc: 0.8 }, importance: [{ name: 'a', gain: 95 }, { name: 'b', gain: 5 }] }))).toBeNull();
  });

  it('judges regression by R squared and accuracy only without AUC', () => {
    expect(tooGoodCheck(base({ scores: { r2: 0.999 }, importance: [{ name: 'a', gain: 90 }, { name: 'b', gain: 10 }] }))?.column).toBe('a');
    expect(nearPerfect({ auc: 0.9, accuracy: 1 })).toBe(false);
    expect(nearPerfect({ accuracy: 0.995 })).toBe(true);
    expect(nearPerfect({})).toBe(false);
  });

  it('sits just under the dominance threshold quietly', () => {
    const gain = DOMINANT_SHARE * 100 - 1;
    expect(tooGoodCheck(base({ scores: { r2: 1 }, importance: [{ name: 'a', gain }, { name: 'b', gain: 100 - gain }] }))).toBeNull();
  });

  it('flags a top column that looks like an ID, even when the score is modest', () => {
    const r = tooGoodCheck(base({
      importance: [{ name: 'customer', gain: 45 }, { name: 'b', gain: 55 - 10 }, { name: 'c', gain: 10 }],
      columns: [{ name: 'customer', distinct: Math.ceil(ID_UNIQUE_SHARE * 500), numeric: false }, { name: 'b', distinct: 30, numeric: true }],
    }));
    expect(r).toMatchObject({ column: 'customer', why: 'id' });
  });

  it('does not call a continuous number an ID, but does a number named like one', () => {
    const imp = [{ name: 'price', gain: 80 }, { name: 'b', gain: 20 }];
    expect(tooGoodCheck(base({ importance: imp, columns: [{ name: 'price', distinct: 500, numeric: true }] }))).toBeNull();
    const id = tooGoodCheck(base({ importance: [{ name: 'row_id', gain: 80 }, { name: 'b', gain: 20 }], columns: [{ name: 'row_id', distinct: 500, numeric: true }] }));
    expect(id).toMatchObject({ column: 'row_id', why: 'id' });
  });

  it('ignores an ID with little weight, a small file, and a lone column', () => {
    const cols = [{ name: 'k', distinct: 500, numeric: false }];
    expect(tooGoodCheck(base({ importance: [{ name: 'k', gain: 10 }, { name: 'b', gain: 90 }], columns: cols }))).toBeNull();
    expect(tooGoodCheck(base({ rows: 10, importance: [{ name: 'k', gain: 90 }, { name: 'b', gain: 10 }], columns: [{ name: 'k', distinct: 10, numeric: false }] }))).toBeNull();
    expect(tooGoodCheck(base({ scores: { r2: 1 }, importance: [{ name: 'a', gain: 10 }] }))).toBeNull();
    expect(tooGoodCheck(base({ scores: { r2: 1 }, importance: [{ name: 'a', gain: 0 }, { name: 'b', gain: 0 }] }))).toBeNull();
  });

  it('trusts the check before training for the column the model leans on most', () => {
    const imp = [{ name: 'paid', gain: 52 }, { name: 'size', gain: 48 }];
    expect(tooGoodCheck(base({ scores: { r2: 0.999 }, importance: imp }))).toBeNull();
    expect(tooGoodCheck(base({ scores: { r2: 0.999 }, importance: imp, flagged: ['paid'] }))?.column).toBe('paid');
    expect(tooGoodCheck(base({ scores: { r2: 0.9 }, importance: imp, flagged: ['paid'] }))).toBeNull();
  });
});
