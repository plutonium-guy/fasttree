import { describe, expect, it } from 'vitest';
import { DataError } from '../../src/data/encode';
import { describeSplitError, makeSplits } from '../../src/data/split';
import { Rng } from '../../src/tuner/rng';

const cls = (n: number, k: number) => Float32Array.from({ length: n }, (_, i) => i % k);
const reg = (n: number) => Float32Array.from({ length: n }, (_, i) => i * 0.5);

describe('makeSplits', () => {
  it('1999 rows -> 5 folds partitioning all rows', () => {
    const folds = makeSplits(reg(1999), 'regression', new Rng(1));
    expect(folds).toHaveLength(5);
    const seen = new Int32Array(1999);
    for (const f of folds) {
      for (const i of f.valid) seen[i]!++;
      expect(f.train.length + f.valid.length).toBe(1999);
      const v = new Set(f.valid);
      for (const i of f.train) expect(v.has(i)).toBe(false);
    }
    expect(seen.every((c) => c === 1)).toBe(true);
  });
  it('2000 rows -> one fold with 400 valid, sorted', () => {
    const folds = makeSplits(cls(2000, 2), 'binary', new Rng(1));
    expect(folds).toHaveLength(1);
    expect(folds[0]!.valid.length).toBe(400);
    expect(folds[0]!.train.length).toBe(1600);
    for (const a of [folds[0]!.valid, folds[0]!.train]) {
      for (let i = 1; i < a.length; i++) expect(a[i]!).toBeGreaterThan(a[i - 1]!);
    }
    const y = cls(2000, 2);
    let ones = 0;
    for (const i of folds[0]!.valid) ones += y[i]!;
    expect(ones).toBe(200);
  });
  it('regression hold-out is round(0.2 n)', () => {
    expect(makeSplits(reg(2503), 'regression', new Rng(1))[0]!.valid.length).toBe(501);
  });
  it('stratifies folds within one row of proportional', () => {
    const n = 1000;
    const y = Float32Array.from({ length: n }, (_, i) => (i % 10 < 7 ? 0 : i % 10 < 9 ? 1 : 2));
    const counts = [0, 0, 0];
    for (const v of y) counts[v]!++;
    for (const f of makeSplits(y, 'multiclass', new Rng(3))) {
      const c = [0, 0, 0];
      for (const i of f.valid) c[y[i]!]!++;
      for (let k = 0; k < 3; k++) expect(Math.abs(c[k]! - counts[k]! / 5)).toBeLessThanOrEqual(1);
    }
  });
  it('seed determinism', () => {
    const y = cls(500, 3);
    const a = makeSplits(y, 'multiclass', new Rng(5));
    const b = makeSplits(y, 'multiclass', new Rng(5));
    const c = makeSplits(y, 'multiclass', new Rng(6));
    expect(Array.from(a[0]!.valid)).toEqual(Array.from(b[0]!.valid));
    expect(Array.from(a[0]!.valid)).not.toEqual(Array.from(c[0]!.valid));
  });
  it('rare class in hold-out throws with index and count', () => {
    const y = cls(2000, 2);
    y[0] = 1; y[1] = 1;
    const y2 = Float32Array.from(y, (v, i) => (i === 5 ? 2 : v));
    let err: unknown;
    try { makeSplits(y2, 'multiclass', new Rng(1)); } catch (e) { err = e; }
    expect(err).toBeInstanceOf(DataError);
    const e = err as DataError;
    expect(e.classIndex).toBe(2);
    expect(e.rowCount).toBe(1);
    expect(e.message).toContain('Class 2');
    expect(e.message).toContain('1 row');
  });
  it('regression with fewer than 5 rows is refused in plain words', () => {
    for (const n of [0, 1, 4]) {
      let err: unknown;
      try { makeSplits(reg(n), 'regression', new Rng(1)); } catch (e) { err = e; }
      expect(err, String(n)).toBeInstanceOf(DataError);
      expect((err as DataError).message).toMatch(/at least 5/);
      expect((err as DataError).message).toContain(`only ${n} row`);
      expect((err as DataError).classIndex).toBeUndefined();
    }
    const folds = makeSplits(reg(5), 'regression', new Rng(1));
    for (const f of folds) {
      expect(f.train.length).toBeGreaterThan(0);
      expect(f.valid.length).toBeGreaterThan(0);
    }
  });
  it('classification with no rows is refused in plain words', () => {
    expect(() => makeSplits(new Float32Array(0), 'binary', new Rng(1))).toThrow(/at least 5/);
  });
  it('one million binary labels split without overflowing the stack', () => {
    // 900,000 rows in class 0: its 180,000 validation rows are more than a spread call takes.
    const n = 1_000_000;
    const y = Float32Array.from({ length: n }, (_, i) => (i % 10 === 0 ? 1 : 0));
    const folds = makeSplits(y, 'binary', new Rng(1));
    expect(folds).toHaveLength(1);
    expect(folds[0]!.valid.length).toBe(200_000);
    expect(folds[0]!.train.length).toBe(800_000);
  }, 30_000);
  it('class with 4 rows at 500 rows throws for 5-fold', () => {
    const y = new Float32Array(500);
    for (let i = 0; i < 4; i++) y[i] = 1;
    expect(() => makeSplits(y, 'binary', new Rng(1))).toThrow(DataError);
    y[4] = 1;
    expect(() => makeSplits(y, 'binary', new Rng(1))).not.toThrow();
  });
});

describe('describeSplitError', () => {
  it('swaps the class index for the label', () => {
    const y = new Float32Array(500);
    for (let i = 0; i < 4; i++) y[i] = 1;
    let err: DataError | undefined;
    try { makeSplits(y, 'binary', new Rng(1)); } catch (e) { err = e as DataError; }
    const msg = describeSplitError(err!, ['0', 'rare "1"']);
    expect(msg).toContain('rare "1"');
    expect(msg).not.toContain('Class 1');
    expect(msg).toContain('4 rows');
  });
  it('passes through errors without class info', () => {
    expect(describeSplitError(new DataError('boom'), ['a'])).toBe('boom');
  });
});
