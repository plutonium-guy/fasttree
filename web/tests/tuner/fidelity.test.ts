import { describe, it, expect } from 'vitest';
import { worthPromoting, LADDER_MIN_ROWS } from '../../src/tuner/fidelity';
import { sampleRows } from '../../src/tuner/trial';
import { tune } from '../../src/tuner/tune';
import { FakeEngine } from './fakeEngine';
import type { Encoded } from '../../src/data/encode';

const trial = (value: number) => ({ params: {}, value, curve: [value] });

describe('sampleRows', () => {
  it('keeps evenly spaced rows in order, at least 3000, and all of a small fold', () => {
    const train = Int32Array.from({ length: 40_000 }, (_, i) => i * 2);
    const s = sampleRows(train, 0.25);
    expect(s.length).toBe(10_000);
    expect([...s.slice(0, 3)]).toEqual([0, 8, 16]);
    for (let i = 1; i < s.length; i++) expect(s[i]!).toBeGreaterThan(s[i - 1]!);
    expect(sampleRows(train.slice(0, 8_000), 0.25).length).toBe(3000);
    expect(sampleRows(train.slice(0, 2_000), 0.25)).toHaveLength(2000);
  });
});

describe('worthPromoting', () => {
  it('waits for four rough trials, then passes the best quarter', () => {
    expect(worthPromoting([trial(1), trial(2), trial(3)], 1)).toBe(false);
    const eight = [1, 2, 3, 4, 5, 6, 7, 8].map(trial);
    expect(worthPromoting(eight, 1)).toBe(true);
    expect(worthPromoting(eight, 2)).toBe(true);
    expect(worthPromoting(eight, 3)).toBe(false);
  });
});

describe('tune on large data', () => {
  const rows = LADDER_MIN_ROWS + 1000;
  const enc: Encoded = { x: new Float32Array(rows * 2).map((_, i) => i % 7), y: Float32Array.from({ length: rows }, (_, i) => i % 10), rows, cols: 2, catIdx: [], droppedRows: 0 };
  const go = async (e: Encoded) => {
    const fake = new FakeEngine({ curve: (c) => 0.5 + 0.001 * c.round });
    const out = await tune(fake, e, 'regression', 0, {
      effort: 'quick', seed: 42, now: fake.now, cancelled: () => false, discard: () => false, onProgress: () => {},
      yieldToEvents: () => Promise.resolve(), budgetMs: 255 * 40,
    });
    return { fake, out };
  };

  it('also builds sampled training sets, and frees everything', async () => {
    const { fake, out } = await go(enc);
    const trainRows = new Set(fake.datasets.filter((d) => !d.reference).map((d) => d.rows));
    expect(Math.min(...trainRows)).toBeLessThan(Math.max(...trainRows) / 2);
    expect(out.length).toBe(2);
    expect(fake.datasetsFreed).toBe(fake.datasetsCreated);
    expect(fake.boostersFreed).toBe(fake.boostersCreated);
  });

  it('builds no sampled sets for small data', async () => {
    const small: Encoded = { ...enc, x: enc.x.slice(0, 200), y: enc.y.slice(0, 100), rows: 100 };
    const { fake } = await go(small);
    const sizes = fake.datasets.filter((d) => !d.reference).map((d) => d.rows);
    expect(Math.min(...sizes)).toBeGreaterThan(Math.max(...sizes) / 2); // only the folds, no sample
  });
});
