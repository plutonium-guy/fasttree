import { describe, it, expect } from 'vitest';
import { sizeBucket, warmStarts } from '../../src/tuner/warm';
import { SPACES } from '../../src/tuner/spaces';
import { tune } from '../../src/tuner/tune';
import { engineParams } from '../../src/tuner/spaces';
import { FakeEngine } from './fakeEngine';
import type { Encoded } from '../../src/data/encode';

describe('warm starts', () => {
  it('buckets by row count', () => {
    expect(sizeBucket(100)).toBe('small');
    expect(sizeBucket(5_000)).toBe('medium');
    expect(sizeBucket(50_000)).toBe('large');
  });

  it('stays inside each engine\'s own settings and gives a copy each time', () => {
    for (const engine of ['xgboost', 'lightgbm'] as const) {
      const names = SPACES[engine].map((s) => s.name);
      for (const task of ['regression', 'binary', 'multiclass', 'multilabel'] as const) {
        for (const rows of [100, 10_000, 100_000]) {
          const [w] = warmStarts(engine, task, rows);
          expect(Object.keys(w!).sort()).toEqual([...names].sort());
        }
      }
    }
    expect(warmStarts('xgboost', 'binary', 100)[0]).not.toBe(warmStarts('xgboost', 'binary', 100)[0]);
  });

  it('is tried right after the defaults, before any suggestion', async () => {
    const rows = 50;
    const enc: Encoded = { x: Float32Array.from({ length: rows * 2 }, (_, i) => i % 7), y: Float32Array.from({ length: rows }, (_, i) => i), rows, cols: 2, catIdx: [], droppedRows: 0 };
    const fake = new FakeEngine({});
    await tune(fake, enc, 'regression', 0, {
      effort: 'quick', seed: 42, now: fake.now, cancelled: () => false, discard: () => false, onProgress: () => {},
      yieldToEvents: () => Promise.resolve(), budgetMs: 20_000,
    });
    const second = fake.boosters.find((b) => b.engine === 'xgboost' && b.trial === 2 && b.fold === 0)!;
    expect(second.params).toEqual(engineParams('xgboost', 'regression', 0, warmStarts('xgboost', 'regression', rows)[0]!, 42));
  });
});
