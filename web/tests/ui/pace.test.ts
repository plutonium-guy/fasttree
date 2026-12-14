import { describe, expect, it } from 'vitest';
import { finishSentence, measurePace } from '../../src/ui/pace';
import type { Attempt } from '../../src/tuner/tune';

const a = (engine: 'xgboost' | 'lightgbm', value: number, rounds: number, state: Attempt['state'] = 'done'): Attempt =>
  ({ n: 1, engine, params: {} as never, value, rounds, state });

describe('pace', () => {
  it('says nothing early', () => {
    expect(measurePace([a('xgboost', 1, 50)], 20_000, 1).finishMs).toBeNull();
    expect(measurePace([a('xgboost', 1, 500)], 2_000, 1).finishMs).toBeNull();
  });
  it('estimates the final build from the best settings of each library', () => {
    const p = measurePace([a('xgboost', 2, 100), a('xgboost', 1, 400), a('lightgbm', 3, 200, 'pruned'), a('lightgbm', 1, 100)], 10_000, 2);
    expect(p.msPerRound).toBeCloseTo(10_000 * 2 / 800);
    expect(p.finishMs).toBe(Math.round(500 * 25 * 1.25));
  });
  it('phrases it', () => {
    expect(finishSentence(60_000, { msPerRound: 1, finishMs: 20_000 })).toBe('The search ends in about 1 minute. Building the final model should then take roughly 20 seconds.');
    expect(finishSentence(1, { msPerRound: null, finishMs: null })).toBeNull();
  });
});

import { estimateAttempts, largeFileNotice } from '../../src/ui/pace';
describe('large file notice', () => {
  it('is quiet for small data', () => {
    expect(largeFileNotice(1000, 10, 'quick', 1)).toBeNull();
  });
  it('counts and suggests the longer search', () => {
    expect(estimateAttempts(100_000, 50, 'quick', 1)).toBe(16);
    const s = largeFileNotice(100_000, 50, 'quick', 1)!;
    expect(s).toContain('about 16 settings');
    expect(s).toContain('2 minutes');
    expect(largeFileNotice(100_000, 50, 'thorough', 1)).toBeNull();
  });
});
