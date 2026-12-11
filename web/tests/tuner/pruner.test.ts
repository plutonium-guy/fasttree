import { describe, it, expect } from 'vitest';
import { shouldPrune } from '../../src/tuner/pruner';
import type { FinishedTrial } from '../../src/tuner/tpe';

const mk = (n: number, len = 20, v = (i: number) => i + 1): FinishedTrial[] =>
  Array.from({ length: n }, (_, i) => ({ params: {}, value: v(i), curve: Array(len).fill(v(i)) }));

describe('shouldPrune', () => {
  it('never with fewer than 5 history entries', () => {
    expect(shouldPrune(mk(4), 10, 1e9)).toBe(false);
  });
  it('only at multiples of 10', () => {
    const h = mk(6);
    expect(shouldPrune(h, 9, 1e9)).toBe(false);
    expect(shouldPrune(h, 11, 1e9)).toBe(false);
    expect(shouldPrune(h, 10, 1e9)).toBe(true);
  });
  it('strictly worse than median only', () => {
    const h = mk(5); // values 1..5 median 3
    expect(shouldPrune(h, 10, 3)).toBe(false);
    expect(shouldPrune(h, 10, 3.01)).toBe(true);
    expect(shouldPrune(h, 10, 2)).toBe(false);
  });
  it('uses curve[round-1]', () => {
    const h = mk(5).map((t, i) => ({ ...t, curve: t.curve.map((_, j) => (j === 9 ? i + 1 : 1000)) }));
    expect(shouldPrune(h, 10, 4)).toBe(true);
    expect(shouldPrune(h, 10, 3)).toBe(false);
  });
  it('needs at least 3 trials reaching the round', () => {
    const h = [...mk(2, 20), ...mk(3, 5)];
    expect(shouldPrune(h, 10, 1e9)).toBe(false);
    expect(shouldPrune([...h, ...mk(1, 20)], 10, 1e9)).toBe(true);
  });
});
