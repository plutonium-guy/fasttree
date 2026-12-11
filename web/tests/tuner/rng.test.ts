import { describe, it, expect } from 'vitest';
import { Rng } from '../../src/tuner/rng';

describe('Rng', () => {
  it('same seed gives same sequence', () => {
    const a = new Rng(42), b = new Rng(42);
    for (let i = 0; i < 50; i++) expect(a.next()).toBe(b.next());
    expect(new Rng(1).next()).not.toBe(new Rng(2).next());
  });
  it('next in [0,1)', () => {
    const r = new Rng(7);
    for (let i = 0; i < 5000; i++) { const x = r.next(); expect(x).toBeGreaterThanOrEqual(0); expect(x).toBeLessThan(1); }
  });
  it('int in [0,n)', () => {
    const r = new Rng(7);
    for (let i = 0; i < 1000; i++) { const x = r.int(5); expect(Number.isInteger(x)).toBe(true); expect(x).toBeGreaterThanOrEqual(0); expect(x).toBeLessThan(5); }
  });
  it('shuffle is a permutation', () => {
    const a = new Int32Array(100).map((_, i) => i);
    new Rng(3).shuffle(a);
    expect([...a].sort((x, y) => x - y)).toEqual(Array.from({ length: 100 }, (_, i) => i));
    expect([...a]).not.toEqual(Array.from({ length: 100 }, (_, i) => i));
  });
  it('normal mean near 0', () => {
    const r = new Rng(11);
    let s = 0;
    for (let i = 0; i < 10000; i++) s += r.normal();
    expect(Math.abs(s / 10000)).toBeLessThan(0.05);
  });
});
