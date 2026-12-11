import { describe, it, expect } from 'vitest';
import { Rng } from '../../src/tuner/rng';
import { suggest, type FinishedTrial } from '../../src/tuner/tpe';
import { SPACES, DEFAULTS, type ParamSpec } from '../../src/tuner/spaces';

const space: ParamSpec[] = [
  { name: 'a', type: 'float', low: 1e-4, high: 1, log: true },
  { name: 'b', type: 'float', low: 0, high: 1, log: false },
  { name: 'n', type: 'int', low: 3, high: 10, log: false },
];
const f = (p: Record<string, number>) => (Math.log10(p.a!) + 2) ** 2 + (p.b! - 0.7) ** 2;
const inBounds = (s: ParamSpec[], p: Record<string, number>) =>
  s.forEach((x) => {
    const v = p[x.name]!;
    expect(Number.isFinite(v)).toBe(true);
    expect(v).toBeGreaterThanOrEqual(x.low);
    expect(v).toBeLessThanOrEqual(x.high);
    if (x.type === 'int') expect(Number.isInteger(v)).toBe(true);
  });
const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)]!;

describe('suggest', () => {
  it('uniform with little history, in bounds, ints integer', () => {
    const r = new Rng(1);
    for (let i = 0; i < 200; i++) inBounds(space, suggest(space, [], r));
    const h: FinishedTrial[] = Array.from({ length: 9 }, () => ({ params: { a: 0.01, b: 0.5, n: 5 }, value: 1, curve: [1] }));
    for (let i = 0; i < 50; i++) inBounds(space, suggest(space, h, r));
  });
  it('log params are log-uniform when random', () => {
    const r = new Rng(2);
    let below = 0;
    for (let i = 0; i < 2000; i++) if (suggest(space, [], r).a! < 1e-2) below++;
    expect(below / 2000).toBeGreaterThan(0.4);
    expect(below / 2000).toBeLessThan(0.6);
  });
  it('deterministic for same seed and history', () => {
    const r0 = new Rng(5);
    const h: FinishedTrial[] = Array.from({ length: 15 }, () => {
      const p = suggest(space, [], r0);
      return { params: p, value: f(p), curve: [f(p)] };
    });
    expect(suggest(space, h, new Rng(9))).toEqual(suggest(space, h, new Rng(9)));
    inBounds(space, suggest(space, h, new Rng(9)));
  });
  it('beats random search', () => {
    const tpe: number[] = [], rnd: number[] = [];
    for (let seed = 0; seed < 20; seed++) {
      const r = new Rng(seed), r2 = new Rng(1000 + seed);
      const h: FinishedTrial[] = [];
      let best = Infinity, bestR = Infinity;
      for (let t = 0; t < 60; t++) {
        const p = suggest(space, h, r);
        const v = f(p);
        h.push({ params: p, value: v, curve: [v] });
        best = Math.min(best, v);
        bestR = Math.min(bestR, f(suggest(space, [], r2)));
      }
      tpe.push(best); rnd.push(bestR);
    }
    expect(median(tpe)).toBeLessThan(median(rnd));
  });
  it('history containing DEFAULTS (zeros below log bounds) gives finite in-bounds output', () => {
    for (const eng of ['xgboost', 'lightgbm'] as const) {
      const sp = SPACES[eng];
      const r = new Rng(3);
      const h: FinishedTrial[] = [{ params: { ...DEFAULTS[eng] }, value: 0.5, curve: [0.5] }];
      for (let i = 0; i < 11; i++) { const p = suggest(sp, [], r); h.push({ params: p, value: 1 + i, curve: [1 + i] }); }
      for (let i = 0; i < 20; i++) inBounds(sp, suggest(sp, h, new Rng(i)));
    }
  });
});
