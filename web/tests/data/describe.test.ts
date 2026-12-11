import { describe, it, expect } from 'vitest';
import type { Table } from '../../src/data/csv';
import { describeColumn } from '../../src/data/describe';

function table(cols: Record<string, string[]>): Table {
  const headers = Object.keys(cols);
  return { headers, columns: headers.map((h) => cols[h]!), rows: cols[headers[0]!]!.length };
}
const seq = (n: number, f: (i: number) => string) => Array.from({ length: n }, (_, i) => f(i));

const t = table({
  size: seq(200, (i) => String(i)),
  city: seq(200, (i) => (i % 4 === 0 ? 'Oslo' : i % 4 === 1 ? 'Lima' : i % 40 === 2 ? '' : 'Pune')),
  price: seq(200, (i) => String(i * 10)),
  sold: seq(200, (i) => (i >= 100 ? 'yes' : 'no')),
});

describe('describeColumn', () => {
  it('spreads a number column over equal steps and counts every value', () => {
    const s = describeColumn(t, 'size', null, null)!;
    expect(s.numeric).toBe(true);
    expect(s.missing).toBe(0);
    if (s.spread.kind !== 'bins') throw new Error('kind');
    expect(s.spread.counts.length).toBe(20);
    expect(s.spread.counts.reduce((a, b) => a + b, 0)).toBe(200);
    expect(s.relation).toBeNull();
  });

  it('counts the values of a text column, most common first, and the empty cells', () => {
    const s = describeColumn(t, 'city', null, null)!;
    expect(s.numeric).toBe(false);
    expect(s.missing).toBe(5);
    expect(s.spread).toEqual({ kind: 'values', items: [{ label: 'Pune', n: 95 }, { label: 'Lima', n: 50 }, { label: 'Oslo', n: 50 }], others: 0 });
  });

  it('two number columns give a sample of points', () => {
    const s = describeColumn(t, 'size', 'price', 'regression')!;
    if (s.relation?.kind !== 'points') throw new Error('kind');
    expect(s.relation.x.length).toBeLessThanOrEqual(300);
    expect(s.relation.y[1]).toBe(s.relation.x[1]! * 10);
  });

  it('a text column against a number gives the average per value', () => {
    const s = describeColumn(t, 'city', 'price', 'regression')!;
    if (s.relation?.kind !== 'groups') throw new Error('kind');
    expect(s.relation.measure).toBe('average price');
    expect(s.relation.share).toBe(false);
    expect(s.relation.items.map((x) => x.label)).toEqual(['Pune', 'Lima', 'Oslo']);
    expect(s.relation.items[2]).toEqual({ label: 'Oslo', value: 980, n: 50 });
  });

  it('a number column against two answers gives the share of one answer per range', () => {
    const s = describeColumn(t, 'size', 'sold', 'binary')!;
    if (s.relation?.kind !== 'groups') throw new Error('kind');
    expect(s.relation.measure).toBe('share of rows where sold is “yes”');
    expect(s.relation.share).toBe(true);
    expect(s.relation.items.length).toBe(8);
    expect(s.relation.items[0]!.value).toBe(0);
    expect(s.relation.items[7]!.value).toBe(1);
    expect(s.relation.items.reduce((n, x) => n + x.n, 0)).toBe(200);
  });

  it('gives nothing for an unknown column, and no relation with itself', () => {
    expect(describeColumn(t, 'nope', null, null)).toBeNull();
    expect(describeColumn(t, 'price', 'price', 'regression')!.relation).toBeNull();
  });
});
