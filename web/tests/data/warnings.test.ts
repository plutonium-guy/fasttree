import { describe, it, expect } from 'vitest';
import type { Table } from '../../src/data/csv';
import { detectColumns, detectTask } from '../../src/data/detect';
import { dataWarnings } from '../../src/data/warnings';

function table(cols: Record<string, string[]>): Table {
  const headers = Object.keys(cols);
  return { headers, columns: headers.map((h) => cols[h]!), rows: cols[headers[0]!]!.length };
}
const warn = (t: Table, target: string) => dataWarnings(t, detectColumns(t), target, detectTask(t.columns[t.headers.indexOf(target)]!));
const seq = (n: number, f: (i: number) => string) => Array.from({ length: n }, (_, i) => f(i));

describe('dataWarnings', () => {
  it('says nothing about ordinary data', () => {
    const t = table({ size: seq(200, (i) => String((i * 37) % 101)), y: seq(200, (i) => String((i * 53) % 97 + i)) });
    expect(warn(t, 'y')).toEqual([]);
  });

  it('flags a number column that gives a number answer away', () => {
    const t = table({ net: seq(100, (i) => String(i * 2)), noise: seq(100, (i) => String((i * 37) % 11)), gross: seq(100, (i) => String(i * 2.4 + 1)) });
    const w = warn(t, 'gross');
    expect(w.map((x) => [x.kind, x.column])).toEqual([['leak', 'net']]);
  });

  it('flags a column that gives a class answer away, but not an ID', () => {
    const t = table({
      status: seq(120, (i) => (i % 3 === 0 ? 'closed' : 'open')),
      id: seq(120, (i) => `row-${i}`),
      other: seq(120, (i) => String(i % 7)),
      churned: seq(120, (i) => (i % 3 === 0 ? 'yes' : 'no')),
    });
    expect(warn(t, 'churned').filter((x) => x.kind === 'leak').map((x) => x.column)).toEqual(['status']);
  });

  it('flags few rows, a rare answer and many empty answers', () => {
    const few = table({ a: seq(20, (i) => String(i)), y: seq(20, (i) => String(i * 3 + (i % 4))) });
    expect(warn(few, 'y').map((x) => x.kind)).toContain('fewRows');
    const rare = table({ a: seq(300, (i) => String((i * 7) % 13)), y: seq(300, (i) => (i < 4 ? 'fraud' : 'ok')) });
    const r = warn(rare, 'y').find((x) => x.kind === 'rareAnswer');
    expect(r?.text).toContain('“fraud” appears in only 4 rows of 300');
    const empty = table({ a: seq(100, (i) => String(i)), y: seq(100, (i) => (i < 40 ? '' : String(i * 1.5))) });
    expect(warn(empty, 'y').map((x) => x.kind)).toContain('emptyAnswers');
  });

  it('gives nothing when the column cannot be predicted', () => {
    const t = table({ a: ['1', '2'], y: ['x', 'x'] });
    expect(warn(t, 'y')).toEqual([]);
  });
});
