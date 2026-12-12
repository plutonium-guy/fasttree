import { describe, expect, it } from 'vitest';
import { parseCsv } from '../../src/data/csv';
import { checkData } from '../../src/data/checks';
import { detectColumns } from '../../src/data/detect';
import { fileColumns } from '../../src/data/reading';
import { NO_RECIPE, applyRecipe, farOffRows, madeCell } from '../../src/data/recipe';

const reviews = (n: number) => ['price,area,review,label', ...Array.from({ length: n }, (_, i) => `${100 + i},${(i % 9) + 1},"this flat number ${i} was rather nice",${i % 2 ? 'yes' : 'no'}`)].join('\n');

describe('made columns', () => {
  it('works out each kind, and leaves empty what cannot be worked out', () => {
    expect(madeCell({ name: 'x', kind: 'ratio', a: 'a', b: 'b' }, '10', '4')).toBe('2.5');
    expect(madeCell({ name: 'x', kind: 'ratio', a: 'a', b: 'b' }, '10', '0')).toBe('');
    expect(madeCell({ name: 'x', kind: 'difference', a: 'a', b: 'b' }, '$1,000', '1')).toBe('999');
    expect(madeCell({ name: 'x', kind: 'sum', a: 'a', b: 'b' }, 'abc', '1')).toBe('');
    expect(madeCell({ name: 'x', kind: 'words', a: 'a' }, '  two  words ')).toBe('2');
    expect(madeCell({ name: 'x', kind: 'length', a: 'a' }, ' añb ')).toBe('3');
    expect(madeCell({ name: 'x', kind: 'contains', a: 'a', text: 'Nice' }, 'A nice one')).toBe('1');
    expect(madeCell({ name: 'x', kind: 'contains', a: 'a', text: 'nice' }, 'NA')).toBe('');
  });

  it('adds them after the file’s own columns, as numbers', async () => {
    const t = await parseCsv(reviews(80));
    applyRecipe(t, { ...NO_RECIPE, made: [{ name: 'price / area', kind: 'ratio', a: 'price', b: 'area' }, { name: 'gone', kind: 'words', a: 'nowhere' }] });
    expect(t.headers).toEqual(['price', 'area', 'review', 'label', 'price / area']);
    expect(fileColumns(t)).toHaveLength(4);
    expect(detectColumns(t).at(-1)).toMatchObject({ name: 'price / area', kind: 'numeric', made: true });
  });
});

describe('rows left out', () => {
  it('keeps one of each set of copies', async () => {
    const t = await parseCsv('a,b\n1,x\n2,y\n1,x\n1,z\n1,x\n');
    expect(applyRecipe(t, { ...NO_RECIPE, dedupe: true })).toEqual({ duplicates: 2, outliers: 0 });
    expect(t).toMatchObject({ rows: 3, columns: [['1', '2', '1'], ['x', 'y', 'z']] });
  });

  it('finds a slip, but not the large values a spread-out column naturally has', () => {
    const calm = Array.from({ length: 200 }, (_, i) => String(50 + (i % 20)));
    expect(farOffRows([...calm, '5000'])).toEqual([200]);
    const growing = Array.from({ length: 500 }, (_, i) => String(Math.exp(i / 45)));
    expect(farOffRows(growing)).toEqual([]);
    expect(farOffRows(calm.slice(0, 20).concat('9999'))).toEqual([]);
  });
});

describe('checkData', () => {
  it('names what is odd, with a fix where there is something to do', async () => {
    const rows = Array.from({ length: 80 }, (_, i) => `${i + 1},2024-01-${String((i % 28) + 1).padStart(2, '0')},${i === 40 ? 99999 : 10 + (i % 13)},,${i % 10 ? '' : i},"a longer piece of text ${i}"`);
    const t = await parseCsv(['Id,day,v,blank,rare,note', ...rows].join('\n'));
    const checks = checkData(t, detectColumns(t), NO_RECIPE, { duplicates: 0, outliers: 0 });
    expect(checks.map((c) => c.kind)).toEqual(['empty', 'counter', 'dates', 'sparse', 'outliers', 'text']);
    expect(checks.find((c) => c.kind === 'outliers')).toMatchObject({ fix: { action: { do: 'outliers', column: 'v' } } });
    expect(checks.find((c) => c.kind === 'text')!.fix!.action).toMatchObject({ do: 'make', made: [{ kind: 'length' }, { kind: 'words' }] });
  });

  it('says nothing about a clean file, and reports copies', async () => {
    const clean = await parseCsv(['a,b', ...Array.from({ length: 60 }, (_, i) => `${i * 1.5},${i % 3 ? 'x' : 'y'}`)].join('\n'));
    expect(checkData(clean, detectColumns(clean), NO_RECIPE, { duplicates: 0, outliers: 0 })).toEqual([]);
    const twice = await parseCsv('a,b\n1.5,x\n1.5,x\n2.5,y\n');
    expect(checkData(twice, detectColumns(twice), NO_RECIPE, { duplicates: 0, outliers: 0 })[0]).toMatchObject({ kind: 'duplicates', fix: { action: { do: 'dedupe' } } });
  });
});
