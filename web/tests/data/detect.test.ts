import { describe, expect, it } from 'vitest';
import type { Table } from '../../src/data/csv';
import { classLabelsOf, detectColumns, detectTask, isMissing, parseNumber, sizeWarning } from '../../src/data/detect';

const N = 1000;
const col = (cells: string[]): Table => ({ headers: ['c'], columns: [cells], rows: cells.length });
const kind = (cells: string[]) => detectColumns(col(cells))[0]!;
const gen = (f: (i: number) => string) => Array.from({ length: N }, (_, i) => f(i));

describe('isMissing / parseNumber', () => {
  it('detects missing', () => {
    for (const s of ['', ' ', 'NA', 'n/a', 'NaN', 'null', 'None', ' none ']) expect(isMissing(s)).toBe(true);
    expect(isMissing('0')).toBe(false);
    expect(isMissing('no')).toBe(false);
  });
  it('parses numbers', () => {
    expect(parseNumber(' 3 ')).toBe(3);
    expect(parseNumber('1e5')).toBe(100000);
    for (const s of ['-', 'inf', 'Infinity', 'abc', '', 'NA']) expect(parseNumber(s)).toBeNaN();
  });
  it('parses currency signs, percentages and thousands groups', () => {
    const cases: [string, number][] = [
      ['$1,200', 1200], ['$5', 5], ['€3.50', 3.5], ['£10', 10], ['₹100,000', 100000],
      ['¥7', 7], ['-$5', -5], ['$-5', -5], ['+$5', 5], ['$+5', 5], [' $5 ', 5],
      ['45%', 45], ['-2.5%', -2.5], ['.5%', 0.5], ['1,234', 1234], ['12,345,678.9', 12345678.9],
      ['-1,234.5', -1234.5], ['999', 999], ['1,000,000', 1e6], ['$1,234.', 1234],
    ];
    for (const [s, v] of cases) expect(parseNumber(s), s).toBe(v);
  });
  it('does not read a decimal-comma value with a leading zero as thousands', () => {
    for (const s of ['0,125', '0,875', '00,500', '-0,5', '$0,125']) expect(parseNumber(s), s).toBeNaN();
    const ok: [string, number][] = [['1,234', 1234], ['12,345,678.9', 12345678.9], ['$1,200', 1200], ['-$1,200.50', -1200.5], ['0.125', 0.125], ['0', 0]];
    for (const [s, v] of ok) expect(parseNumber(s), s).toBe(v);
  });
  it('rejects malformed currency, percentages and groups', () => {
    for (const s of ['1,23', '1,2345', '1234,567', ',123', '1,,234', '3,5', '$', '%', '$%', '$5%', '-$-5', '--5', '-+5',
      '5$', '$ 5', '1,234e5', '$$5', '45%%', '%45', 'USD5', '1.234,5']) {
      expect(parseNumber(s), s).toBeNaN();
    }
  });
});

describe('detectColumns', () => {
  it('floats are numeric', () => expect(kind(gen((i) => (i * 0.37 + 0.11).toFixed(3))).kind).toBe('numeric'));
  it('4-value text is categorical', () => expect(kind(gen((i) => 'abcd'[i % 4]!)).kind).toBe('categorical'));
  it('whole numbers: 10 distinct categorical, 11 numeric', () => {
    expect(kind(gen((i) => String(i % 10))).kind).toBe('categorical');
    expect(kind(gen((i) => String(i % 11))).kind).toBe('numeric');
  });
  it('unique text is ID skip', () => {
    const k = kind(gen((i) => 'id' + i));
    expect(k.kind).toBe('skip');
    expect(k.reason).toMatch(/ID/);
  });
  it('256 distinct text skip, 255 categorical', () => {
    const k = kind(gen((i) => 'v' + (i % 256)));
    expect(k.kind).toBe('skip');
    expect(k.reason).toMatch(/too many categories/i);
    expect(kind(gen((i) => 'v' + (i % 255))).kind).toBe('categorical');
  });
  it('constant skip', () => {
    const k = kind(gen(() => 'same'));
    expect(k.kind).toBe('skip');
    expect(k.reason).toMatch(/constant/i);
  });
  it('dates skip', () => {
    const cells = gen((i) => (i < 920 ? `2024-01-${String((i % 28) + 1).padStart(2, '0')}` : 'later'));
    const k = kind(cells);
    expect(k.kind).toBe('skip');
    expect(k.reason).toMatch(/date/i);
  });
  it('reports missing and distinct', () => {
    const k = kind(gen((i) => (i % 10 === 0 ? 'NA' : 'abc'[i % 3]!)));
    expect(k.missing).toBe(100);
    expect(k.distinct).toBe(3);
    expect(k.kind).toBe('categorical');
  });
  it('numeric with a few junk cells stays numeric (>=95%)', () => {
    expect(kind(gen((i) => (i < 20 ? 'oops' : (i * 0.5).toString()))).kind).toBe('numeric');
  });
  it('money, percentages and grouped numbers are numeric', () => {
    expect(kind(gen((i) => `$${(i * 13 + 1000).toLocaleString('en-US')}.50`)).kind).toBe('numeric');
    expect(kind(gen((i) => `${(i * 0.37).toFixed(2)}%`)).kind).toBe('numeric');
    expect(kind(gen((i) => (i * 1001).toLocaleString('en-US'))).kind).toBe('numeric');
  });
  it('says whether a column can be read as numbers (the same 95% rule)', () => {
    expect(kind(gen((i) => (i * 0.5).toString())).canBeNumber).toBe(true);
    expect(kind(gen((i) => String(i % 10))).canBeNumber).toBe(true);
    expect(kind(gen((i) => (i < 20 ? 'oops' : (i * 0.5).toString()))).canBeNumber).toBe(true);
    expect(kind(gen((i) => (i < 60 ? 'oops' : (i * 0.5).toString()))).canBeNumber).toBe(false);
    expect(kind(gen((i) => 'abcd'[i % 4]!)).canBeNumber).toBe(false);
    expect(kind(gen((i) => 'id' + i)).canBeNumber).toBe(false);
    expect(kind(gen(() => '7')).canBeNumber).toBe(true);
    expect(kind(gen(() => 'NA')).canBeNumber).toBe(false);
  });
});

describe('detectTask', () => {
  const ok = (r: ReturnType<typeof detectTask>) => {
    if (!r.ok) throw new Error('expected ok: ' + r.error);
    return r;
  };
  it('binary text', () => {
    const r = ok(detectTask(gen((i) => (i % 2 ? 'yes' : 'no'))));
    expect(r.task).toBe('binary');
    expect(r.classLabels).toEqual(['no', 'yes']);
    expect(r.alternatives).toEqual([]);
  });
  it('binary 0/1', () => {
    const r = ok(detectTask(gen((i) => String(i % 2))));
    expect(r.task).toBe('binary');
    expect(r.alternatives).toContain('regression');
    expect(r.classLabels).toEqual(['0', '1']);
  });
  it('multiclass text', () => {
    const r = ok(detectTask(gen((i) => 'abc'[i % 3]!)));
    expect(r.task).toBe('multiclass');
    expect(r.classLabels).toEqual(['a', 'b', 'c']);
  });
  it('51 text values errors', () => {
    const r = detectTask(gen((i) => 'v' + (i % 51)));
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toMatch(/ID|free text/);
  });
  it('1-5 multiclass with regression alternative', () => {
    const r = ok(detectTask(gen((i) => String((i % 5) + 1))));
    expect(r.task).toBe('multiclass');
    expect(r.alternatives).toEqual(['regression']);
    expect(r.classLabels).toEqual(['1', '2', '3', '4', '5']);
  });
  it('keeps raw label text', () => {
    const r = ok(detectTask(gen((i) => ['1.0', '2.0', '3.0'][i % 3]!)));
    expect(r.classLabels).toEqual(['1.0', '2.0', '3.0']);
  });
  it('orders numeric labels numerically', () => {
    const r = ok(detectTask(gen((i) => ['10', '9', '2'][i % 3]!)));
    expect(r.classLabels).toEqual(['2', '9', '10']);
  });
  it('96% one value plus junk errors', () => {
    const r = detectTask(gen((i) => (i < 40 ? 'x' : '1')));
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toMatch(/only one/);
  });
  it('11 whole numbers regression', () => {
    const r = ok(detectTask(gen((i) => String(i % 11))));
    expect(r.task).toBe('regression');
    // Few enough different values that the person may ask for categories instead.
    expect(r.alternatives).toEqual(['multiclass']);
    expect(r.classLabels).toHaveLength(11);
  });
  it('floats regression', () => expect(ok(detectTask(gen((i) => String(i * 0.3)))).task).toBe('regression'));
  it('one distinct value errors', () => expect(detectTask(gen(() => 'a')).ok).toBe(false));
  it('ignores missing', () => {
    const r = ok(detectTask(['yes', 'no', '', 'NA', 'yes', 'null']));
    expect(r.task).toBe('binary');
    expect(r.classLabels).toEqual(['no', 'yes']);
  });
  it('all missing errors', () => expect(detectTask(['', 'NA']).ok).toBe(false));
});

describe('sizeWarning', () => {
  it('warns on big input', () => {
    expect(sizeWarning(500_001, 0)).not.toBeNull();
    expect(sizeWarning(10, 200 * 1024 * 1024 + 1)).not.toBeNull();
    expect(sizeWarning(500_000, 1)).toBeNull();
  });
});

describe('classLabelsOf', () => {
  it('sorts distinct text labels', () => {
    expect(classLabelsOf([' b', 'a', 'b', '', 'NA', 'a'])).toEqual({ labels: ['a', 'b'], numeric: false });
  });
  it('merges numerically equal cells, first-seen text, numeric order', () => {
    expect(classLabelsOf(['10', '2', '1.0', '1', '2.0'])).toEqual({ labels: ['1.0', '2', '10'], numeric: true });
  });
});

describe('several labels per cell', () => {
  it('is recognised by its separator and offered before one-of-several', async () => {
    const { detectTask, labelsOfCell } = await import('../../src/data/detect');
    const cells = ['red; round', 'red', 'green;round', '', 'green', 'red;round', 'round', 'green; red'];
    expect(detectTask(cells)).toMatchObject({ ok: true, task: 'multilabel', alternatives: ['multiclass'], multi: { separator: ';', labels: ['green', 'red', 'round'] } });
    expect(detectTask(['a|b', 'a', 'b', 'a|b', 'b'])).toMatchObject({ task: 'multilabel', multi: { separator: '|' } });
    expect(labelsOfCell(' x ;; y; x ', ';')).toEqual(['x', 'y']);
    expect(labelsOfCell('n/a', ';')).toEqual([]);
  });

  it('is not seen in plain categories, numbers, or text where every cell differs', async () => {
    const { detectTask } = await import('../../src/data/detect');
    expect(detectTask(['red', 'green', 'red', 'blue'])).toMatchObject({ task: 'multiclass' });
    expect(detectTask(['1,200', '3,400', '1,200', '5,600'])).toMatchObject({ task: 'multiclass' });
    // One odd cell with a comma among many does not make a labels column.
    expect(detectTask([...Array.from({ length: 60 }, (_, i) => (i % 2 ? 'Lyon' : 'Paris')), 'Lyon, France'])).toMatchObject({ task: 'multiclass' });
  });
});
