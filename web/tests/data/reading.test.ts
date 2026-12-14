import { describe, it, expect } from 'vitest';
import { parseCsv } from '../../src/data/csv';
import { detectColumns, numbersOf } from '../../src/data/detect';
import { buildSchema, encodeTraining } from '../../src/data/encode';
import { dateOrderOf, dateParts, fromDecimalComma, usesDecimalComma } from '../../src/data/reading';

describe('decimal comma', () => {
  it('rewrites European numbers and leaves the rest alone', () => {
    expect(fromDecimalComma('3,5')).toBe('3.5');
    expect(fromDecimalComma('1.234,50')).toBe('1234.50');
    expect(fromDecimalComma('-€1 234,5')).toBe('-€1234.5');
    expect(fromDecimalComma('12')).toBe('12');
    expect(fromDecimalComma('abc')).toBe('abc');
    expect(fromDecimalComma('45,5%')).toBe('45.5%');
  });

  it('is detected only when the cells do not read as ordinary numbers', () => {
    expect(usesDecimalComma(['3,5', '12,25', '7'])).toBe(true);
    expect(usesDecimalComma(['1.234,5', '2.000,0'])).toBe(true);
    expect(usesDecimalComma(['1,234', '12,345'])).toBe(false); // thousands groups
    expect(usesDecimalComma(['3.5', '12.25'])).toBe(false);
    expect(usesDecimalComma(['a,b', 'c'])).toBe(false);
    expect(usesDecimalComma(['', 'NA'])).toBe(false);
  });

  it('reads a semicolon file with decimal commas as numbers and keeps the text as written', async () => {
    const t = await parseCsv('size;price\n80,5;1.200,75\n60,25;900,5\n');
    expect(t.columns).toEqual([['80.5', '60.25'], ['1200.75', '900.5']]);
    expect(t.reading).toEqual({ decimalComma: ['size', 'price'], dates: {} });
    expect(t.raw).toEqual({ size: ['80,5', '60,25'], price: ['1.200,75', '900,5'] });
    const cols = detectColumns(t);
    expect(cols.map((c) => [c.kind, c.decimalComma])).toEqual([['numeric', true], ['numeric', true]]);
  });

  it('a hint forces the reading where the cells alone are unclear', async () => {
    const plain = await parseCsv('a,b\n"1,234",x\n"5,678",y\n');
    expect(plain.columns[0]).toEqual(['1,234', '5,678']);
    const forced = await parseCsv('a,b\n"1,234",x\n"5,678",y\n', { decimalComma: ['a'] });
    expect(forced.columns[0]).toEqual(['1.234', '5.678']);
  });
});

describe('numbers read once per column', () => {
  it('reads a decimal-comma column from its rewritten cells, not from the numbers its raw cells gave', async () => {
    // "1,500" reads as 1500 with a thousands comma: the raw column is read (and its numbers kept) before it is rewritten.
    const rows = Array.from({ length: 40 }, (_, i) => `${i === 0 ? '1,500' : `${i},5`};${i % 2}`);
    const t = await parseCsv(['price;y', ...rows].join('\n'));
    expect(t.reading?.decimalComma).toEqual(['price']);
    const raw = t.raw!.price!;
    const col = t.columns[t.headers.indexOf('price')]!;
    expect(col).not.toBe(raw);
    expect(numbersOf(raw)[0]).toBe(1500);
    expect(numbersOf(col)[0]).toBe(1.5);
    expect(detectColumns(t).find((c) => c.name === 'price')!.kind).toBe('numeric');
    const s = buildSchema(t, 'y', 'binary', [{ name: 'price', kind: 'numeric' }]);
    const e = encodeTraining(t, s);
    expect(Array.from(e.x.subarray(0, 3))).toEqual([1.5, 1.5, 2.5]);
  });
});

describe('dates', () => {
  it('finds the order of the parts', () => {
    expect(dateOrderOf(['2024-03-09', '2023-12-31 10:00'])).toBe('ymd');
    expect(dateOrderOf(['31/01/2024', '05/02/2024'])).toBe('dmy');
    expect(dateOrderOf(['01/31/2024', '02/05/2024'])).toBe('mdy');
    expect(dateOrderOf(['01/02/2024', '03/04/2024'])).toBe('mdy'); // unclear, slashes
    expect(dateOrderOf(['01.02.2024', '03.04.2024'])).toBe('dmy'); // unclear, dots
    expect(dateOrderOf(['hello', '2024-01-01'])).toBeNull();
    expect(dateOrderOf(['12', '13'])).toBeNull();
  });

  it('splits a date into its parts, Monday first', () => {
    expect(dateParts('2024-03-09', 'ymd')).toEqual({ year: 2024, month: 3, day: 9, weekday: 6 });
    expect(dateParts('09/03/2024', 'dmy')).toEqual({ year: 2024, month: 3, day: 9, weekday: 6 });
    expect(dateParts('03/09/2024', 'mdy')).toEqual({ year: 2024, month: 3, day: 9, weekday: 6 });
    expect(dateParts('2024-02-31', 'ymd')).toBeNull();
    expect(dateParts('nope', 'ymd')).toBeNull();
  });

  it('adds number columns for a date column and marks where they came from', async () => {
    const t = await parseCsv('when,y\n2024-03-09,1\n2023-12-25,2\n,3\n');
    expect(t.headers).toEqual(['when', 'y', 'when (year)', 'when (month)', 'when (day)', 'when (weekday)']);
    expect(t.columns[2]).toEqual(['2024', '2023', '']);
    expect(t.columns[5]).toEqual(['6', '1', '']);
    expect(t.derived).toEqual({ 'when (year)': 'when', 'when (month)': 'when', 'when (day)': 'when', 'when (weekday)': 'when' });
    const cols = detectColumns(t);
    expect(cols[0]).toMatchObject({ name: 'when', kind: 'skip' });
    expect(cols[2]).toMatchObject({ name: 'when (year)', kind: 'numeric', derivedFrom: 'when' });
  });

  it('a model remembers how its columns were read', async () => {
    const t = await parseCsv('when;size;y\n31/01/2024;3,5;1\n05/02/2024;4,25;2\n');
    const s = buildSchema(t, 'y', 'regression', [{ name: 'when (month)', kind: 'numeric' }, { name: 'size', kind: 'numeric' }]);
    expect(s.reading).toEqual({ decimalComma: ['size'], dates: { when: 'dmy' } });
    // A later file where nothing settles the order is read the same way.
    const later = await parseCsv('when;size\n01/02/2024;"1,234"\n', s.reading);
    expect(later.columns[later.headers.indexOf('when (month)')]).toEqual(['2']);
    expect(later.columns[1]).toEqual(['1.234']);
  });

  it('a file read for a model gets the model\'s readings and no others', async () => {
    const t = await parseCsv('a;when\n1,5;2024-01-02\n2,5;2024-02-03\n', {}, true);
    expect(t.headers).toEqual(['a', 'when']);
    expect(t.columns[0]).toEqual(['1,5', '2,5']);
  });

  it('a plain file stays a plain table', async () => {
    const t = await parseCsv('a,b\n1,x\n2,y\n');
    expect(t).toEqual({ headers: ['a', 'b'], columns: [['1', '2'], ['x', 'y']], rows: 2 });
  });
});
