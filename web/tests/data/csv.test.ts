import { describe, expect, it } from 'vitest';
import { CsvError, fileRowOf, parseCsv } from '../../src/data/csv';

const base = [['a', 'b'], ['1', 'x'], ['2', 'y'], ['3', 'z']];
const make = (d: string, nl = '\n') => base.map((r) => r.join(d)).join(nl) + nl;
const expected = { headers: ['a', 'b'], columns: [['1', '2', '3'], ['x', 'y', 'z']], rows: 3 };

describe('parseCsv', () => {
  it('parses a clean CSV', async () => {
    expect(await parseCsv(make(','))).toEqual(expected);
  });
  it('handles BOM', async () => {
    expect(await parseCsv('﻿' + make(','))).toEqual(expected);
  });
  it('handles CRLF', async () => {
    expect(await parseCsv(make(',', '\r\n'))).toEqual(expected);
  });
  it('handles semicolon and tab delimiters', async () => {
    expect(await parseCsv(make(';'))).toEqual(expected);
    expect(await parseCsv(make('\t'))).toEqual(expected);
  });
  it('handles quoted cells with delimiter and newline', async () => {
    const t = await parseCsv('a,b\n"a, b\nc",x\n2,y\n3,z\n');
    expect(t.rows).toBe(3);
    expect(t.columns[0]).toEqual(['a, b\nc', '2', '3']);
    expect(t.columns[1]).toEqual(['x', 'y', 'z']);
    const s = await parseCsv('a;b\n"a, b\nc";x\n2;y\n3;z\n');
    expect(s.columns[0]).toEqual(['a, b\nc', '2', '3']);
  });
  it('accepts a File', async () => {
    const f = new File([make(',')], 'd.csv', { type: 'text/csv' });
    expect(await parseCsv(f)).toEqual(expected);
  });
  it('renames empty and duplicate headers', async () => {
    const t = await parseCsv(',x,x,x\n1,2,3,4\n');
    expect(t.headers).toEqual(['column_1', 'x', 'x_2', 'x_3']);
  });
  it('ignores a trailing empty line', async () => {
    expect((await parseCsv(make(',') + '\n\n')).rows).toBe(3);
  });
  it('rejects header-only', async () => {
    await expect(parseCsv('a,b\n')).rejects.toThrow(CsvError);
    await expect(parseCsv('a,b\n')).rejects.toThrow(/no data rows/i);
  });
  it('rejects single column', async () => {
    await expect(parseCsv('a\n1\n2\n')).rejects.toThrow(CsvError);
    await expect(parseCsv('a\n1\n2\n')).rejects.toThrow(/at least two columns/i);
  });
  it('rejects ragged rows', async () => {
    await expect(parseCsv('a,b,c\n1,2,3\n4,5\n')).rejects.toThrow(CsvError);
    await expect(parseCsv('a,b,c\n1,2,3\n4,5\n')).rejects.toThrow(/row 3.*2 cells.*3/i);
  });
  it('rejects empty input', async () => {
    await expect(parseCsv('')).rejects.toThrow(CsvError);
  });
  it('ignores a trailing whitespace-only line', async () => {
    expect((await parseCsv(make(',') + '   \n')).rows).toBe(3);
    expect((await parseCsv(make(',') + ' \t \r\n\n')).rows).toBe(3);
  });
  it('reports a quotation mark that is never closed, naming the row', async () => {
    const text = 'a,b\n1,x\n2,"y\n3,z\n4,w\n';
    await expect(parseCsv(text)).rejects.toThrow(CsvError);
    await expect(parseCsv(text)).rejects.toThrow('Row 3 has a quotation mark that is never closed.');
  });
  it('reports a quotation mark in the wrong place, naming the row', async () => {
    await expect(parseCsv('a,b\n1,x\n2,"abc"d\n3,w\n')).rejects.toThrow('Row 3 has a quotation mark in the wrong place.');
  });
  it('reports a malformed quoted cell', async () => {
    await expect(parseCsv('a,b\n1,x\n2,"y"z\n3,w\n')).rejects.toThrow('Row 3 has a quotation mark in the wrong place.');
  });
  it('rejects a file that has no header row', async () => {
    const msg = 'This file seems to have no header row. Add a first row with column names and try again.';
    await expect(parseCsv('5.1,3.5,1\n4.9,3.0,0\n')).rejects.toThrow(CsvError);
    await expect(parseCsv('5.1,3.5,1\n4.9,3.0,0\n')).rejects.toThrow(msg);
    await expect(parseCsv('1,,2\n3,4,5\n')).rejects.toThrow(msg);
    await expect(parseCsv('-1,$5,45%\n3,4,5\n')).rejects.toThrow(msg);
  });
  it('accepts a header with at least one name among numbers', async () => {
    const t = await parseCsv('2019,2020,city\n1,2,x\n');
    expect(t.headers).toEqual(['2019', '2020', 'city']);
    expect((await parseCsv(',x\n1,2\n')).headers).toEqual(['column_1', 'x']);
  });
  it('rejects a UTF-16 file (NUL characters)', async () => {
    const utf16 = Array.from('a,b\n1,2\n', (c) => c + '\u0000').join('');
    const msg = 'This file is not saved as plain text. In your spreadsheet, choose “Save as CSV UTF-8” and try again.';
    await expect(parseCsv(utf16)).rejects.toThrow(CsvError);
    await expect(parseCsv(utf16)).rejects.toThrow(msg);
    const bytes = new Uint8Array([0xff, 0xfe, ...Array.from('a,b\n1,2\n', (c) => [c.charCodeAt(0), 0]).flat()]);
    await expect(parseCsv(new File([bytes], 'u16.csv'))).rejects.toThrow(msg);
  });
});

describe('row numbers in the file', () => {
  it('counts the blank lines it skips, so each row keeps its number as a spreadsheet shows it', async () => {
    const t = await parseCsv('\n\na,b\n1,x\n\n , \n2,"y\nz"\n3,w\n\n');
    expect(t.columns).toEqual([['1', '2', '3'], ['x', 'y\nz', 'w']]);
    // Lines 1–2 blank, names on 3, then rows on 4, 7 and 8 (a cell over two lines is one row).
    expect(Array.from({ length: t.rows }, (_, r) => fileRowOf(t, r))).toEqual([4, 7, 8]);
  });
  it('keeps nothing extra when no line was skipped before the last row', async () => {
    const t = await parseCsv('a,b\n1,x\n2,y\n\n\n');
    expect(t.fileRow).toBeUndefined();
    expect([fileRowOf(t, 0), fileRowOf(t, 1)]).toEqual([2, 3]);
  });
  it('names a row that does not have enough cells by its line', async () => {
    await expect(parseCsv('a,b\n1,x\n\n2\n')).rejects.toThrow(/^Row 4 has 1 cells/);
  });
});
