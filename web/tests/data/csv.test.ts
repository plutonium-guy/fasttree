import { describe, expect, it } from 'vitest';
import { CsvError, parseCsv } from '../../src/data/csv';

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
});
