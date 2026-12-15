import { beforeAll, describe, expect, it } from 'vitest';
import { unzipSync, strFromU8 } from 'fflate';
import { installDomParser } from './domShim';
import { isStoredAsNumber, safeSheetName, writeXlsx } from '../../src/import/xlsxWrite';
import { readXlsx, sheetCsv } from '../../src/import/xlsx';
import Papa from 'papaparse';
import { fileRowOf, parseCsv } from '../../src/data/csv';

beforeAll(installDomParser);

/** What the page reads back for a cell: a stored number reads as its canonical text. */
const same = (cell: string) => (isStoredAsNumber(cell) ? String(Number(cell)) : cell);

describe('writeXlsx', () => {
  it('reads back the same cells, with unicode, quotes and markup characters', async () => {
    const long = 'x'.repeat(30_000);
    const rows = [
      ['name', 'note', 'zip', 'tiny', 'prediction', 'probability'],
      ['Zoë 東京 😀', 'say "hi" & <b>bye</b> \'x\'', '01234', '1e-7', '245123.4567', '0.5'],
      ['  padded  ', 'line1\nline2', '12', '-3.50', '', '0.25'],
      ['true', long, '+5', '$5', '1234567890123456789', '1'],
    ];
    const back = readXlsx(await writeXlsx(rows, { highlight: ['prediction', 'probability'] }));
    expect(back).toEqual(rows.map((r) => r.map(same)));
    expect(back[1]![2]).toBe('01234');
    expect(back[1]![3]).toBe('1e-7');
    expect(back[3]![4]).toBe('1234567890123456789');
  });

  it('stores numbers as numbers, text inline, and leaves empty cells out', async () => {
    const files = unzipSync(await writeXlsx([['a', 'b', 'c'], ['1.50', 'x', ''], ['007', '2', '3']]));
    const sheet = strFromU8(files['xl/worksheets/sheet1.xml']!);
    expect(sheet).toContain('<v>1.50</v>');
    expect(sheet).toContain('<c r="A3" t="inlineStr"><is><t>007</t></is></c>');
    expect(sheet).not.toContain('r="C2"');
    expect(sheet).toContain('state="frozen"');
    expect(sheet).toContain('<autoFilter ref="A1:C3"/>');
    expect(Object.keys(files).sort()).toEqual(['[Content_Types].xml', '_rels/.rels', 'xl/_rels/workbook.xml.rels', 'xl/styles.xml', 'xl/workbook.xml', 'xl/worksheets/sheet1.xml']);
  });

  it('decides numbers like the page does, keeping codes as text', () => {
    for (const n of ['0', '12', '-3.5', '0.25', '1e-7', '1E5']) expect(isStoredAsNumber(n)).toBe(true);
    for (const t of ['01234', '+5', '$5', '45%', '1,234', 'NaN', '', '-0', '1234567890123456789', ' 5']) expect(isStoredAsNumber(t)).toBe(false);
  });

  it('makes a safe sheet name', () => {
    expect(safeSheetName('a[b]:c*d?e/f\\g')).toBe('a b c d e f g');
    expect(safeSheetName("'x'")).toBe('x');
    expect(safeSheetName('y'.repeat(50))).toHaveLength(31);
    expect(safeSheetName('')).toBe('Sheet1');
  });

  it('writes 200k rows of 25 columns', async () => {
    const rows: string[][] = [Array.from({ length: 25 }, (_, j) => `c${j}`)];
    for (let i = 0; i < 200_000; i++) rows.push(Array.from({ length: 25 }, (_, j) => (j % 3 === 0 ? `word ${i}` : String((i * 7 + j) / 100))));
    const t = performance.now();
    const bytes = await writeXlsx(rows);
    const ms = Math.round(performance.now() - t);
    console.log(`200k x 25: ${ms} ms, ${(bytes.length / 1e6).toFixed(1)} MB`);
    expect(bytes[0]).toBe(0x50);
    expect(bytes[1]).toBe(0x4b);
  }, 120_000);
});

describe('empty rows of a sheet', () => {
  it('are dropped, but every kept row keeps its number in the sheet through to the reader', async () => {
    const at: number[] = [];
    const rows = readXlsx(await writeXlsx([['a', 'b'], ['1', 'x'], ['', ''], ['', ''], ['2', 'y'], ['', ''], ['3', 'z']]), at);
    expect(rows).toEqual([['a', 'b'], ['1', 'x'], ['2', 'y'], ['3', 'z']]);
    expect(at).toEqual([1, 2, 5, 7]);
    const t = await parseCsv(sheetCsv(rows, at, (r) => Papa.unparse(r, { newline: '\n' })));
    expect(t.columns).toEqual([['1', '2', '3'], ['x', 'y', 'z']]);
    expect([0, 1, 2].map((r) => fileRowOf(t, r))).toEqual([2, 5, 7]);
  });
  it('writes the plain CSV when no row was empty', () => {
    expect(sheetCsv([['a', 'b'], ['1', 'x']], [1, 2], (r) => r.map((x) => x.join(',')).join('\n'))).toBe('a,b\n1,x');
  });
});
