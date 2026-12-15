// A small reader for Excel workbooks (.xlsx): the first sheet's cells as rows of text.
// An .xlsx file is a zip of XML files. Only what a table of data needs is read: text, numbers,
// true/false and dates. Formulas give their last saved result. Runs on the page (it needs DOMParser).
import { unzipSync, strFromU8 } from 'fflate';

export class XlsxError extends Error {}

type Files = Record<string, Uint8Array>;

function xml(files: Files, path: string): Document | null {
  const bytes = files[path];
  if (!bytes) return null;
  return new DOMParser().parseFromString(strFromU8(bytes), 'application/xml');
}

const all = (node: Document | Element, tag: string): Element[] => Array.from(node.getElementsByTagNameNS('*', tag));

/** Number formats Excel ships with that show a date or a time. */
const BUILT_IN_DATES = new Set([14, 15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 45, 46, 47, 50, 51, 52, 53, 54, 55, 56, 57, 58]);

/** A format code shows a date when it has day, month, year or time letters outside quotes and brackets. */
function isDateFormat(code: string): boolean {
  const bare = code.replace(/"[^"]*"/g, '').replace(/\[[^\]]*\]/g, '').replace(/\\./g, '');
  return /[dmyhs]/i.test(bare) && !/general/i.test(bare);
}

/** For each cell style, whether it shows a date. */
function dateStyles(files: Files): boolean[] {
  const doc = xml(files, 'xl/styles.xml');
  if (!doc) return [];
  const custom = new Map<number, string>();
  for (const f of all(doc, 'numFmt')) custom.set(Number(f.getAttribute('numFmtId')), f.getAttribute('formatCode') ?? '');
  const xfs = all(doc, 'cellXfs')[0];
  if (!xfs) return [];
  return all(xfs, 'xf').map((xf) => {
    const id = Number(xf.getAttribute('numFmtId') ?? 0);
    const code = custom.get(id);
    return code !== undefined ? isDateFormat(code) : BUILT_IN_DATES.has(id);
  });
}

function sharedStrings(files: Files): string[] {
  const doc = xml(files, 'xl/sharedStrings.xml');
  if (!doc) return [];
  return all(doc, 'si').map(textOf);
}

/** The text of a string item: its runs joined, phonetic hints left out. */
function textOf(item: Element): string {
  let out = '';
  for (const t of all(item, 't')) {
    if (t.parentElement?.localName === 'rPh') continue;
    out += t.textContent ?? '';
  }
  return out;
}

/** The path of the first sheet inside the zip. */
function firstSheetPath(files: Files): string {
  const book = xml(files, 'xl/workbook.xml');
  const rels = xml(files, 'xl/_rels/workbook.xml.rels');
  const sheet = book ? all(book, 'sheet')[0] : undefined;
  const id = sheet?.getAttributeNS('http://schemas.openxmlformats.org/officeDocument/2006/relationships', 'id') ?? sheet?.getAttribute('r:id');
  if (rels && id) {
    const rel = all(rels, 'Relationship').find((r) => r.getAttribute('Id') === id);
    const target = rel?.getAttribute('Target');
    if (target) return target.startsWith('/') ? target.slice(1) : `xl/${target}`;
  }
  return 'xl/worksheets/sheet1.xml';
}

/** Column letters (`A`, `AB`) of a cell reference as a 0-based index. */
function columnIndex(ref: string): number {
  let n = 0;
  for (const ch of ref) {
    const code = ch.charCodeAt(0);
    if (code < 65 || code > 90) break;
    n = n * 26 + (code - 64);
  }
  return n - 1;
}

const pad = (n: number) => String(n).padStart(2, '0');

/** An Excel day number as `2024-03-09`, with the time when it has one. */
export function serialToDate(serial: number, date1904: boolean): string {
  // Day 0 is 1899-12-30 (so that Excel's made-up 29 February 1900 lines up), or 1904-01-01.
  const epoch = date1904 ? Date.UTC(1904, 0, 1) : Date.UTC(1899, 11, 30);
  const ms = Math.round(serial * 86_400_000);
  const d = new Date(epoch + ms);
  const day = `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
  if (ms % 86_400_000 === 0) return day;
  return `${day} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
}

/**
 * The first sheet of an .xlsx file as rows of text cells, every row as wide as the widest. Empty rows
 * are dropped; `at`, when given, receives each kept row's number in the sheet (from 1).
 */
export function readXlsx(bytes: Uint8Array, at?: number[]): string[][] {
  let files: Files;
  try {
    files = unzipSync(bytes);
  } catch {
    throw new XlsxError('This file is not a readable Excel workbook. Save it again as .xlsx or as CSV and retry.');
  }
  const sheet = xml(files, firstSheetPath(files));
  if (!sheet) throw new XlsxError('This Excel file has no sheet that can be read. Save it as CSV and retry.');
  const strings = sharedStrings(files);
  const isDate = dateStyles(files);
  const book = xml(files, 'xl/workbook.xml');
  const pr = book ? all(book, 'workbookPr')[0] : undefined;
  const date1904 = pr?.getAttribute('date1904') === '1' || pr?.getAttribute('date1904') === 'true';

  const rows: string[][] = [];
  let width = 0;
  let number = 0;
  for (const row of all(sheet, 'row')) {
    const r = Number(row.getAttribute('r'));
    number = Number.isInteger(r) && r > number ? r : number + 1;
    const cells: string[] = [];
    let next = 0;
    for (const c of all(row, 'c')) {
      const ref = c.getAttribute('r');
      const at = ref ? columnIndex(ref) : next;
      next = at + 1;
      const type = c.getAttribute('t') ?? 'n';
      const v = all(c, 'v')[0]?.textContent ?? '';
      let text = '';
      if (type === 's') text = strings[Number(v)] ?? '';
      else if (type === 'inlineStr') text = textOf(c);
      else if (type === 'str') text = v;
      else if (type === 'b') text = v === '1' ? 'true' : 'false';
      else if (type === 'e') text = '';
      else if (v !== '') {
        const n = Number(v);
        if (!Number.isFinite(n)) text = v;
        else if (isDate[Number(c.getAttribute('s') ?? -1)]) text = serialToDate(n, date1904);
        else text = String(n);
      }
      while (cells.length < at) cells.push('');
      cells[at] = text;
    }
    if (cells.some((x) => x.trim() !== '')) {
      rows.push(cells);
      at?.push(number);
      width = Math.max(width, cells.length);
    }
  }
  if (rows.length === 0) throw new XlsxError('The first sheet of this Excel file is empty.');
  for (const r of rows) while (r.length < width) r.push('');
  return rows;
}

/**
 * The rows as CSV text, with a blank line for each empty row of the sheet before them, so that the
 * reader can still tell every row's number in the sheet. `at` as `readXlsx` gives it.
 */
export function sheetCsv(rows: string[][], at: number[], unparse: (rows: string[][]) => string): string {
  if (at.length !== rows.length || at.every((n, i) => n === i + 1)) return unparse(rows);
  const out: string[] = [];
  let last = 0;
  rows.forEach((row, i) => {
    for (let n = last + 1; n < at[i]!; n++) out.push('');
    out.push(unparse([row]));
    last = at[i]!;
  });
  return out.join('\n');
}
