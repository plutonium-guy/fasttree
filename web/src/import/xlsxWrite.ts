// A small writer for Excel workbooks (.xlsx): one sheet, a bold header row, numbers stored as
// numbers and everything else as text. The zip is built piece by piece so a few hundred
// thousand rows do not need one giant string. Opens in Excel, LibreOffice and Google Sheets.
import { strToU8, zipSync } from 'fflate';
import { parseNumber } from '../data/detect';

export interface XlsxOptions {
  sheetName?: string;
  /** Header names to mark with a light fill (the columns the model filled in). */
  highlight?: readonly string[];
  /** Called now and then with the share of rows written; also the chance to let the page breathe. */
  onProgress?: (done: number, total: number) => void;
}

const MAX_ROWS = 1_048_576;
const MAX_COLS = 16_384;
const MAX_TEXT = 32_767;
/** Rows written between two pauses that let the page draw. */
const PAUSE_EVERY = 20_000;
const MAX_DECIMALS = 6;

/** A sheet name Excel accepts: at most 31 letters, none of [ ] : * ? / \, no quote at either end. */
export function safeSheetName(name: string | undefined): string {
  const s = (name ?? '').replace(/[[\]:*?/\\]/g, ' ').replace(/\s+/g, ' ').trim().replace(/^'+|'+$/g, '').slice(0, 31).trim();
  return s === '' ? 'Sheet1' : s;
}

/** Plain decimal or exponent number as the file itself wrote it: no leading zeros, no signs but a minus. */
const PLAIN = /^-?(?:0|[1-9]\d*)(?:\.(\d+))?(?:[eE][+-]?\d+)?$/;

/** The cell is a number worth storing as one: what the page reads as a number and that loses nothing (ZIP "01234" stays text). */
export function isStoredAsNumber(cell: string): boolean {
  const m = PLAIN.exec(cell);
  if (!m || cell === '-0') return false;
  // Excel keeps 15 significant digits; longer ones (IDs, card numbers) stay text.
  const digits = cell.replace(/[eE].*$/, '').replace(/[-.]/g, '').replace(/^0+/, '');
  if (digits.length > 15) return false;
  return Number.isFinite(parseNumber(cell));
}

const BAD_XML = /[\u0000-\u0008\u000B\u000C\u000E-\u001F￾￿]/g;
const NEEDS_ESCAPE = /[&<>\r]/;
function esc(s: string): string {
  if (BAD_XML.test(s)) s = s.replace(BAD_XML, '');
  BAD_XML.lastIndex = 0;
  return NEEDS_ESCAPE.test(s) ? s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/\r/g, '&#13;') : s;
}

const letters: string[] = [];
function colName(i: number): string {
  let s = letters[i];
  if (s === undefined) {
    s = '';
    for (let n = i + 1; n > 0; n = Math.floor((n - 1) / 26)) s = String.fromCharCode(65 + ((n - 1) % 26)) + s;
    letters[i] = s;
  }
  return s;
}

// Cell styles (positions in cellXfs): 0 plain, 1 header, 2 header of a column the model filled in,
// 3 percent, 4.. numbers with 1..6 decimals kept.
const S_HEAD = 1;
const S_HEAD_ADDED = 2;
const S_PERCENT = 3;
const S_DECIMALS = 4;

const STYLES = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><numFmts count="${MAX_DECIMALS}">${Array.from({ length: MAX_DECIMALS }, (_, i) => `<numFmt numFmtId="${164 + i}" formatCode="0.${'0'.repeat(i + 1)}"/>`).join('')}</numFmts><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="${S_DECIMALS + MAX_DECIMALS}"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/><xf numFmtId="9" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>${Array.from({ length: MAX_DECIMALS }, (_, i) => `<xf numFmtId="${164 + i}" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>`).join('')}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>`;

const head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n';
const CONTENT_TYPES = `${head}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>`;
const ROOT_RELS = `${head}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>`;
const BOOK_RELS = `${head}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>`;

/** Probabilities are shown as percent. */
const SHARE = /^(probability|chance of )/;

/**
 * The rows (first row = column names) as an .xlsx file. Numbers the file wrote plainly become
 * numbers; leading zeros, signs, currency and the like stay text exactly as written.
 */
export async function writeXlsx(rows: readonly (readonly string[])[], opts: XlsxOptions = {}): Promise<Uint8Array> {
  const header = rows[0] ?? [];
  const width = rows.reduce((w, r) => Math.max(w, r.length), 0);
  if (rows.length > MAX_ROWS) throw new Error(`An Excel sheet holds at most ${MAX_ROWS.toLocaleString('en-US')} rows; this file has ${rows.length.toLocaleString('en-US')}. Download it as CSV instead.`);
  if (width > MAX_COLS) throw new Error('An Excel sheet holds at most 16,384 columns. Download it as CSV instead.');
  const added = new Set(opts.highlight ?? []);
  const lastRef = `${colName(Math.max(width, 1) - 1)}${Math.max(rows.length, 1)}`;

  // Per column: widest text (from the first rows), and how many decimals the numbers keep.
  const sample = Math.min(rows.length, 1000);
  const chars = new Array<number>(width).fill(8);
  const decimals = new Array<number>(width).fill(0);
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]!;
    for (let j = 0; j < r.length; j++) {
      const cell = r[j]!;
      if (i < sample) {
        // A header with a filter button needs room for the arrow.
        const len = cell.length + (i === 0 ? 3 : 1);
        if (len > chars[j]!) chars[j] = len;
      }
      if (i > 0 && cell !== '' && decimals[j]! >= 0) {
        const m = PLAIN.exec(cell);
        if (m?.[1] !== undefined && !/[eE]/.test(cell)) {
          if (m[1].length > decimals[j]!) decimals[j] = m[1].length;
        }
      }
    }
  }
  const isShare = header.map((h) => SHARE.test(h));
  const cols = Array.from({ length: width }, (_, j) => `<col min="${j + 1}" max="${j + 1}" width="${Math.min(60, chars[j]! + 2)}" customWidth="1"/>`).join('');

  const small: Record<string, Uint8Array> = {
    '[Content_Types].xml': strToU8(CONTENT_TYPES),
    '_rels/.rels': strToU8(ROOT_RELS),
    'xl/workbook.xml': strToU8(
      `${head}<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="${esc(safeSheetName(opts.sheetName)).replace(/"/g, '&quot;')}" sheetId="1" r:id="rId1"/></sheets></workbook>`,
    ),
    'xl/_rels/workbook.xml.rels': strToU8(BOOK_RELS),
    'xl/styles.xml': strToU8(STYLES),
  };
  // The sheet is turned into bytes piece by piece, so no single giant string is ever built.
  const out: Uint8Array[] = [];
  const sheet = (text: string, _final = false) => {
    out.push(strToU8(text));
  };
  sheet(
    `${head}<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><dimension ref="A1:${lastRef}"/><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/><selection pane="bottomLeft" activeCell="A2" sqref="A2"/></sheetView></sheetViews><sheetFormatPr defaultRowHeight="15"/><cols>${cols}</cols><sheetData>`,
  );

  let buf = '';
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]!;
    const n = i + 1;
    buf += `<row r="${n}">`;
    for (let j = 0; j < r.length; j++) {
      let cell = r[j]!;
      if (cell === '') continue;
      const ref = colName(j) + n;
      if (i === 0) {
        buf += `<c r="${ref}" s="${added.has(cell) ? S_HEAD_ADDED : S_HEAD}" t="inlineStr"><is><t>${esc(cell)}</t></is></c>`;
      } else if (isStoredAsNumber(cell)) {
        const d = decimals[j]!;
        const style = isShare[j] ? S_PERCENT : d > 0 && d <= MAX_DECIMALS ? S_DECIMALS + d - 1 : 0;
        buf += `<c r="${ref}"${style ? ` s="${style}"` : ''}><v>${cell}</v></c>`;
      } else {
        if (cell.length > MAX_TEXT) cell = cell.slice(0, MAX_TEXT);
        buf += `<c r="${ref}" t="inlineStr"><is><t${/^\s|\s$|\n/.test(cell) ? ' xml:space="preserve"' : ''}>${esc(cell)}</t></is></c>`;
      }
    }
    buf += '</row>';
    if (n % 2000 === 0) {
      sheet(buf);
      buf = '';
    }
    if (n % PAUSE_EVERY === 0) {
      opts.onProgress?.(n, rows.length);
      await new Promise<void>((resolve) => setTimeout(resolve));
    }
  }
  sheet(`${buf}</sheetData>${rows.length > 1 && width > 0 ? `<autoFilter ref="A1:${lastRef}"/>` : ''}</worksheet>`, true);
  const size = out.reduce((n, c) => n + c.length, 0);
  const xml = new Uint8Array(size);
  let at = 0;
  for (const c of out) {
    xml.set(c, at);
    at += c.length;
  }
  out.length = 0;
  // Sheet first in the zip's eyes does not matter; the content types file comes first.
  return zipSync({ ...small, 'xl/worksheets/sheet1.xml': [xml, { level: 1 }] }, { level: 6 });
}
