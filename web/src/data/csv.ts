import Papa from 'papaparse';
import { parseNumber } from './detect';
import { applyReading, type Reading } from './reading';
import type { Made } from './recipe';

export interface Table {
  headers: string[];
  columns: string[][];
  rows: number;
  /** How the columns were read; set by `parseCsv`. */
  reading?: Reading;
  /** Decimal-comma columns as written in the file, by column name. */
  raw?: Record<string, string[]>;
  /** Columns made from a date column: their name -> the date column's name. */
  derived?: Record<string, string>;
  /** Columns worked out from others by the person's choice (see data/recipe.ts). */
  made?: Made[];
  /**
   * Where rows were left out (a filter, copies, far-off values): each row's place among the data
   * rows of the file the person chose, from 0. Absent: every row is still at its own place.
   */
  fileRow?: Int32Array;
}

export class CsvError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CsvError';
  }
}

function cleanHeaders(raw: string[]): string[] {
  const seen = new Map<string, number>();
  const used = new Set<string>();
  return raw.map((h, i) => {
    const base = h.trim() === '' ? `column_${i + 1}` : h.trim();
    let name = base;
    let n = seen.get(base) ?? 1;
    if (n > 1 || used.has(name)) {
      do {
        n = Math.max(n, 1) + 1;
        name = `${base}_${n}`;
      } while (used.has(name));
    }
    seen.set(base, n);
    used.add(name);
    return name;
  });
}

/**
 * Reads CSV text into a table. `hints` forces how the named columns are read (see `Reading`);
 * the other columns are decided from their own cells, unless `only` is set.
 */
export async function parseCsv(input: string | File, hints?: Partial<Reading>, only = false): Promise<Table> {
  let text = typeof input === 'string' ? input : await input.text();
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  // UTF-16 (Excel's "Unicode text") read as UTF-8 has a NUL after every ASCII character.
  if (text.includes('\u0000')) {
    throw new CsvError('This file is not saved as plain text. In your spreadsheet, choose “Save as CSV UTF-8” and try again.');
  }
  const result = Papa.parse<string[]>(text, {
    header: false,
    skipEmptyLines: 'greedy',
    delimiter: '',
    worker: false,
  });
  // An unclosed quote swallows the rest of the file into one cell: report it rather than load it.
  for (const err of result.errors) {
    if (err.code === 'MissingQuotes') {
      throw new CsvError(`Row ${(err.row ?? 0) + 1} has a quotation mark that is never closed.`);
    }
    if (err.code === 'InvalidQuotes') {
      throw new CsvError(`Row ${(err.row ?? 0) + 1} has a quotation mark in the wrong place.`);
    }
  }
  const data = result.data;
  if (data.length === 0) throw new CsvError('The file is empty.');
  const first = data[0]!;
  if (first.length < 2) throw new CsvError('The file needs at least two columns (found 1).');
  if (first.every((h) => h.trim() === '' || !Number.isNaN(parseNumber(h)))) {
    throw new CsvError('This file seems to have no header row. Add a first row with column names and try again.');
  }
  for (let r = 1; r < data.length; r++) {
    const row = data[r]!;
    if (row.length !== first.length) {
      throw new CsvError(
        `Row ${r + 1} has ${row.length} cells but the header has ${first.length}. Every row must have the same number of cells.`,
      );
    }
  }
  if (data.length < 2) throw new CsvError('The file has a header but no data rows.');
  const rows = data.length - 1;
  const columns: string[][] = first.map(() => new Array<string>(rows));
  for (let r = 0; r < rows; r++) {
    const row = data[r + 1]!;
    for (let c = 0; c < columns.length; c++) columns[c]![r] = row[c]!;
  }
  const table: Table = { headers: cleanHeaders(first), columns, rows };
  applyReading(table, hints, only);
  return table;
}
