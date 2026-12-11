import Papa from 'papaparse';

export interface Table {
  headers: string[];
  columns: string[][];
  rows: number;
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

export async function parseCsv(input: string | File): Promise<Table> {
  let text = typeof input === 'string' ? input : await input.text();
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  const result = Papa.parse<string[]>(text, {
    header: false,
    skipEmptyLines: true,
    delimiter: '',
    worker: false,
  });
  const data = result.data;
  if (data.length === 0) throw new CsvError('The file is empty.');
  const first = data[0]!;
  if (first.length < 2) throw new CsvError('The file needs at least two columns (found 1).');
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
  return { headers: cleanHeaders(first), columns, rows };
}
