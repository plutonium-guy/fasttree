// Turns the file the person chose into a CSV file, which is what the rest of the page reads.
// CSV and other text files pass through untouched. Excel and Parquet readers are fetched
// (from this site) only when such a file is chosen.

export class ImportError extends Error {}

function extension(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot < 0 ? '' : name.slice(dot + 1).toLowerCase();
}

/** True when the file has to be converted before it can be read. */
export function needsConversion(file: File): boolean {
  return ['xlsx', 'xlsm', 'xls', 'xlsb', 'ods', 'parquet', 'pq'].includes(extension(file.name));
}

/** The file's rows as a CSV file. It keeps the name the person knows it by. */
export async function toCsvFile(file: File): Promise<File> {
  const ext = extension(file.name);
  if (ext === 'xls' || ext === 'xlsb' || ext === 'ods') {
    throw new ImportError(`This kind of spreadsheet file (.${ext}) cannot be read here. In your spreadsheet program, save it as .xlsx or as CSV and try again.`);
  }
  if (ext === 'xlsx' || ext === 'xlsm') {
    const [{ readXlsx, sheetCsv, XlsxError }, { default: Papa }] = await Promise.all([import('./xlsx'), import('papaparse')]);
    try {
      const at: number[] = [];
      const rows = readXlsx(new Uint8Array(await file.arrayBuffer()), at);
      // Empty rows stay as blank lines: the page names rows by their number in the sheet.
      return new File([sheetCsv(rows, at, (r) => Papa.unparse(r, { newline: '\n' }))], file.name, { type: 'text/csv' });
    } catch (e) {
      throw new ImportError(e instanceof XlsxError ? e.message : 'This Excel file could not be read. Save it as CSV and try again.');
    }
  }
  if (ext === 'parquet' || ext === 'pq') {
    try {
      const { parquetToCsv } = await import('../filter/duck');
      return new File([(await parquetToCsv(file)) as BlobPart], file.name, { type: 'text/csv' });
    } catch (e) {
      throw new ImportError(e instanceof Error ? e.message : 'This Parquet file could not be read.');
    }
  }
  return file;
}
