// Builds the Excel file of the answers away from the page, so a file of a hundred thousand rows
// does not freeze it: the CSV text comes in, the finished .xlsx bytes go back (moved, not copied).
import Papa from 'papaparse';
import { writeXlsx } from './xlsxWrite';

export interface XlsxJob {
  csv: string;
  sheetName: string;
  /** Header names to mark; `prefix` marks every header that starts with it (a forecast's columns). */
  highlight?: readonly string[];
  prefix?: string;
}
export type XlsxReply = { type: 'done'; bytes: Uint8Array } | { type: 'error'; message: string };

self.onmessage = async (event: MessageEvent<XlsxJob>) => {
  const job = event.data;
  try {
    const rows = Papa.parse<string[]>(job.csv, { skipEmptyLines: true }).data;
    const highlight = job.highlight ?? (job.prefix !== undefined ? (rows[0] ?? []).filter((h) => h.startsWith(job.prefix!)) : []);
    const bytes = await writeXlsx(rows, { sheetName: job.sheetName, highlight });
    (self as unknown as Worker).postMessage({ type: 'done', bytes } satisfies XlsxReply, [bytes.buffer]);
  } catch (e) {
    (self as unknown as Worker).postMessage({ type: 'error', message: e instanceof Error ? e.message : 'The Excel file could not be made. Download the CSV instead.' } satisfies XlsxReply);
  }
};
