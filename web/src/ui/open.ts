// What happens when the person hands the page a file: Excel and Parquet files are turned into
// CSV first, then the file goes on as the data to learn from or the rows to predict.
import { ImportError, needsConversion, toCsvFile } from '../import/toCsv';
import type { UiEvent } from './state';

export async function chooseFile(dispatch: (e: UiEvent) => void, file: File, purpose: 'data' | 'predict', reasons = false): Promise<void> {
  const go = (f: File) =>
    dispatch(purpose === 'data' ? { type: 'csvChosen', file: f } : { type: 'predictFileChosen', file: f, ...(reasons ? { reasons: true } : {}) });
  if (!needsConversion(file)) {
    go(file);
    return;
  }
  dispatch({ type: 'importing', name: file.name, purpose });
  try {
    go(await toCsvFile(file));
  } catch (e) {
    dispatch({ type: 'importFailed', message: e instanceof ImportError ? e.message : 'That file could not be read.' });
  }
}

/** File kinds the page can open. */
export const DATA_ACCEPT = '.csv,.tsv,.txt,.xlsx,.xlsm,.parquet,text/csv,text/plain';
