import type { ComponentChildren } from 'preact';
import { useState } from 'preact/hooks';
import { Ask } from './Ask';
import type { Dispatch } from './App';
import { DATA_ACCEPT, chooseFile } from './open';
import { Icon } from './icons';
import { EXAMPLES } from './sample';
import { rowsLabel, type AppState } from './state';

interface FilePickerProps {
  id: string;
  testId: string;
  disabled: boolean;
  accept?: string;
  onFile: (f: File) => void;
  class?: string;
  children: ComponentChildren;
}

/** A file input drawn as a button: the input itself is hidden from sight but still takes keyboard focus. */
export function FilePicker({ id, testId, disabled, accept = DATA_ACCEPT, onFile, class: cls = 'button', children }: FilePickerProps) {
  return (
    <span class={`file-picker${disabled ? ' is-disabled' : ''}`}>
      <input
        id={id}
        type="file"
        class="visually-hidden"
        accept={accept}
        data-testid={testId}
        disabled={disabled}
        onChange={(e) => {
          const input = e.currentTarget;
          const f = input.files?.[0];
          if (f) onFile(f);
          input.value = ''; // so choosing the same file again still fires
        }}
      />
      <label for={id} class={cls}>
        {children}
      </label>
    </span>
  );
}

interface DropZoneProps {
  disabled: boolean;
  onFile: (f: File) => void;
  class?: string;
  children: ComponentChildren;
}

/** An area a file can be dragged onto. */
export function DropZone({ disabled, onFile, class: cls = '', children }: DropZoneProps) {
  const [over, setOver] = useState(false);
  return (
    <div
      class={`drop-zone ${cls}${over ? ' drop-over' : ''}${disabled ? ' drop-disabled' : ''}`}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const f = e.dataTransfer?.files[0];
        if (f && !disabled) onFile(f);
      }}
    >
      {children}
    </div>
  );
}

/** What the page does, drawn as the thing itself: a table whose last column is partly unknown. */
function Idea() {
  const rows: [string, string, string, string | null][] = [
    ['84', 'Lyon', 'yes', '311,000'],
    ['52', 'Porto', 'no', '121,500'],
    ['140', 'Leeds', 'yes', '402,300'],
    ['67', 'Turin', 'no', null],
    ['96', 'Lyon', 'no', null],
  ];
  return (
    <figure class="idea">
      <table aria-hidden="true">
        <thead>
          <tr>
            <th>size</th>
            <th>city</th>
            <th>garden</th>
            <th class="is-target">price</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <td>{r[0]}</td>
              <td>{r[1]}</td>
              <td>{r[2]}</td>
              <td class={`is-target${r[3] === null ? ' is-unknown' : ''}`}>{r[3] ?? '?'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <figcaption>It learns from the rows where the answer is known, then fills in the ones where it is not.</figcaption>
    </figure>
  );
}

/** The first screen: nothing loaded yet. */
export function Start({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const reading = state.busy === 'csv' || state.busy === 'import';
  const disabled = state.busy !== null || state.training !== null;
  const choose = (file: File) => void chooseFile(dispatch, file, 'data');
  return (
    <section class="start" aria-labelledby="start-title">
      <div class="start-words">
        <h1 id="start-title">Predict any column of your spreadsheet.</h1>
        <p class="lead">
          Give this page a CSV or Excel file and click the column you want predicted. It trains a model for you, with no code,
          and your data never leaves this computer.
        </p>
      </div>
      <DropZone disabled={disabled} onFile={choose} class="start-drop">
        <FilePicker id="csv-input" testId="csv-input" disabled={disabled} onFile={choose} class="button primary big">
          Choose a CSV or Excel file
        </FilePicker>
        <p class="hint">or drag one onto this box</p>
        <p class="status" aria-live="polite">
          {reading ? `Reading ${state.fileName}…` : ''}
        </p>
      </DropZone>
      <Idea />
      <div class="examples">
        <h2>No file at hand? Try one of these</h2>
        <ul>
          {EXAMPLES.map((x) => (
            <li key={x.id}>
              <button type="button" data-testid={x.id === 'homes' ? 'sample-button' : `sample-${x.id}`} disabled={disabled} onClick={() => choose(x.file())}>
                <span class="example-title">{x.title}</span>
                <span class="example-asks">{x.asks}</span>
              </button>
            </li>
          ))}
        </ul>
      </div>
      <p class="hint start-note">
        The first row must hold the column names. Excel files (.xlsx) use their first sheet; CSV and Parquet files
        work too.
      </p>
    </section>
  );
}

/** One line about the loaded file, with a way to swap it. */
export function DataBar({ state, dispatch, kept }: { state: AppState; dispatch: Dispatch; kept: boolean }) {
  const csv = state.csv;
  const [asking, setAsking] = useState(false);
  if (!csv) return null;
  const disabled = state.busy !== null || state.training !== null;
  return (
    <section class="data-bar" aria-label="Your data">
      <p class="data-bar-text" aria-live="polite">
        <strong>{state.fileName}</strong>
        <span>
          {rowsLabel(state)}, {csv.headers.length.toLocaleString('en-US')} columns
        </span>
        {(state.busy === 'csv' || state.busy === 'import') && <span class="hint">Reading…</span>}
      </p>
      <FilePicker
        id="csv-input"
        testId="csv-input"
        disabled={disabled}
        onFile={(file) => void chooseFile(dispatch, file, 'data')}
        class="button small open-file"
      >
        <Icon name="plus" /> Open another file
      </FilePicker>
      <button type="button" class="small" data-testid="start-over" disabled={disabled} onClick={() => setAsking(true)}>
        Start over
      </button>
      {asking && (
        <Ask
          testId="start-over-ask"
          title="Start over?"
          text={`This puts away “${state.fileName}”${state.runs.length > 0 ? ` and the ${state.runs.length === 1 ? 'model' : `${state.runs.length} models`} made from it` : ''}. You can undo it until you open another file or close the page.`}
          yes="Start over"
          no="Keep working"
          onNo={() => setAsking(false)}
          onYes={() => {
            setAsking(false);
            dispatch({ type: 'startOver' });
          }}
        />
      )}
      {kept && (
        <p class="hint data-bar-note" data-testid="kept-note">
          Kept in this browser until you start over.
        </p>
      )}
      {csv.warning && <p class="warning">{csv.warning}</p>}
    </section>
  );
}
