import type { ComponentChildren } from 'preact';
import { useState } from 'preact/hooks';
import type { Dispatch } from './App';
import { sampleFile } from './sample';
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
export function FilePicker({ id, testId, disabled, accept = '.csv,text/csv,text/plain', onFile, class: cls = 'button', children }: FilePickerProps) {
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
  const reading = state.busy === 'csv';
  const disabled = state.busy !== null || state.training !== null;
  const choose = (file: File) => dispatch({ type: 'csvChosen', file });
  return (
    <section class="start" aria-labelledby="start-title">
      <div class="start-words">
        <h1 id="start-title">Predict any column of your spreadsheet.</h1>
        <p class="lead">
          Give this page a CSV file and click the column you want predicted. It trains a model for you, with no code,
          and your data never leaves this computer.
        </p>
      </div>
      <DropZone disabled={disabled} onFile={choose} class="start-drop">
        <FilePicker id="csv-input" testId="csv-input" disabled={disabled} onFile={choose} class="button primary big">
          Choose a CSV file
        </FilePicker>
        <p class="hint">or drag one onto this box</p>
        <p class="start-alt">
          No file at hand?{' '}
          <button type="button" class="link-button" data-testid="sample-button" disabled={disabled} onClick={() => choose(sampleFile())}>
            Try it with example data
          </button>
        </p>
        <p class="status" aria-live="polite">
          {reading ? `Reading ${state.fileName}…` : ''}
        </p>
      </DropZone>
      <Idea />
      <p class="hint start-note">
        A CSV is a spreadsheet saved as plain text, with the column names in the first row. Excel, Numbers and Google
        Sheets can all save one.
      </p>
    </section>
  );
}

/** One line about the loaded file, with a way to swap it. */
export function DataBar({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  if (!csv) return null;
  const disabled = state.busy !== null || state.training !== null;
  return (
    <section class="data-bar" aria-label="Your data">
      <p class="data-bar-text" aria-live="polite">
        <strong>{state.fileName}</strong>
        <span>
          {rowsLabel(state)}, {csv.headers.length.toLocaleString('en-US')} columns
        </span>
        {state.busy === 'csv' && <span class="hint">Reading…</span>}
      </p>
      <FilePicker
        id="csv-input"
        testId="csv-input"
        disabled={disabled}
        onFile={(file) => dispatch({ type: 'csvChosen', file })}
        class="button small"
      >
        Use another file
      </FilePicker>
      {csv.warning && <p class="warning">{csv.warning}</p>}
    </section>
  );
}
