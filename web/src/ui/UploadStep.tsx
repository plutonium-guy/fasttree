import type { ComponentChildren } from 'preact';
import { useState } from 'preact/hooks';
import type { Dispatch } from './App';
import type { AppState } from './state';

interface DropZoneProps {
  id: string;
  testId: string;
  label: string;
  disabled: boolean;
  onFile: (f: File) => void;
  children?: ComponentChildren;
}

/** A labelled file input, plus drag-and-drop of a file anywhere on the zone. */
export function DropZone({ id, testId, label, disabled, onFile, children }: DropZoneProps) {
  const [over, setOver] = useState(false);
  return (
    <div
      class={`drop-zone${over ? ' drop-over' : ''}${disabled ? ' drop-disabled' : ''}`}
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
      <label for={id} class="drop-label">
        {label}
      </label>
      <input
        id={id}
        type="file"
        accept=".csv,text/csv,text/plain"
        data-testid={testId}
        disabled={disabled}
        onChange={(e) => {
          const input = e.currentTarget;
          const f = input.files?.[0];
          if (f) onFile(f);
          input.value = ''; // so choosing the same file again still fires
        }}
      />
      <p class="hint">…or drag a CSV file onto this box.</p>
      {children}
    </div>
  );
}

export function UploadStep({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const { csv, busy } = state;
  return (
    <section class="step" aria-labelledby="step-upload">
      <h2 id="step-upload">
        <span class="step-number">1</span> Your data
      </h2>
      <p class="hint">
        A CSV file: a spreadsheet saved as “comma-separated values”, with column names in the first row. Excel, Numbers
        and Google Sheets can all save one.
      </p>
      <DropZone
        id="csv-input"
        testId="csv-input"
        label="Choose a CSV file"
        disabled={busy !== null || state.training !== null}
        onFile={(file) => dispatch({ type: 'csvChosen', file })}
      />
      <p class="privacy">Your data never leaves this computer: everything happens inside this browser tab.</p>
      <div aria-live="polite">
        {busy === 'csv' && <p class="status">Reading {state.fileName}…</p>}
        {csv && (
          <p class="status">
            <strong>{state.fileName}</strong>: {csv.rows.toLocaleString('en-US')} rows,{' '}
            {csv.headers.length.toLocaleString('en-US')} columns
          </p>
        )}
        {csv?.warning && <p class="warning">{csv.warning}</p>}
      </div>
    </section>
  );
}
