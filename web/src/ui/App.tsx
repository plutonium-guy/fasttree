import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import type { Response } from '../worker/protocol';
import { WorkerClient } from '../worker/client';
import { ColumnsStep } from './ColumnsStep';
import { Advanced, Leaderboard } from './Leaderboard';
import { PredictStep } from './PredictStep';
import { initialState, reduce, stepOf, type AppState, type UiEvent } from './state';
import { TrainingPanel } from './TrainingPanel';
import { UploadStep } from './UploadStep';

export type Dispatch = (e: UiEvent) => void;

export function App() {
  const [state, setState] = useState<AppState>(initialState);
  const current = useRef<AppState>(initialState);
  const client = useRef<WorkerClient | null>(null);

  // Reduce against the latest state (not the last render's), then send what the transition asks for.
  // The client is created on first need as well as in the effect below: effects run after paint,
  // and a request sent before then (a very quick first upload) must not be dropped.
  const dispatch = useCallback(function dispatch(e: UiEvent | Response) {
    const next = reduce(current.current, e);
    current.current = next;
    for (const r of next.outbox) {
      client.current ??= new WorkerClient(dispatch);
      client.current.send(r);
    }
    setState(next);
  }, []);

  useEffect(() => {
    // Start the worker early so it is warm by the time the person picks a file.
    client.current ??= new WorkerClient(dispatch);
    return () => {
      client.current?.dispose();
      client.current = null;
    };
  }, [dispatch]);

  useEffect(() => {
    // A file dropped outside the drop boxes would otherwise make the browser open it and leave the page.
    const block = (e: DragEvent) => {
      // Leave a drop onto a file input alone, so the browser can fill it.
      if (e.target instanceof HTMLInputElement && e.target.type === 'file') return;
      e.preventDefault();
    };
    window.addEventListener('dragover', block);
    window.addEventListener('drop', block);
    return () => {
      window.removeEventListener('dragover', block);
      window.removeEventListener('drop', block);
    };
  }, []);

  const step = stepOf(state);

  return (
    <main class="page">
      <header class="page-header">
        <h1>fasttree</h1>
        <p class="lead">Teach a computer to predict one column of your spreadsheet from the others. No coding needed.</p>
      </header>

      {state.error !== null && (
        <div class="banner banner-error" role="alert" data-testid="error-banner">
          <p>{state.error}</p>
          <button type="button" class="link-button" onClick={() => dispatch({ type: 'dismissError' })}>
            Dismiss
          </button>
        </div>
      )}

      <UploadStep state={state} dispatch={dispatch} />
      {step !== 'upload' && <ColumnsStep state={state} dispatch={dispatch} />}
      {state.training !== null && <TrainingPanel state={state} dispatch={dispatch} />}
      {state.notice !== null && state.training === null && (
        <p class="banner banner-info" role="status">
          {state.notice}
        </p>
      )}
      {state.results.length > 0 && <Leaderboard state={state} />}
      {state.csv !== null && <Advanced state={state} />}
      <PredictStep state={state} dispatch={dispatch} />

      <footer class="page-footer">
        <p>
          Models are trained by the real XGBoost and LightGBM libraries, compiled to run inside this browser tab.
        </p>
        <p>
          <a href="./THIRD_PARTY_NOTICES.txt">Licences of the software included in this page</a>
        </p>
      </footer>
    </main>
  );
}
