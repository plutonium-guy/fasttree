import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import type { Response } from '../worker/protocol';
import { WorkerClient } from '../worker/client';
import { Results } from './Leaderboard';
import { PredictStep } from './PredictStep';
import { DataPanel, GraphsPanel, ModelPanel } from './Setup';
import { Sidebar } from './Sidebar';
import { loadSession, saveSession } from './session';
import { canTrain, initialState, reduce, sessionToSave, type AppState, type UiEvent } from './state';
import { TrainingPanel } from './TrainingPanel';
import { Start } from './UploadStep';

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

  // Carry on where the last visit stopped, and keep what is on screen for the next one.
  const restored = useRef(false);
  const [kept, setKept] = useState(false);
  useEffect(() => {
    void loadSession().then((saved) => {
      restored.current = true;
      if (saved) dispatch({ type: 'sessionRestored', saved });
    });
  }, [dispatch]);
  const toSave = sessionToSave(state);
  const settled = state.busy === null && state.training === null;
  useEffect(() => {
    if (!restored.current || !settled) return;
    // Forgetting happens at once; saving waits a moment for the changes to settle.
    if (toSave === null) {
      void saveSession(null).then(() => setKept(false));
      return;
    }
    const timer = setTimeout(() => void saveSession(toSave).then(setKept), 300);
    return () => clearTimeout(timer);
    // Saved again when any kept part changes; the object itself is new on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settled, toSave?.source, toSave?.current, toSave?.filter, toSave?.target, toSave?.task, toSave?.checked, toSave?.kinds, toSave?.effort, toSave?.models, state.csv, toSave?.also, toSave?.balance, toSave?.forecast, toSave?.rules, toSave?.testBy]);

  // After a model is trained the choices are put away; this brings them back to train again.
  const [revising, setRevising] = useState(false);
  const training = state.training !== null;
  const hasResults = state.results.length > 0;
  useEffect(() => {
    if (training) setRevising(false);
  }, [training]);
  useEffect(() => {
    // The choices reappear below the results: bring them into view.
    if (revising) document.getElementById('step-columns')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [revising]);

  const hasModel = hasResults || (state.useLoaded && state.loadedModel !== null);
  const showSetup = state.csv !== null && !training && (!hasResults || revising);

  // Ctrl or Cmd with Enter trains, wherever the person is on the page.
  useEffect(() => {
    if (!showSetup) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Enter' || !(e.ctrlKey || e.metaKey) || e.repeat || !canTrain(current.current)) return;
      e.preventDefault();
      dispatch({ type: 'trainPressed' });
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showSetup, dispatch]);

  return (
    <div class="shell">
    <Sidebar state={state} dispatch={dispatch} kept={kept} choosing={showSetup} />
    <main class="page">

      {state.error !== null && (
        <div class="banner banner-error" role="alert" data-testid="error-banner">
          <p>{state.error}</p>
          <button type="button" class="link-button" onClick={() => dispatch({ type: 'dismissError' })}>
            Dismiss
          </button>
        </div>
      )}

      {state.csv === null && <Start state={state} dispatch={dispatch} />}
      {training && <TrainingPanel state={state} dispatch={dispatch} />}
      {training && <DataPanel state={state} dispatch={dispatch} />}
      {state.notice !== null && !training && (
        <p class="banner banner-info" role="status">
          {state.notice}
        </p>
      )}
      {hasResults && !training && <Results state={state} dispatch={dispatch} onRevise={() => setRevising(true)} />}
      {showSetup && (
        <div class="workspace">
          <DataPanel state={state} dispatch={dispatch} />
          <ModelPanel state={state} dispatch={dispatch} />
          <GraphsPanel state={state} dispatch={dispatch} />
        </div>
      )}
      {hasModel && !training && <PredictStep state={state} dispatch={dispatch} />}
      <footer class="page-footer">
        <p>
          Models are trained by the real XGBoost and LightGBM libraries, compiled to run inside this browser tab. Rows
          are filtered with DuckDB, also inside this tab. Once opened, the page works without a connection (the row filter after its first use).
        </p>
        <p>
          <a href="./THIRD_PARTY_NOTICES.txt">Licences of the software included in this page</a>
        </p>
      </footer>
    </main>
    </div>
  );
}
