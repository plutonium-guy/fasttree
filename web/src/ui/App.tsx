import { GUIDES } from './guides';
import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import type { Response } from '../worker/protocol';
import { WorkerClient } from '../worker/client';
import { Results } from './Leaderboard';
import { PredictStep } from './PredictStep';
import type { PipePart } from './goals';
import { verdict } from './goals';
import { trainingOver } from './notify';
import { Handle, usePanels } from './panels';
import { DataPanel, GraphsPanel, ModelPanel } from './Setup';
import { Sidebar } from './Sidebar';
import { loadSession, saveSession } from './session';
import { canTrain, initialState, reduce, sessionToSave, type AppState, type UiEvent } from './state';
import { TrainingPanel } from './TrainingPanel';
import { Start } from './UploadStep';
import { Workbar } from './Workbar';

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
  }, [settled, toSave?.source, toSave?.current, toSave?.filter, toSave?.target, toSave?.task, toSave?.checked, toSave?.kinds, toSave?.effort, toSave?.models, state.csv, toSave?.also, toSave?.balance, toSave?.repeatable, toSave?.forecast, toSave?.rules, toSave?.testBy, toSave?.recipe, toSave?.engines, toSave?.hand, toSave?.runs, toSave?.run]);

  // After a model is trained the choices are put away; this brings them back to train again.
  const [revising, setRevising] = useState(false);
  const training = state.training !== null;
  const hasResults = state.results.length > 0;
  const wasTraining = useRef(false);
  useEffect(() => {
    if (training) setRevising(false);
    else if (wasTraining.current) {
      const said = verdict(current.current);
      trainingOver(current.current.error ?? (said ? `${said.title}. ${said.why}` : 'Back to fasttree to see the result.'));
    }
    wasTraining.current = training;
  }, [training]);
  useEffect(() => {
    // Another view of the page starts at its top.
    window.scrollTo(0, 0);
  }, [revising, training]);
  // Going back to an earlier model shows it.
  useEffect(() => setRevising(false), [state.run]);

  const [panels, setPanels] = usePanels();
  // On a phone the left panel lies over the page, and starts shut.
  const [drawer, setDrawer] = useState(false);
  const onMenu = () => (window.matchMedia('(max-width: 800px)').matches ? setDrawer((v) => !v) : setPanels({ shut: !panels.shut }));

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

  // Ctrl or Cmd with Z takes back the last choice, except while typing, where it belongs to the box.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() !== 'z' || !(e.ctrlKey || e.metaKey) || e.shiftKey) return;
      const on = e.target;
      if (on instanceof HTMLTextAreaElement || (on instanceof HTMLInputElement && !['checkbox', 'radio'].includes(on.type))) return;
      e.preventDefault();
      dispatch({ type: 'undo' });
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [dispatch]);

  /** Brings the control behind a part of the top line into view and puts the keyboard on it. */
  const go = (part: PipePart) => {
    if (hasResults) setRevising(true);
    if (part === 'columns') {
      if (window.matchMedia('(max-width: 800px)').matches) setDrawer(true);
      else if (panels.shut) setPanels({ shut: false });
    }
    const first: Record<PipePart, string> = {
      rows: '#filter-first, #filter-sql',
      columns: '.side-columns input:not(:disabled)',
      goal: '#target-select',
      engines: 'input[name=engines]:checked',
      time: '#hand-depth, input[name=effort]:checked',
      check: '#test-by, #forecast-on, [data-testid=how-toggle]',
    };
    // After the choices have been drawn.
    setTimeout(() => {
      const el = document.querySelector<HTMLElement>(first[part]);
      if (!el) return;
      const area = el.closest<HTMLElement>('.area, .tool, .side-section') ?? el;
      area.scrollIntoView({ behavior: 'smooth', block: 'center' });
      el.focus({ preventScroll: true });
      area.classList.remove('is-pointed');
      void area.offsetWidth;
      area.classList.add('is-pointed');
    }, 60);
  };

  return (
    <div
      class={`shell${panels.shut ? ' is-shut' : ''}${drawer ? ' is-open' : ''}`}
      style={{ '--left': `${panels.left}px`, '--right': `${panels.right}px` }}
    >
    <Sidebar state={state} dispatch={dispatch} kept={kept} choosing={showSetup} />
    <div class="scrim" onClick={() => setDrawer(false)} />
    <Handle side="left" panels={panels} change={setPanels} />
    <main class="page">
      <Workbar state={state} dispatch={dispatch} choosing={showSetup} onGo={go} onMenu={onMenu} menuOpen={drawer || !panels.shut} />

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
      {state.notice !== null && !training && (
        <p class="banner banner-info" role="status">
          {state.notice}
        </p>
      )}
      {hasResults && !training && !revising && <Results key={state.run ?? 0} state={state} dispatch={dispatch} onRevise={() => setRevising(true)} />}
      {showSetup && (
        <>
          {revising && (
            <p class="banner banner-info">
              <span>Change anything and train again. The model you have is kept.</span>
              <button type="button" class="link-button" data-testid="back-to-results" onClick={() => setRevising(false)}>
                Back to the model
              </button>
            </p>
          )}
          <div class="workspace">
            <div class="centre">
              <DataPanel state={state} dispatch={dispatch} />
              <GraphsPanel state={state} dispatch={dispatch} />
            </div>
            <Handle side="right" panels={panels} change={setPanels} />
            <ModelPanel state={state} dispatch={dispatch} />
          </div>
        </>
      )}
      {/* A model loaded from a file, without one trained here: the results above hold their own. */}
      {hasModel && !hasResults && !training && <PredictStep state={state} dispatch={dispatch} />}
      <footer class="page-footer">
        <nav aria-label="Guides">
          <ul class="guides">{GUIDES.map((g) => <li key={g.href}><a href={g.href}>{g.title}</a></li>)}</ul>
        </nav>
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
