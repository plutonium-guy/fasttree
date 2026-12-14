// The line across the top: everything that will happen, part by part, each a click away from the
// control that changes it, and the button that starts it.
import { useEffect, useRef } from 'preact/hooks';
import type { Dispatch } from './App';
import { pipeline, type PipePart } from './goals';
import { Icon } from './icons';
import { canTrain, undoLabel, type AppState } from './state';

/** The shortcut for training, as this computer writes it. */
const RUN_KEYS = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.userAgent) ? '⌘↵' : 'Ctrl ↵';

export function Workbar({ state, dispatch, choosing, onGo, onMenu, menuOpen }: {
  state: AppState; dispatch: Dispatch;
  /** The choices are on screen. */
  choosing: boolean;
  onGo: (part: PipePart) => void; onMenu: () => void; menuOpen: boolean;
}) {
  const parts = pipeline(state);
  const undo = undoLabel(state);
  const list = useRef<HTMLOListElement>(null);
  const where = parts.map((p) => `${p.part}${p.done ? '+' : '-'}`).join(' ');
  // On a narrow screen the line scrolls sideways: keep the step that comes next in view.
  useEffect(() => {
    const ol = list.current;
    const open = ol?.querySelector<HTMLElement>('.is-open');
    if (!ol || !open) return;
    const to = open.offsetLeft - (ol.clientWidth - open.offsetWidth) / 2;
    ol.scrollLeft = Math.max(0, to);
  }, [where]);
  return (
    <div class="workbar">
      <button type="button" class="icon-button" data-testid="menu-button" aria-expanded={menuOpen} aria-controls="sidebar" aria-label="Files, steps and columns" title="Files, steps and columns" onClick={onMenu}>
        <Icon name="menu" />
      </button>
      {parts.length > 0 ? (
        <ol class="pipeline" ref={list} data-testid="pipeline" aria-label="What will happen">
          {parts.map((p) => (
            <li key={p.part} class={p.done ? '' : 'is-open'}>
              <button type="button" data-testid={`pipe-${p.part}`} title={p.title} disabled={state.training !== null || state.busy !== null} onClick={() => onGo(p.part)}>
                {p.text}
              </button>
            </li>
          ))}
        </ol>
      ) : (
        <p class="workbar-name">fasttree</p>
      )}
      {(undo !== null || state.csv !== null) && (
        <button type="button" class="quiet" data-testid="undo-button" disabled={undo === null} title={undo === null ? 'Nothing to undo' : `Take back: ${undo}`} onClick={() => dispatch({ type: 'undo' })}>
          <Icon name="undo" /> {state.csv === null ? 'Undo “Start over”' : 'Undo'}
        </button>
      )}
      {choosing && (
        <button type="button" class="primary run" data-testid="train-button" disabled={!canTrain(state)} onClick={() => dispatch({ type: 'trainPressed' })}>
          <Icon name="play" /> Train <kbd aria-hidden="true">{RUN_KEYS}</kbd>
        </button>
      )}
    </div>
  );
}
