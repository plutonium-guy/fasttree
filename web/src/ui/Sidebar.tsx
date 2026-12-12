// The left edge of the page: where the person is, the file in use, its columns, and the models made.
import { useState } from 'preact/hooks';
import type { Dispatch } from './App';
import { Icon } from './icons';
import { SavedModel } from './PredictStep';
import { alsoChosen, leaderboard, type AppState } from './state';
import { chooseTheme, savedTheme } from './theme';
import { DataBar } from './UploadStep';

/** From this many columns on, a box to search them appears. */
const SEARCH_FROM = 12;

export type Step = 'data' | 'column' | 'train' | 'use';

/** Where the person is: the first thing not yet done. */
export function currentStep(s: AppState): Step {
  if (s.results.length > 0 || (s.useLoaded && s.loadedModel !== null)) return s.training ? 'train' : 'use';
  if (s.csv === null) return 'data';
  return s.target === null || s.task === null ? 'column' : 'train';
}

const STEPS: { step: Step; label: string }[] = [
  { step: 'data', label: 'Open your data' },
  { step: 'column', label: 'Choose what to predict' },
  { step: 'train', label: 'Train' },
  { step: 'use', label: 'Use the model' },
];

const TYPE_SIGN = { numeric: '#', categorical: 'A', skip: '–' } as const;
const TYPE_WORDS = { numeric: 'a number', categorical: 'a category', skip: 'left out' } as const;

function Columns({ state, dispatch, choosing }: { state: AppState; dispatch: Dispatch; choosing: boolean }) {
  const [search, setSearch] = useState('');
  const csv = state.csv;
  if (!csv) return null;
  const locked = state.training !== null || state.busy !== null || !choosing;
  const wanted = search.trim().toLowerCase();
  const shown = csv.columns.filter((c) => c.name.toLowerCase().includes(wanted));
  const also = alsoChosen(state);
  const isDate = (name: string): boolean => csv.reading.dates[name] !== undefined;
  return (
    <section class="side-section side-columns" aria-labelledby="side-columns">
      <h2 id="side-columns" class="side-title">
        <Icon name="table" /> Columns <span class="count">{csv.columns.length}</span>
      </h2>
      {csv.columns.length >= SEARCH_FROM && (
        <input type="text" class="side-search" aria-label="Search the columns" placeholder="Search…" value={search} onInput={(e) => setSearch(e.currentTarget.value)} />
      )}
      <ul class="side-list" data-testid="side-columns">
        {shown.map((c) => {
          const target = c.name === state.target || also.includes(c.name);
          const kind = state.kinds[c.name] ?? c.kind;
          return (
            <li key={c.name} class={target ? 'is-target-row' : state.checked[c.name] === true ? '' : 'is-off'}>
              <span class="type-sign" title={isDate(c.name) ? 'a date; its parts are listed as columns of their own' : TYPE_WORDS[kind]} aria-hidden="true">
                {isDate(c.name) ? 'D' : TYPE_SIGN[kind]}
              </span>
              <span class="side-name" title={c.name}>
                {c.name}
              </span>
              {target ? (
                <span class="side-tag">predict</span>
              ) : (
                <input
                  type="checkbox"
                  aria-label={`Learn from ${c.name}`}
                  title="Learn from this column"
                  disabled={locked}
                  checked={state.checked[c.name] === true}
                  onChange={(e) => dispatch({ type: 'featureToggled', name: c.name, checked: e.currentTarget.checked })}
                />
              )}
            </li>
          );
        })}
        {shown.length === 0 && <li class="hint">No column has that in its name.</li>}
      </ul>
    </section>
  );
}

/** The trained models, best first; a click goes to their scores. */
function Models({ state }: { state: AppState }) {
  const rows = leaderboard(state);
  if (rows.length === 0 || state.training !== null) return null;
  const show = () => {
    const details = document.getElementById('model-details');
    if (details instanceof HTMLDetailsElement) details.open = true;
    details?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  return (
    <section class="side-section side-models" aria-labelledby="side-models">
      <h2 id="side-models" class="side-title">
        <Icon name="model" /> Models <span class="count">{rows.length}</span>
      </h2>
      <ul class="side-list" data-testid="side-models">
        {rows.map((r) => (
          <li key={r.index}>
            <button type="button" class="side-model" onClick={show}>
              <span class="side-name">{r.engine}</span>
              <span class="side-note">
                {r.metric} {r.value}
                {r.best ? ', in use' : ''}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function Sidebar({ state, dispatch, kept, choosing }: { state: AppState; dispatch: Dispatch; kept: boolean; choosing: boolean }) {
  const [theme, setTheme] = useState(savedTheme);
  const other = theme === 'dark' ? 'light' : 'dark';
  const now = currentStep(state);
  const at = STEPS.findIndex((s) => s.step === now);
  return (
    <aside class="sidebar" aria-label="Your project">
      <header class="side-head">
        <p class="brand">
          <span class="brand-mark" aria-hidden="true">
            <Icon name="model" />
          </span>
          fasttree
        </p>
        <button
          type="button"
          class="icon-button"
          data-testid="theme-toggle"
          aria-label={`Use the ${other} look`}
          title={`Use the ${other} look`}
          onClick={() => {
            chooseTheme(other);
            setTheme(other);
          }}
        >
          <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
        </button>
      </header>

      <DataBar state={state} dispatch={dispatch} kept={kept} />

      <section class="side-section side-steps" aria-labelledby="side-steps">
        <h2 id="side-steps" class="side-title">
          <Icon name="steps" /> Steps
        </h2>
        <ol class="steps">
          {STEPS.map((s, i) => (
            <li key={s.step} class={i < at ? 'is-done' : i === at ? 'is-now' : ''} {...(i === at ? { 'aria-current': 'step' as const } : {})}>
              {s.label}
            </li>
          ))}
        </ol>
      </section>

      <Models state={state} />
      <Columns state={state} dispatch={dispatch} choosing={choosing} />
      <SavedModel state={state} dispatch={dispatch} />
    </aside>
  );
}
