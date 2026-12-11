import type { Effort } from '../tuner/tune';
import type { Task } from '../types';
import type { Dispatch } from './App';
import { DataCharts } from './DataCharts';
import { FilterPanel } from './FilterPanel';
import { canTrain, featureChoices, featureKind, taskOptions, type AppState, type FeatureKind } from './state';

const TASK_LABELS: Record<Task, string> = {
  regression: 'a number',
  binary: 'one of two answers',
  multiclass: 'one of several categories',
};

const EFFORTS: { value: Effort; label: string; time: string }[] = [
  { value: 'quick', label: 'Quick', time: 'about 30 seconds' },
  { value: 'balanced', label: 'Balanced', time: 'about 2 minutes' },
  { value: 'thorough', label: 'Thorough', time: 'about 10 minutes' },
];

/** What the page understood about the chosen column, in one sentence. */
function understood(s: AppState): string | null {
  const d = s.detection;
  if (!d || !d.ok || s.task === null || s.target === null) return null;
  const name = `“${s.target}”`;
  if (s.task === 'regression') return `${name} holds numbers, so the model will predict a number.`;
  if (s.task === 'binary') {
    const labels = d.classLabels.length === 2 ? ` (${d.classLabels.join(' or ')})` : '';
    return `${name} has two answers${labels}, so the model will pick one of them.`;
  }
  return `${name} has ${d.classLabels.length} different values, so the model will pick one of them.`;
}

/** The first rows of the data. Clicking a column's name chooses it as the one to predict. */
function Preview({ state, dispatch, locked }: { state: AppState; dispatch: Dispatch; locked: boolean }) {
  const csv = state.csv;
  if (!csv) return null;
  const used = new Set(featureChoices(state).map((f) => f.name));
  const cls = (h: string) => (h === state.target ? 'is-target' : used.has(h) || state.target === null ? '' : 'is-unused');
  return (
    <div class="preview-wrap">
      <div class="preview-scroll" tabIndex={0} role="group" aria-label="The first rows of your data">
        <table class="preview" data-testid="preview">
          <thead>
            <tr>
              {csv.headers.map((h) => (
                <th key={h} scope="col" class={cls(h)}>
                  <button
                    type="button"
                    class="column-pick"
                    aria-pressed={h === state.target}
                    disabled={locked}
                    title={`Predict ${h}`}
                    onClick={() => dispatch({ type: 'targetChosen', target: h })}
                  >
                    {h}
                  </button>
                  {h === state.target && <span class="target-mark">predict this</span>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {csv.preview.map((row, i) => (
              <tr key={i}>
                {csv.headers.map((h, j) => (
                  <td key={h} class={cls(h)}>
                    {row[j] ?? ''}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p class="hint preview-caption">
        {csv.rows > csv.preview.length ? `Showing the first ${csv.preview.length}.` : 'Showing every row.'}
      </p>
    </div>
  );
}

export function Setup({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  if (!csv) return null;
  const locked = state.training !== null || state.busy !== null;
  const options = taskOptions(state);
  const featureCount = featureChoices(state).length;
  const otherCount = csv.columns.filter((c) => c.name !== state.target).length;
  const d = state.detection;
  const effort = EFFORTS.find((e) => e.value === state.effort) ?? EFFORTS[1]!;
  const sentence = understood(state);

  return (
    <section class="card" aria-labelledby="step-columns">
      <h2 id="step-columns">Which column should it predict?</h2>
      <p class="hint">Click a column name in your data, or choose it from the list.</p>

      <Preview state={state} dispatch={dispatch} locked={locked} />

      <div class="field-row">
        <label for="target-select">Predict</label>
        <select
          id="target-select"
          data-testid="target-select"
          value={state.target ?? ''}
          disabled={locked}
          onChange={(e) => dispatch({ type: 'targetChosen', target: e.currentTarget.value })}
        >
          <option value="" disabled>
            Choose a column…
          </option>
          {csv.headers.map((h) => (
            <option key={h} value={h}>
              {h}
            </option>
          ))}
        </select>
      </div>

      <div aria-live="polite">
        {state.target !== null && state.detecting > 0 && <p class="status">Looking at “{state.target}”…</p>}
        {d && !d.ok && state.detecting === 0 && <p class="warning">{d.error}</p>}
        {sentence && state.detecting === 0 && (
          <p class="understood" data-testid="task-summary" data-task={state.task ?? ''}>
            {sentence}
          </p>
        )}
      </div>
      {state.warnings.length > 0 && state.detecting === 0 && (
        <div class="data-warnings" data-testid="data-warnings">
          <h3>Worth a look before training</h3>
          <ul>
            {state.warnings.map((w) => (
              <li key={`${w.kind}:${w.column ?? ''}`} data-kind={w.kind}>
                {w.text}{' '}
                {w.column !== undefined &&
                  (state.checked[w.column] === true ? (
                    <button
                      type="button"
                      class="link-button"
                      data-testid={`leave-out-${w.column}`}
                      disabled={locked}
                      onClick={() => dispatch({ type: 'featureToggled', name: w.column!, checked: false })}
                    >
                      Leave “{w.column}” out
                    </button>
                  ) : (
                    <em>Left out.</em>
                  ))}
              </li>
            ))}
          </ul>
        </div>
      )}
      {options.length > 1 && (
        <div class="field-row field-quiet">
          <label for="task-select">Not right? Predict it as</label>
          <select
            id="task-select"
            data-testid="task-select"
            value={state.task ?? ''}
            disabled={locked}
            onChange={(e) => dispatch({ type: 'taskChosen', task: e.currentTarget.value as Task })}
          >
            {options.map((t) => (
              <option key={t} value={t}>
                {TASK_LABELS[t]}
              </option>
            ))}
          </select>
        </div>
      )}

      <div class="actions train-actions">
        <button type="button" class="primary big" data-testid="train-button" disabled={!canTrain(state)} onClick={() => dispatch({ type: 'trainPressed' })}>
          Train the model
        </button>
        <span class="hint" data-testid="train-hint">
          {canTrain(state) ? `Takes ${effort.time}. You can finish early.` : trainHint(state, featureCount)}
        </span>
      </div>

      <details class="fold" open>
        <summary data-testid="charts-toggle">Graphs of your data</summary>
        <div class="fold-body">
          <DataCharts state={state} dispatch={dispatch} />
        </div>
      </details>

      <FilterPanel key={state.source ? `${state.source.name}:${state.source.size}:${state.source.lastModified}` : 'none'} state={state} dispatch={dispatch} />

      <details class="fold">
        <summary data-testid="options-toggle">
          Choose the columns it learns from, and how long it searches
          <span class="fold-now">
            {' '}
            Now: {featureCount} of {otherCount} {otherCount === 1 ? 'column' : 'columns'}, {effort.time}.
          </span>
        </summary>
        <div class="fold-body">
          <h3 id="step-features">Columns it learns from</h3>
          <p class="hint">
            Untick anything that could not help, or that would not be known at the time of a real prediction. Columns
            that look like IDs or one repeated value start unticked. A date is used through its year, month, day and
            weekday.
          </p>
          <fieldset class="columns" aria-labelledby="step-features" disabled={locked}>
            {csv.columns
              .filter((c) => c.name !== state.target)
              .map((c, i) => {
                const id = `col-${i}`;
                return (
                  <div class="column-choice" key={c.name}>
                    <input
                      id={id}
                      type="checkbox"
                      checked={state.checked[c.name] === true}
                      onChange={(e) => dispatch({ type: 'featureToggled', name: c.name, checked: e.currentTarget.checked })}
                    />
                    <label for={id}>
                      <span class="column-name">{c.name}</span>
                    </label>
                    <select
                      class="column-kind"
                      data-testid={`kind-${c.name}`}
                      aria-label={`Read ${c.name} as`}
                      title={c.canBeNumber ? undefined : 'This column does not hold numbers, so it can only be a category.'}
                      value={featureKind(state, c)}
                      disabled={!c.canBeNumber}
                      onChange={(e) => dispatch({ type: 'kindChosen', name: c.name, kind: e.currentTarget.value as FeatureKind })}
                    >
                      <option value="numeric">a number</option>
                      <option value="categorical">a category</option>
                    </select>
                    {(c.kind === 'skip' || c.derivedFrom !== undefined) && <p class="column-reason">{c.reason}</p>}
                  </div>
                );
              })}
          </fieldset>

          <h3 id="step-effort">How long it searches</h3>
          <p class="hint">It tries many settings and keeps the best. Longer usually gives a slightly better model.</p>
          <fieldset class="efforts" aria-labelledby="step-effort" disabled={locked}>
            {EFFORTS.map((e) => (
              <div class="effort-choice" key={e.value}>
                <input
                  id={`effort-${e.value}`}
                  type="radio"
                  name="effort"
                  value={e.value}
                  data-testid={`effort-${e.value}`}
                  checked={state.effort === e.value}
                  onChange={() => dispatch({ type: 'effortChosen', effort: e.value })}
                />
                <label for={`effort-${e.value}`}>
                  {e.label} <span class="hint">({e.time})</span>
                </label>
              </div>
            ))}
          </fieldset>
        </div>
      </details>
    </section>
  );
}

function trainHint(s: AppState, featureCount: number): string {
  if (s.busy !== null) return 'Please wait…';
  if (s.training !== null) return '';
  if (s.target === null) return 'First choose the column to predict.';
  if (s.detecting > 0) return 'Looking at the column…';
  if (s.task === null) return 'Choose a different column to predict.';
  if (featureCount === 0) return 'Tick at least one column to learn from.';
  return '';
}
