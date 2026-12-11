import type { Effort } from '../tuner/tune';
import type { Task } from '../types';
import type { Dispatch } from './App';
import { canTrain, featureChoices, featureKind, taskOptions, type AppState, type FeatureKind } from './state';

const TASK_LABELS: Record<Task, string> = {
  regression: 'A number (regression)',
  binary: 'One of two answers (binary classification)',
  multiclass: 'One of several categories (multiclass classification)',
};

const EFFORTS: { value: Effort; label: string }[] = [
  { value: 'quick', label: 'Quick (about 30 seconds)' },
  { value: 'balanced', label: 'Balanced (about 2 minutes)' },
  { value: 'thorough', label: 'Thorough (about 10 minutes)' },
];

export function ColumnsStep({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  if (!csv) return null;
  const locked = state.training !== null;
  const options = taskOptions(state);
  const featureCount = featureChoices(state).length;
  const d = state.detection;

  return (
    <section class="step" aria-labelledby="step-columns">
      <h2 id="step-columns">
        <span class="step-number">2</span> What do you want to predict?
      </h2>
      <p class="hint">Pick the column the model should learn to fill in.</p>
      <div class="field-row">
        <label for="target-select">Column to predict</label>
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
      </div>

      {options.length > 0 && (
        <div class="field-row">
          <label for="task-select">This column is</label>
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
      {options.length > 1 && (
        <p class="hint">We guessed the first choice from the values in the column. Change it if it is wrong.</p>
      )}

      <h2 id="step-features">
        <span class="step-number">3</span> Which columns should it use?
      </h2>
      <p class="hint">
        Tick the columns that could help with the prediction. Columns that look like IDs, dates or a single repeated
        value start unticked. Each column is used as a number or as a category; change it if the guess is wrong.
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
                  {c.kind === 'skip' && (
                    <>
                      {' '}
                      <span class="tag tag-skip">not used</span>
                    </>
                  )}
                </label>
                <select
                  class="column-kind"
                  data-testid={`kind-${c.name}`}
                  aria-label={`Use ${c.name} as`}
                  title={c.canBeNumber ? undefined : 'This column does not hold numbers, so it can only be a category.'}
                  value={featureKind(state, c)}
                  disabled={!c.canBeNumber}
                  onChange={(e) =>
                    dispatch({ type: 'kindChosen', name: c.name, kind: e.currentTarget.value as FeatureKind })
                  }
                >
                  <option value="numeric">number</option>
                  <option value="categorical">category</option>
                </select>
                {c.kind === 'skip' && <p class="column-reason">{c.reason}</p>}
              </div>
            );
          })}
      </fieldset>
      <p class="hint">
        {featureCount === 1 ? '1 column' : `${featureCount} columns`} chosen.
      </p>

      <h2 id="step-effort">
        <span class="step-number">4</span> How long should it search?
      </h2>
      <p class="hint">
        The page tries many settings for each library and keeps the best. Searching longer usually gives a slightly
        better model.
      </p>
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
            <label for={`effort-${e.value}`}>{e.label}</label>
          </div>
        ))}
      </fieldset>

      <div class="actions">
        <button
          type="button"
          class="primary"
          data-testid="train-button"
          disabled={!canTrain(state)}
          onClick={() => dispatch({ type: 'trainPressed' })}
        >
          Train models
        </button>
        {!locked && !canTrain(state) && <span class="hint">{trainHint(state, featureCount)}</span>}
      </div>
    </section>
  );
}

function trainHint(s: AppState, featureCount: number): string {
  if (s.busy !== null) return 'Please wait…';
  if (s.target === null) return 'First choose the column to predict.';
  if (s.detecting > 0) return 'Looking at the column…';
  if (s.task === null) return 'Choose a different column to predict.';
  if (featureCount === 0) return 'Tick at least one column to use.';
  return '';
}
