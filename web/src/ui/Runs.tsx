// The trainings made so far: a short list at the left, and a table that sets them side by side.
import type { Dispatch } from './App';
import { Icon } from './icons';
import { formatNumber, plainNumber, resultLabel, type AppState, type Run } from './state';

/** The one figure that tells runs apart, in words. */
function headline(r: Run): string {
  const b = r.results[0];
  if (!b) return '';
  if (r.resultTask === 'regression') return b.scores.mae !== undefined ? `off by ${plainNumber(b.scores.mae)}` : '';
  return b.scores.accuracy !== undefined ? `right ${(b.scores.accuracy * 100).toLocaleString('en-US', { maximumFractionDigits: 1 })}%` : '';
}

export function RunList({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  if (state.runs.length === 0) return null;
  const locked = state.busy !== null || state.training !== null;
  return (
    <section class="side-section side-models" aria-labelledby="side-models">
      <h2 id="side-models" class="side-title">
        <Icon name="model" /> Models made <span class="count">{state.runs.length}</span>
      </h2>
      <ul class="side-list" data-testid="side-models">
        {[...state.runs].reverse().map((r) => (
          <li key={r.id} class={r.id === state.run ? 'is-current' : ''}>
            <button type="button" class="side-model" disabled={locked} title={r.about} onClick={() => dispatch({ type: 'runChosen', id: r.id })}>
              <span class="side-name">{r.target}</span>
              <span class="side-note">
                {headline(r)}
                {r.id === state.run && !state.useLoaded ? ', in use' : ''}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

const score = (v: number | undefined, show: (v: number) => string): string => (v === undefined ? '–' : show(v));
const percent = (v: number): string => `${(v * 100).toFixed(1)}%`;

export function RunTable({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  if (state.runs.length < 2) return null;
  const numbers = state.runs.some((r) => r.resultTask === 'regression');
  const classes = state.runs.some((r) => r.resultTask !== 'regression');
  const targets = new Set(state.runs.map((r) => r.target));
  return (
    <section class="part" data-testid="runs">
      <h3>Every model made from this file</h3>
      <div class="table-wrap">
        <table class="check-table" data-testid="runs-table">
          <thead>
            <tr>
              <th scope="col">Predicts</th>
              <th scope="col" class="is-text">How</th>
              <th scope="col" class="is-text">Best</th>
              <th scope="col">Rows</th>
              {numbers && <th scope="col">Off by</th>}
              {numbers && <th scope="col">R²</th>}
              {classes && <th scope="col">Right</th>}
              {classes && <th scope="col">AUC</th>}
              <th scope="col"><span class="visually-hidden">Use or remove</span></th>
            </tr>
          </thead>
          <tbody>
            {[...state.runs].reverse().map((r) => {
              const b = r.results[0];
              const current = r.id === state.run;
              return (
                <tr key={r.id} class={current ? 'is-current' : ''}>
                  <th scope="row">{r.target}</th>
                  <td class="is-text">{r.about}</td>
                  <td class="is-text">{b ? resultLabel(b) : '–'}</td>
                  <td>{r.trainedOn ? r.trainedOn.rows.toLocaleString('en-US') : '–'}</td>
                  {numbers && <td>{score(b?.scores.mae, plainNumber)}</td>}
                  {numbers && <td>{score(b?.scores.r2, formatNumber)}</td>}
                  {classes && <td>{score(b?.scores.accuracy, percent)}</td>}
                  {classes && <td>{score(b?.scores.auc, (v) => v.toFixed(3))}</td>}
                  <td class="run-actions">
                    {current ? (
                      <strong>in use</strong>
                    ) : (
                      <>
                        <button type="button" class="link-button" data-testid="run-use" onClick={() => dispatch({ type: 'runChosen', id: r.id })}>Use this one</button>{' '}
                        <button type="button" class="link-button" aria-label={`Remove the model for ${r.target}: ${r.about}`} onClick={() => dispatch({ type: 'runRemoved', id: r.id })}>Remove</button>
                      </>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p class="hint">
        Scores compare fairly only between models that predict the same column{targets.size > 1 ? ' (these do not all)' : ''} and were checked on like rows.
      </p>
    </section>
  );
}
