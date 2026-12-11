import type { Dispatch } from './App';
import { canStop, progressView, timeLeft, type AppState } from './state';

export function TrainingPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const p = progressView(state);
  const t = state.training;
  if (!p || !t) return null;
  const details: string[] = [];
  if (p.trial > 0) details.push(`Attempt ${p.trial.toLocaleString('en-US')}`);
  if (p.engine) details.push(`trying ${p.engine}`);
  if (p.best !== null) details.push(`best ${p.metric} so far ${p.best}`);
  if (t.workers > 1) details.push(`using ${t.workers} processor cores`);

  let headline: string;
  if (t.stoppedIn !== null) headline = 'Stopping…';
  else if (t.phase === 'finishing') headline = t.note ? `${t.note}…` : 'Building the final model…';
  else if (t.phase === 'starting') headline = 'Getting ready…';
  else headline = `Trying different settings, ${timeLeft(t.msLeft)}`;

  // Stopping during the search keeps the best so far; stopping during the final build keeps nothing.
  const discards = t.phase === 'finishing' || t.stoppedIn === 'tuning';

  return (
    <section class="card" aria-labelledby="step-training">
      <h2 id="step-training">Training your model</h2>
      <p class="training-headline" aria-live="polite">
        {headline}
      </p>
      <div class="progress-row">
        {/* Remounted when switching to indeterminate: removing `value` from a live element would leave it at 0. */}
        <progress
          key={p.percent === null ? 'indeterminate' : 'determinate'}
          data-testid="progress"
          aria-label="Training progress"
          max={1}
          {...(p.percent === null ? {} : { value: p.percent })}
        />
        <span class="progress-label">{p.label}</span>
      </div>
      <p class="hint">{details.length > 0 ? details.join(', ') + '.' : 'Starting…'}</p>
      <div class="actions">
        <button type="button" data-testid="stop-button" disabled={!canStop(state)} onClick={() => dispatch({ type: 'stopPressed' })}>
          {discards ? 'Cancel and keep nothing' : 'Finish now with the best so far'}
        </button>
      </div>
      {t.stoppedIn === 'tuning' && (
        <p class="hint">The best settings found so far are being used to build the final model.</p>
      )}
      {t.stoppedIn === 'finishing' && <p class="hint">Stopping. No model will be kept.</p>}
      <details class="explain">
        <summary>What is happening?</summary>
        <p>
          The page trains many models with the XGBoost and LightGBM libraries, each with different settings, and tests
          every one on rows it held back. Before it starts, a fifth of the rows is set aside and not looked at; when
          the time is up, the best model of each library is scored once on those rows, a mix of the two is tried, and
          the models that are kept learn from every row.
          You can keep using this tab; nothing is sent anywhere.
        </p>
      </details>
    </section>
  );
}
