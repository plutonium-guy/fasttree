import type { Dispatch } from './App';
import { canStop, progressView, type AppState } from './state';

export function TrainingPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const p = progressView(state);
  if (!p) return null;
  const details: string[] = [];
  if (p.trial > 0) details.push(`attempt ${p.trial}`);
  if (p.engine) details.push(`now running ${p.engine}`);
  if (p.best !== null) details.push(`best ${p.metric} so far ${p.best}`);

  return (
    <section class="step" aria-labelledby="step-training">
      <h2 id="step-training">Training</h2>
      <p class="hint">
        The page is trying different settings for XGBoost and LightGBM and checking each one on rows it held back.
        This runs in the background; the page stays responsive and you can stop at any time.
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
        <button
          type="button"
          data-testid="stop-button"
          disabled={!canStop(state)}
          onClick={() => dispatch({ type: 'stopPressed' })}
        >
          Stop
        </button>
      </div>
      <p class="status" aria-live="polite">
        {details.length > 0 ? details.join(' · ') : 'Starting…'}
      </p>
      {state.training?.stoppedIn === 'tuning' && (
        <p class="hint">
          Stopping the search. The best settings found so far are still used to build the final models. Press Stop
          again while it is finishing to throw them away.
        </p>
      )}
      {state.training?.stoppedIn === 'finishing' && <p class="hint">Stopping. No model will be kept.</p>}
    </section>
  );
}
