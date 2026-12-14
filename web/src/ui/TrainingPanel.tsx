import type { Dispatch } from './App';
import { useEffect, useState } from 'preact/hooks';
import { AttemptTable, ScoreLine } from './Attempts';
import { askToNotify, canNotify, tabSays } from './notify';
import { finishSentence, measurePace } from './pace';
import { BUDGET_MS, canStop, progressView, timeLeft, type AppState } from './state';

export function TrainingPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const p = progressView(state);
  const t = state.training;
  const [told, setTold] = useState<boolean | null>(null);
  const label = p?.label ?? null;
  useEffect(() => {
    if (label !== null) tabSays(label || 'Training');
  }, [label]);
  if (!p || !t) return null;
  const pace = measurePace(t.attempts, BUDGET_MS[t.effort] - t.msLeft, t.workers);
  const estimate = t.phase === 'tuning' && !state.hand.on && t.stoppedIn === null && t.attempts.length + t.workers + 2 >= t.trial ? finishSentence(t.msLeft, pace) : null;
  const figures = [
    // The search's own score, not the one the verdict gives afterwards: said, so the two numbers do not puzzle.
    { label: 'Best score so far', value: p.best === null ? '–' : String(p.best), note: `${p.metric}: lower is better. The final check comes after.` },
    { label: 'Settings tried', value: p.trial.toLocaleString('en-US') },
    { label: 'Trying now', value: p.engine ?? '–' },
    { label: 'Processor cores', value: String(Math.max(1, t.workers)) },
  ];

  let headline: string;
  if (t.stoppedIn !== null) headline = 'Stopping…';
  else if (t.phase === 'finishing') headline = t.note ? `${t.note}…` : 'Building the final model…';
  else if (t.phase === 'starting') headline = 'Getting ready…';
  else if (state.hand.on) headline = 'Training with your settings…';
  else headline = `Trying different settings, ${timeLeft(t.msLeft)}`;

  // Stopping during the search keeps the best so far; stopping during the final build keeps nothing.
  const discards = t.phase === 'finishing' || t.stoppedIn === 'tuning';

  return (
    <section class="training" aria-labelledby="step-training">
      <header class="panel-head">
        <h2 id="step-training">Training your model</h2>
        <div class="head-actions">
          {canNotify() && told !== true && (
            <button type="button" data-testid="notify-button" onClick={() => void askToNotify().then(setTold)}>
              Tell me when it is done
            </button>
          )}
          {told !== null && <span class="hint" role="status">{told ? 'You will get a note; switch tabs as you like.' : 'The browser said no. The tab’s title will say “Done”.'}</span>}
          <button type="button" data-testid="stop-button" disabled={!canStop(state)} onClick={() => dispatch({ type: 'stopPressed' })}>
            {discards ? 'Cancel and keep nothing' : 'Finish now with the best so far'}
          </button>
        </div>
      </header>
      <div class="panel-body">
      <p class="training-headline" aria-live="polite">
        {headline}
      </p>
      {estimate && <p class="hint" data-testid="finish-estimate">{estimate}</p>}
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
      <dl class="tiles">
        {figures.map((f) => (
          <div class="tile" key={f.label}>
            <dt>{f.label}</dt>
            <dd>
              <span class="tile-value">{f.value}</span>
              {'note' in f && f.note && <span class="tile-note">{f.note}</span>}
            </dd>
          </div>
        ))}
      </dl>
      {t.stoppedIn === 'tuning' && (
        <p class="hint">The best settings found so far are being used to build the final model.</p>
      )}
      {t.stoppedIn === 'finishing' && <p class="hint">Stopping. No model will be kept.</p>}
      <ScoreLine attempts={t.attempts} metric={p.metric} />
      <AttemptTable attempts={t.attempts} metric={p.metric} live />
      <p class="hint">
        Each attempt trains a model with different settings and is scored on rows held back from it. Then the best of each library is checked once on
        rows set aside at the start, a mix of the two is tried, and what is kept learns from every row. Nothing leaves this tab.
      </p>
      </div>
    </section>
  );
}
