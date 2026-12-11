import type { ComponentChildren } from 'preact';
import type { Dispatch } from './App';
import { downloadText } from './download';
import { canPredict, canUseTrainedModel, leaderboard, type AppState } from './state';
import { DropZone } from './UploadStep';

export function PredictStep({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const busy = state.busy !== null || state.training !== null;
  const starred = leaderboard(state)[0];
  const loaded = state.loadedModel;
  const p = state.prediction;

  let using: ComponentChildren;
  if (state.useLoaded && loaded) {
    using = (
      <>
        Using the model file <strong>{loaded.fileName}</strong> ({loaded.engine}, predicts “{loaded.target}”, needs the
        columns {loaded.features.join(', ')}).
        {starred && (
          <>
            {' '}
            <button
              type="button"
              class="link-button"
              disabled={!canUseTrainedModel(state)}
              onClick={() => dispatch({ type: 'useTrainedModel' })}
            >
              Use the model trained above instead
            </button>
          </>
        )}
      </>
    );
  } else if (starred) {
    using = (
      <>
        Using the starred model from above: <strong>{starred.engine}</strong>.
      </>
    );
  } else {
    using = 'Train models above, or load a model file you saved earlier.';
  }

  return (
    <section class="step" aria-labelledby="step-predict">
      <h2 id="step-predict">
        <span class="step-number">5</span> Predict on new data
      </h2>
      <p class="hint">
        Give the model a CSV with the same columns (the column to predict can be missing). You get the same file back
        with the predictions added.
      </p>
      <p class="status">{using}</p>

      <DropZone
        id="predict-input"
        testId="predict-input"
        label="Choose a CSV to predict on"
        disabled={!canPredict(state)}
        onFile={(file) => dispatch({ type: 'predictFileChosen', file })}
      />

      <div aria-live="polite">
        {state.busy === 'predict' && <p class="status">Predicting…</p>}
        {p && (
          <div class="prediction">
            <p class="status">
              Predicted {p.rows.toLocaleString('en-US')} {p.rows === 1 ? 'row' : 'rows'}.
            </p>
            {p.probabilityOf !== null && (
              <p class="status" data-testid="probability-of">
                The "probability" column is the chance of "{p.probabilityOf}".
              </p>
            )}
            {p.unseenCategories > 0 && (
              <p class="warning">
                {p.unseenCategories.toLocaleString('en-US')}{' '}
                {p.unseenCategories === 1 ? 'value was a category' : 'values were categories'} the model never saw in
                training, so {p.unseenCategories === 1 ? 'it was' : 'they were'} treated as missing.
              </p>
            )}
            {p.unparsedNumbers > 0 && (
              <p class="warning">
                {p.unparsedNumbers.toLocaleString('en-US')}{' '}
                {p.unparsedNumbers === 1 ? 'value' : 'values'} in number columns could not be read as numbers, so{' '}
                {p.unparsedNumbers === 1 ? 'it was' : 'they were'} treated as missing.
              </p>
            )}
            <button
              type="button"
              class="primary"
              data-testid="download-predictions"
              onClick={() => downloadText('predictions.csv', p.csv, 'text/csv')}
            >
              Download predictions
            </button>
          </div>
        )}
      </div>

      <div class="model-load">
        <label for="model-input">…or load a model file you saved earlier (.fasttree.json)</label>
        <input
          id="model-input"
          type="file"
          accept=".json,application/json"
          data-testid="model-input"
          disabled={busy}
          onChange={(e) => {
            const input = e.currentTarget;
            const f = input.files?.[0];
            input.value = '';
            if (!f) return;
            f.text().then(
              (text) => dispatch({ type: 'modelFileChosen', name: f.name, text }),
              () => dispatch({ type: 'modelFileUnreadable' }),
            );
          }}
        />
        {state.busy === 'model' && <p class="status">Loading the model file…</p>}
      </div>
    </section>
  );
}
