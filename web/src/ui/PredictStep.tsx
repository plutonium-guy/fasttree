import type { ComponentChildren } from 'preact';
import type { Dispatch } from './App';
import { downloadText } from './download';
import { canPredict, canUseTrainedModel, leaderboard, type AppState } from './state';
import { DropZone, FilePicker } from './UploadStep';

/** Shown once there is a model to predict with: the one just trained, or one loaded from a file. */
export function PredictStep({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const starred = leaderboard(state)[0];
  const loaded = state.loadedModel;
  const p = state.prediction;
  const disabled = !canPredict(state);
  const choose = (file: File) => dispatch({ type: 'predictFileChosen', file });

  let using: ComponentChildren;
  if (state.useLoaded && loaded) {
    using = (
      <>
        Using the model file <strong>{loaded.fileName}</strong> ({loaded.engine}). It predicts “{loaded.target}” and
        needs these columns: {loaded.features.join(', ')}.
        {starred && (
          <>
            {' '}
            <button type="button" class="link-button" disabled={!canUseTrainedModel(state)} onClick={() => dispatch({ type: 'useTrainedModel' })}>
              Use the model trained here instead
            </button>
          </>
        )}
      </>
    );
  } else {
    const target = state.models[0]?.schema.target;
    using = target
      ? `Give it a CSV with the same columns. “${target}” can be missing or empty; the page adds its predictions as a new column.`
      : 'Give it a CSV with the same columns; the page adds its predictions as a new column.';
  }

  return (
    <section class="card" aria-labelledby="step-predict">
      <h2 id="step-predict">Predict new rows</h2>
      <p class="hint predict-using">{using}</p>

      <DropZone disabled={disabled} onFile={choose} class="predict-drop">
        <FilePicker id="predict-input" testId="predict-input" disabled={disabled} onFile={choose} class="button primary">
          Choose a CSV with new rows
        </FilePicker>
        <span class="hint">or drag one here</span>
      </DropZone>

      <div aria-live="polite">
        {state.busy === 'predict' && <p class="status">Predicting…</p>}
        {p && (
          <div class="prediction">
            <p class="status">
              Predicted {p.rows.toLocaleString('en-US')} {p.rows === 1 ? 'row' : 'rows'}.
            </p>
            {p.probabilityOf !== null && (
              <p class="hint" data-testid="probability-of">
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
                {p.unparsedNumbers.toLocaleString('en-US')} {p.unparsedNumbers === 1 ? 'value' : 'values'} in number
                columns could not be read as numbers, so {p.unparsedNumbers === 1 ? 'it was' : 'they were'} treated as
                missing.
              </p>
            )}
            <button type="button" class="primary" data-testid="download-predictions" onClick={() => downloadText('predictions.csv', p.csv, 'text/csv')}>
              Download the predictions
            </button>
          </div>
        )}
      </div>
    </section>
  );
}

/** Loads a model saved earlier. Always on the page, so a saved model can be used without any data. */
export function SavedModel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const busy = state.busy !== null || state.training !== null;
  return (
    <p class="saved-model">
      Saved a model here before?{' '}
      <FilePicker
        id="model-input"
        testId="model-input"
        accept=".json,application/json"
        disabled={busy}
        class="link-button"
        onFile={(f) => {
          f.text().then(
            (text) => dispatch({ type: 'modelFileChosen', name: f.name, text }),
            () => dispatch({ type: 'modelFileUnreadable' }),
          );
        }}
      >
        Load the model file
      </FilePicker>{' '}
      to predict without training.
      {state.busy === 'model' && <span class="status"> Loading the model file…</span>}
    </p>
  );
}
