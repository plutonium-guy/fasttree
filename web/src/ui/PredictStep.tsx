import type { ComponentChildren } from 'preact';
import { useState } from 'preact/hooks';
import type { Dispatch } from './App';
import { DATA_ACCEPT, chooseFile } from './open';
import { stepWords } from '../data/forecast';
import { NextChart } from './ForecastChart';
import { TryOne } from './TryOne';
import { downloadText } from './download';
import { activeSchema, canPredict, canUseTrainedModel, leaderboard, resultsAreStale, type AppState } from './state';
import { DropZone, FilePicker } from './UploadStep';

/** Shown once there is a model to predict with: the one just trained, or one loaded from a file. */
export function PredictStep({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const starred = leaderboard(state)[0];
  const loaded = state.loadedModel;
  const p = state.prediction;
  const disabled = !canPredict(state);
  const [reasons, setReasons] = useState(false);
  const choose = (file: File) => void chooseFile(dispatch, file, 'predict', reasons);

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
      ? `Give it a file with the same columns. “${target}” can be missing or empty; the page adds its predictions as a new column.`
      : 'Give it a file with the same columns; the page adds its predictions as a new column.';
  }

  const schema = activeSchema(state);
  const spec = schema?.forecast;
  const ahead = spec ? stepWords(spec.step, spec.horizon) : '';
  const onScreen = spec !== undefined && !state.useLoaded && state.csv !== null;

  return (
    <section class="card" aria-labelledby="step-predict">
      <h2 id="step-predict">Use the model</h2>
      {spec && schema ? (
        <>
          <h3>Forecast the next {ahead}</h3>
          <p class="hint predict-using">
            {state.useLoaded && loaded ? using : null} The forecast starts where a history ends.{' '}
            {onScreen ? 'Use the data on screen, or give it a newer file' : 'Give it a file'} with the columns “{spec.date}”, “
            {schema.target}”{spec.series !== null ? `, “${spec.series}”` : ''}
            {spec.carried.length > 0 ? ` and ${spec.carried.map((c) => `“${c}”`).join(', ')}` : ''}: at least{' '}
            {spec.horizon} dated rows{spec.series !== null ? ' per series' : ''}, more is better.
          </p>
          {onScreen && resultsAreStale(state) && (
            <p class="warning">The rows on screen have changed since this model was trained; the forecast starts from the rows shown now.</p>
          )}
          <div class="actions">
            {onScreen && (
              <button type="button" class="primary" data-testid="forecast-button" disabled={disabled} onClick={() => dispatch({ type: 'forecastPressed' })}>
                Forecast from the data on screen
              </button>
            )}
            <FilePicker id="predict-input" testId="predict-input" accept={DATA_ACCEPT} disabled={disabled} onFile={choose} class={onScreen ? 'button' : 'button primary'}>
              Forecast from another history file
            </FilePicker>
          </div>
        </>
      ) : (
        <>
          <TryOne state={state} dispatch={dispatch} />

          <h3>Predict a whole file</h3>
          <p class="hint predict-using">{using}</p>

          <DropZone disabled={disabled} onFile={choose} class="predict-drop">
            <FilePicker id="predict-input" testId="predict-input" accept={DATA_ACCEPT} disabled={disabled} onFile={choose} class="button primary">
              Choose a file with new rows
            </FilePicker>
            <span class="hint">or drag one here</span>
          </DropZone>
          <p class="reasons-choice">
            <input id="reasons-toggle" type="checkbox" data-testid="reasons-toggle" checked={reasons} onChange={(e) => setReasons(e.currentTarget.checked)} />
            <label for="reasons-toggle">Also add a “why” column: the three columns that moved each answer most</label>
          </p>
        </>
      )}

      <div aria-live="polite">
        {state.busy === 'predict' && <p class="status">{spec ? 'Forecasting…' : 'Predicting…'}</p>}
        {state.busy === 'import' && <p class="status">Reading the file…</p>}
        {p && (
          <div class="prediction">
            {p.forecast ? (
              <>
                <p class="status" data-testid="forecast-status">
                  Forecast {p.rows.toLocaleString('en-US')} {p.rows === 1 ? 'value' : 'values'}
                  {p.forecast.seriesCount > 1 ? ` for ${p.forecast.seriesCount} series` : ''}: the next {p.forecast.ahead}.
                </p>
                <NextChart view={p.forecast} />
                {(p.forecast.gaps > 0 || p.forecast.short > 0 || p.forecast.dropped > 0) && (
                  <p class="warning" data-testid="forecast-warning">
                    {p.forecast.dropped > 0 && `${p.forecast.dropped.toLocaleString('en-US')} ${p.forecast.dropped === 1 ? 'row' : 'rows'} of the history had no readable date or value and ${p.forecast.dropped === 1 ? 'was' : 'were'} left out. `}
                    {p.forecast.gaps > 0 && `${p.forecast.gaps.toLocaleString('en-US')} ${p.forecast.gaps === 1 ? 'date is' : 'dates are'} missing inside the history; steps are counted in rows, so the dates of this forecast may be off by that much. `}
                    {p.forecast.short > 0 && `${p.forecast.short === 1 ? 'A history is' : `${p.forecast.short} histories are`} shorter than what the model looks back over, so part of what it learned from is empty here.`}
                  </p>
                )}
                <p class="hint">
                  A forecast is the model’s best guess from the pattern so far. It knows nothing of what has not
                  happened before. Every step is forecast from values at least {ahead} old, so the nearest steps do not
                  use the very latest values. The shaded range, where shown, is how far off it was on the held-back
                  history, not a promise.
                </p>
              </>
            ) : (
              <p class="status">
                Predicted {p.rows.toLocaleString('en-US')} {p.rows === 1 ? 'row' : 'rows'}.
              </p>
            )}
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
            <button type="button" class="primary" data-testid="download-predictions" onClick={() => downloadText(p.forecast ? 'forecast.csv' : 'predictions.csv', p.csv, 'text/csv')}>
              {p.forecast ? 'Download the forecast' : 'Download the predictions'}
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
