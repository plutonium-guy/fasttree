import type { ComponentChildren } from 'preact';
import Papa from 'papaparse';
import { useMemo, useState } from 'preact/hooks';
import { Grid, type GridColumn } from './Grid';
import { Icon } from './icons';
import type { Dispatch } from './App';
import { DATA_ACCEPT, chooseFile } from './open';
import { stepWords } from '../data/forecast';
import { NextChart } from './ForecastChart';
import { Outlook } from './Outlook';
import { yesOf } from './tidy';
import { TryOne } from './TryOne';
import { downloadBytes, downloadText } from './download';
import type { Schema } from '../data/encode';
import { labelNames } from '../model/labels';
import type { PredictionResult } from '../model/predict';
import { LIKELY_FROM, LIKELY_TO } from '../tuner/likely';
import { tableAt } from '../tuner/metrics';
import { CheckChart } from './CheckChart';
import { IN_FILE, WhereContext } from './where';
import { Groups } from './Groups';
import { activeSchema, canPredict, canUseTrainedModel, formatNumber, leaderboard, plainNumber, resultsAreStale, type AppState } from './state';
import { DropZone, FilePicker } from './UploadStep';
import type { XlsxJob, XlsxReply } from '../import/xlsxWorker';

const LEVELS = { large: 'moved a lot', some: 'moved a little', same: 'the same', usual: 'moves as it always did' } as const;

/** Rows of the answer shown on the page; the download holds them all. */
const ANSWERS_SHOWN = 100;

/** The Excel file, built in a worker of its own so the page stays responsive on a big file. */
function excelOf(job: XlsxJob): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('../import/xlsxWorker.ts', import.meta.url), { type: 'module' });
    const end = () => worker.terminate();
    worker.onmessage = (e: MessageEvent<XlsxReply>) => {
      end();
      if (e.data.type === 'done') resolve(e.data.bytes);
      else reject(new Error(e.data.message));
    };
    worker.onerror = () => {
      end();
      reject(new Error('The Excel file could not be made. Download the CSV instead.'));
    };
    worker.postMessage(job);
  });
}

/** The answers as a table, the model's own columns marked, with the file to take away. */
function Answers({ p, from }: { p: PredictionResult; from: string | null }) {
  const [writing, setWriting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const excelFirst = from !== null && /\.(xlsx|xlsm)$/i.test(from);
  const saveExcel = async () => {
    // Short files are done at once; the note appears only when the wait is noticeable.
    const timer = setTimeout(() => setWriting(true), 300);
    setProblem(null);
    try {
      const base = (from ?? '').replace(/\.[^.]*$/, '').replace(/[\\/:*?"<>|]/g, ' ').trim();
      const word = p.forecast ? 'forecast' : 'predictions';
      const bytes = await excelOf({ csv: p.csv, sheetName: word === 'forecast' ? 'Forecast' : 'Predictions', ...(p.added ? { highlight: p.added } : p.forecast ? { prefix: p.forecast.target } : {}) });
      downloadBytes(base ? `${base} ${word}.xlsx` : `${word}.xlsx`, bytes, 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet');
    } catch (e) {
      setProblem(e instanceof Error ? e.message : 'The Excel file could not be made. Download the CSV instead.');
    } finally {
      clearTimeout(timer);
      setWriting(false);
    }
  };
  const excelButton = (
    <button type="button" class={excelFirst ? 'primary' : ''} data-testid="download-xlsx" disabled={writing} onClick={() => void saveExcel()}>
      <Icon name="down" /> {writing ? 'Preparing the Excel file…' : p.forecast ? 'Download the forecast as Excel' : 'Download as Excel'}
    </button>
  );
  const csvButton = (
    <button type="button" class={excelFirst ? '' : 'primary'} data-testid="download-predictions" onClick={() => downloadText(p.forecast ? 'forecast.csv' : 'predictions.csv', p.csv, 'text/csv')}>
      <Icon name="down" /> {p.forecast ? 'Download the forecast' : 'Download the predictions'}{excelFirst ? ' as CSV' : ''}
    </button>
  );
  const { columns, rows } = useMemo(() => {
    const [headers = [], ...rows] = Papa.parse<string[]>(p.csv, { preview: ANSWERS_SHOWN + 1, skipEmptyLines: true }).data;
    const added = new Set(p.added ?? (p.forecast ? headers.filter((h) => h.startsWith(p.forecast!.target)) : []));
    // Two answers: the predicted one as a chip. Only a plain yes/no gets a tick and a cross; neither
    // is coloured as good or bad, since a "yes" (it will break, they will leave) is often the bad one.
    const second = p.probabilityOf;
    const answerAt = second !== null && !p.forecast && p.added ? headers.indexOf(p.added[0]!) : -1;
    const columns = headers.map((name, j): GridColumn => {
      const cells = rows.map((r) => r[j] ?? '').filter((c) => c !== '');
      const marked = added.has(name);
      if (j === answerAt) return { name, marked, pair: { second: second!, yes: yesOf(second!, cells.find((c) => c !== second)) } };
      return {
        name,
        marked,
        numeric: cells.length > 0 && cells.every((c) => Number.isFinite(Number(c))),
        share: marked && /^(probability|chance of )/.test(name),
        // Whole numbers of the file itself may be codes: shown as they are.
        exact: !marked && cells.every((c) => /^\d+$/.test(c)),
      };
    });
    // On the page the model's own columns come first, so the answer is in view without scrolling
    // sideways (on a phone the file's columns alone fill the screen). The download keeps the file's order.
    // A forecast is already short and reads by date first.
    const order = p.forecast ? [...columns.keys()] : [...columns.keys()].sort((a, b) => Number(columns[b]!.marked) - Number(columns[a]!.marked));
    return { columns: order.map((j) => columns[j]!), rows: rows.map((r) => order.map((j) => r[j] ?? '')) };
  }, [p]);
  return (
    <div class="answers">
      <div class="answers-bar">
        <span class="chip">{p.rows > rows.length ? `Showing the first ${rows.length} of ${p.rows.toLocaleString('en-US')} rows; the download has them all` : 'Showing every row'}</span>
      {excelFirst ? <>{excelButton}{csvButton}</> : <>{csvButton}{excelButton}</>}
      {problem && <span class="warning" role="alert">{problem}</span>}
      </div>
      <Grid columns={columns} rows={rows} testId="answers-grid" label="The model’s answers" />
    </div>
  );
}

/** The predicted file held the true answers too: how the model did on it. */
function FileCheck({ state, dispatch, checked, schema }: { state: AppState; dispatch: Dispatch; checked: NonNullable<PredictionResult['checked']>; schema: Schema }) {
  const rows = checked.rows.toLocaleString('en-US');
  const sc = checked.scores;
  const c = checked.check;
  const threshold = schema.threshold ?? 0.5;
  let how: string;
  if (schema.task === 'regression') {
    how = `its guess was off by about ${plainNumber(sc.mae ?? NaN)} on average${sc.r2 !== undefined ? ` (R² ${formatNumber(sc.r2)})` : ''}`;
  } else if (c.kind === 'table' && c.cut && c.cut.pos + c.cut.neg > 0) {
    const t = tableAt(c.cut, threshold);
    how = `it was right ${(((t[0]![0]! + t[1]![1]!) / (c.cut.pos + c.cut.neg)) * 100).toFixed(1)}% of the time${sc.auc !== undefined ? ` (AUC ${formatNumber(sc.auc)})` : ''}`;
  } else {
    how = `it was right ${((sc.accuracy ?? 0) * 100).toFixed(1)}% of the time`;
  }
  return (
    <div class="file-check" data-testid="file-check">
      <p class="understood" data-testid="file-check-summary">
        This file also holds “{checked.target}”. On its {rows} rows with an answer, {how}.
      </p>
      <p class="hint">
        Rows the model has never seen are the fairest test there is. If the file overlaps with the rows it was trained
        on, this flatters it.
      </p>
      <div class="part">
        <h3>Its answers against the true ones</h3>
        <div>
          <WhereContext.Provider value={IN_FILE}>
            <CheckChart check={c} target={checked.target} labels={labelNames(schema)} threshold={threshold} balanced={schema.balanced === true} corrected={schema.calibration !== undefined} />
          </WhereContext.Provider>
        </div>
      </div>
      <Groups state={state} dispatch={dispatch} on="file" />
    </div>
  );
}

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

  const far = p?.drift?.features.filter((f) => f.level === 'large') ?? [];
  const moved = p?.drift?.features.filter((f) => f.level !== 'same') ?? [];
  const schema = activeSchema(state);
  const spec = schema?.forecast;
  const ahead = spec ? stepWords(spec.step, spec.horizon) : '';
  const onScreen = spec !== undefined && !state.useLoaded && state.csv !== null;

  return (
    <section class="predict" aria-labelledby="step-predict">
      <h2 id="step-predict" class="visually-hidden">Use the model</h2>
      <div>
      {spec && schema ? (
        <>
          <h3>{spec.what === 'direction' ? `Will “${schema.target}” be higher in ${ahead.replace(/^1 /, 'a ')}?` : spec.what === 'swing' ? `How far will “${schema.target}” move in ${ahead.replace(/^1 /, 'a ')}?` : `Forecast the next ${ahead.replace(/^1 /, '')}`}</h3>
          <p class="hint predict-using">
            {state.useLoaded && loaded ? using : null} The forecast starts where a history ends.{' '}
            {onScreen ? 'Use the data on screen, or give it a newer file' : 'Give it a file'} with the columns “{spec.date}”, “
            {schema.target}”{spec.series !== null ? `, “${spec.series}”` : ''}
            {spec.carried.length > 0 ? ` and ${spec.carried.map((c) => `“${c}”`).join(', ')}` : ''}: at least{' '}
            {spec.horizon} dated rows{spec.series !== null ? ' per series' : ''}, more is better.
            {(spec.known ?? []).length > 0 && ` After the end of the history, add a row per date to forecast with ${spec.known!.map((c) => `“${c}”`).join(', ')} filled in and “${schema.target}” left empty.`}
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
                  {p.forecast.outlook ? `${p.forecast.ahead.replace(/^\w/, (c) => c.toUpperCase())} from the last date` : `Forecast ${p.rows.toLocaleString('en-US')} ${p.rows === 1 ? 'value' : 'values'}`}
                  {p.forecast.seriesCount > 1 ? ` for ${p.forecast.seriesCount} series` : ''}{p.forecast.outlook ? '.' : `: the next ${p.forecast.ahead}.`}
                </p>
                {p.forecast.outlook ? <Outlook view={p.forecast} /> : <NextChart view={p.forecast} />}
                <Answers p={p} from={state.predictedFrom} />
                {(p.forecast.gaps > 0 || p.forecast.short > 0 || p.forecast.dropped > 0 || p.forecast.blind > 0 || p.forecast.filled > 0) && (
                  <p class="warning" data-testid="forecast-warning">
                    {p.forecast.dropped > 0 && `${p.forecast.dropped.toLocaleString('en-US')} ${p.forecast.dropped === 1 ? 'row' : 'rows'} of the history had no readable date or value and ${p.forecast.dropped === 1 ? 'was' : 'were'} left out. `}
                    {p.forecast.gaps > 0 && `${p.forecast.gaps.toLocaleString('en-US')} ${p.forecast.gaps === 1 ? 'date is' : 'dates are'} missing inside the history; steps are counted in rows, so the dates of this forecast may be off by that much. `}
                    {p.forecast.filled > 0 && `${p.forecast.filled.toLocaleString('en-US')} missing ${p.forecast.filled === 1 ? 'date was' : 'dates were'} ${p.forecast.zero ? 'counted as 0' : `filled with the value before ${p.forecast.filled === 1 ? 'it' : 'them'}`}. `}
                    {p.forecast.blind > 0 && `${p.forecast.blind.toLocaleString('en-US')} of the forecast ${p.forecast.blind === 1 ? 'dates has' : 'dates have'} no value for ${p.forecast.known.map((c) => `“${c}”`).join(', ')}, which the model takes as known in advance: add rows for those dates after the end of the history, with “${p.forecast.target}” left empty. `}
                    {p.forecast.short > 0 && `${p.forecast.short === 1 ? 'A history is' : `${p.forecast.short} histories are`} shorter than what the model looks back over, so part of what it learned from is empty here.`}
                  </p>
                )}
                <p class="hint">
                  A forecast is the model’s best guess from the pattern so far. It knows nothing of what has not
                  happened before. The shaded range, where shown, is how far off it was on the held-back history at
                  that distance, not a promise.
                </p>
              </>
            ) : (
              <>
                <p class="status">
                  Predicted {p.rows.toLocaleString('en-US')} {p.rows === 1 ? 'row' : 'rows'}.
                </p>
                <Answers p={p} from={state.predictedFrom} />
                {p.added?.includes(LIKELY_FROM) && (
                  <p class="hint" data-testid="likely-hint">
                    “{LIKELY_FROM}” and “{LIKELY_TO}” give the range each answer likely lies in: on rows the model had not
                    learned from, {Math.round((schema?.likely?.cover ?? 0.8) * 10)} in 10 true answers landed inside it.
                  </p>
                )}
              </>
            )}
            {p.probabilityOf !== null && (
              <p class="hint" data-testid="probability-of">
                The "chance of {p.probabilityOf}" column is how likely the answer "{p.probabilityOf}" is.
              </p>
            )}
            {p.unseenCategories > 0 && (
              <p class="warning">
                {p.unseenCategories.toLocaleString('en-US')}{' '}
                {p.unseenCategories === 1 ? 'value was a category' : 'values were categories'} the model never saw in
                training, so {p.unseenCategories === 1 ? 'it was' : 'they were'} treated as missing.
              </p>
            )}
            {p.drift && p.drift.features[0] && (
              <div data-testid="drift">
                {far.length > 0 ? (
                  <p class="warning" data-testid="drift-warning">
                    This file looks different from the rows the model learned from: {far.slice(0, 5).map((f) => `“${f.name}”`).join(', ')}{' '}
                    {far.length === 1 ? 'has' : 'have'} moved a lot. Its answers here deserve less
                    trust; if this is how the data now looks, train again on newer rows.
                  </p>
                ) : (
                  <p class="hint" data-testid="drift-ok">
                    {p.drift.features[0].level === 'some'
                      ? `The file looks much like the rows the model learned from; “${p.drift.features[0].name}” has moved a little.`
                      : p.drift.features[0].level === 'usual' || p.drift.features.some((f) => f.level === 'usual')
                        ? 'The history moves on as it did in the data the model learned from.'
                        : 'The file looks like the rows the model learned from.'}
                  </p>
                )}
                {moved.length > 0 && <div class="part">
                  <h4>Columns that have moved</h4>
                  <div>
                    <table class="check-table" data-testid="drift-table">
                      <thead>
                        <tr>
                          <th scope="col">Column</th>
                          <th scope="col">Stability index</th>
                          <th scope="col">Reading</th>
                        </tr>
                      </thead>
                      <tbody>
                        {moved.slice(0, 20).map((f) => (
                          <tr key={f.name}>
                            <th scope="row">{f.name}</th>
                            <td>{f.psi.toFixed(3)}</td>
                            <td>{LEVELS[f.level]}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p class="hint">
                      The population stability index compares how {p.drift.rows.toLocaleString('en-US')} rows of this file are spread over
                      each column with the training rows: under 0.1 nothing to see, from 0.25 a clear change. It says
                      the inputs moved, not whether the answers are wrong.
                    </p>
                  </div>
                </div>}
              </div>
            )}
            {p.unparsedNumbers > 0 && (
              <p class="warning">
                {p.unparsedNumbers.toLocaleString('en-US')} {p.unparsedNumbers === 1 ? 'value' : 'values'} in number
                columns could not be read as numbers, so {p.unparsedNumbers === 1 ? 'it was' : 'they were'} treated as
                missing.
              </p>
            )}
            {p.checked && schema && <FileCheck state={state} dispatch={dispatch} checked={p.checked} schema={schema} />}
          </div>
        )}
      </div>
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
