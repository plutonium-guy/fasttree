import { modelFileName, rawModelDownload } from '../model/modelFile';
import { labelNames } from '../model/labels';
import { SPACES } from '../tuner/spaces';
import type { Dispatch } from './App';
import { CheckChart } from './CheckChart';
import { downloadText } from './download';
import { formatNumber, knownEngineLabel, leaderboard, qualitySentence, resultsAreStale, topImportance, type AppState } from './state';

/** The finished model: how good it is in plain words, what it looked at, and the details for those who want them. */
export function Results({ state, dispatch, onRevise }: { state: AppState; dispatch: Dispatch; onRevise: () => void }) {
  const rows = leaderboard(state);
  const best = state.results[0];
  const bestRow = rows[0];
  const bestModel = state.models[0];
  if (!best || !bestRow) return null;
  const importance = topImportance(best, 6);
  const quality = qualitySentence(state);
  const attempts = state.results.reduce((n, r) => n + r.trials, 0);

  return (
    <section class="card" aria-labelledby="step-results">
      <h2 id="step-results">Your model is ready</h2>
      {quality && (
        <p class="quality" data-testid="quality">
          {quality}
        </p>
      )}
      <p class="hint">
        The best of {attempts.toLocaleString('en-US')} attempts, made with {bestRow.engine}.
      </p>
      {state.previous && state.trainedOn && (
        <p class="compare" data-testid="compare">
          <strong>Before</strong> ({rowsWords(state.previous)}): {state.previous.quality}
          <br />
          <strong>Now</strong> ({rowsWords(state.trainedOn)}): see above.
        </p>
      )}
      {resultsAreStale(state) && state.trainedOn && (
        <p class="warning" data-testid="stale">
          This model was trained on {rowsWords(state.trainedOn)}. The rows have changed since; it still works, and you
          can train again to learn from the rows now chosen. The two results will be shown side by side.
        </p>
      )}
      {state.droppedRows > 0 && (
        <p class="warning">
          {state.droppedRows.toLocaleString('en-US')} {state.droppedRows === 1 ? 'row was' : 'rows were'} left out
          {best.check?.kind === 'backtest'
            ? ': the first rows of a history have nothing to look back to, and rows without a date or a value cannot be placed in time.'
            : ' because the column to predict was empty or unreadable there.'}
        </p>
      )}

      {best.check && (
        <>
          <h3>How close it gets</h3>
          <CheckChart
            check={best.check}
            target={bestModel?.schema.target ?? 'the column'}
            labels={bestModel ? labelNames(bestModel.schema) : []}
            threshold={bestModel?.schema.threshold ?? 0.5}
            balanced={bestModel?.schema.balanced === true}
            onThreshold={(value) => dispatch({ type: 'cutoffChosen', value })}
          />
        </>
      )}

      {importance.length > 0 && (
        <>
          <h3>What it paid most attention to</h3>
          <ul class="importance">
            {importance.map((f) => (
              <li key={f.name}>
                <span class="importance-name" title={f.name}>
                  {f.name}
                </span>
                <span class="importance-track" aria-hidden="true">
                  <span class="importance-bar" style={{ width: `${(f.share * 100).toFixed(1)}%` }} />
                </span>
                <span class="importance-value">{Math.round(f.share * 100)}%</span>
              </li>
            ))}
          </ul>
          <p class="hint">Each column compared with the most useful one.</p>
        </>
      )}

      <div class="actions">
        {bestModel && (
          <button
            type="button"
            data-testid="download-best"
            onClick={() => downloadText(modelFileName(bestModel), JSON.stringify(bestModel), 'application/json')}
          >
            Save the model to a file
          </button>
        )}
        <button type="button" data-testid="revise-button" onClick={onRevise}>
          Change something and train again
        </button>
      </div>
      <p class="hint">A saved model can be loaded here later, on any computer, to predict without training again.</p>

      <details class="fold" data-testid="details">
        <summary data-testid="details-toggle">Scores, both models and the settings used</summary>
        <div class="fold-body">
          <p class="hint">
            Each library's best model, checked on rows it did not learn from. {bestRow.metric} measures the size of its
            mistakes: lower is better. The starred one is used for predictions.
            {bestModel?.schema.balanced ? ' Rare answers were weighted up, in training and in this score.' : ''}
            {bestModel?.schema.threshold !== undefined ? ' Accuracy here is at a cut-off of 50%, not the one chosen above.' : ''}
          </p>
          <ol class="leaderboard">
            {rows.map((row) => {
              const model = state.models[row.index];
              const result = state.results[row.index];
              const raw = model ? rawModelDownload(model) : null;
              return (
                <li class={`leaderboard-row${row.best ? ' is-best' : ''}`} data-testid="leaderboard-row" key={row.engine}>
                  <div class="row-head">
                    <span class="engine-name">{row.engine}</span>
                    {row.best && (
                      <span class="best-badge">
                        <span aria-hidden="true">★</span> best
                      </span>
                    )}
                  </div>
                  <dl class="scores">
                    <div>
                      <dt>{row.metric}</dt>
                      <dd>{row.value}</dd>
                    </div>
                    {row.extras.map((x) => (
                      <div key={x.label}>
                        <dt>{x.label}</dt>
                        <dd>{x.value}</dd>
                      </div>
                    ))}
                  </dl>
                  {result && <p class="hint">Tried {result.trials.toLocaleString('en-US')} settings.</p>}
                  {model && raw && (
                    <div class="downloads">
                      <button
                        type="button"
                        data-testid="download-model"
                        onClick={() => downloadText(modelFileName(model), JSON.stringify(model), 'application/json')}
                      >
                        Save this model
                      </button>
                      <button type="button" data-testid="download-raw" onClick={() => downloadText(raw.filename, raw.text)}>
                        Raw model for Python
                      </button>
                      <details class="raw-note">
                        <summary>What Python needs to know</summary>
                        <pre>{raw.note}</pre>
                      </details>
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
          <Settings state={state} />
        </div>
      </details>
    </section>
  );
}

function rowsWords(t: { rows: number; filter: string | null }): string {
  const rows = `${t.rows.toLocaleString('en-US')} ${t.rows === 1 ? 'row' : 'rows'}`;
  return t.filter ? `${rows} where ${t.filter}` : `all ${rows}`;
}

/** The search ranges and the chosen settings, for people who know gradient boosting. */
function Settings({ state }: { state: AppState }) {
  return (
    <div class="settings">
      <h3>Settings searched and chosen</h3>
      <p class="hint">
        Ranges marked “log” are searched on a log scale. The number of boosting rounds is chosen by early stopping on
        held-back rows.
      </p>
      {(['xgboost', 'lightgbm'] as const).map((engine) => {
        const r = state.results.find((x) => x.engine === engine);
        return (
          <div key={engine} class="settings-engine">
            <h4>{knownEngineLabel(state, engine)}</h4>
            <table>
              <thead>
                <tr>
                  <th scope="col">Parameter</th>
                  <th scope="col">Range searched</th>
                  {r && <th scope="col">Chosen</th>}
                </tr>
              </thead>
              <tbody>
                {SPACES[engine].map((p) => {
                  const chosen = r?.params[p.name];
                  return (
                    <tr key={p.name}>
                      <td>
                        <code>{p.name}</code>
                      </td>
                      <td>
                        {p.low} – {p.high}
                        {p.type === 'int' ? ' (whole numbers)' : ''}
                        {p.log ? ' (log)' : ''}
                      </td>
                      {r && <td>{chosen === undefined ? '–' : formatNumber(chosen)}</td>}
                    </tr>
                  );
                })}
                {r && (
                  <tr>
                    <td>boosting rounds</td>
                    <td>early stopping</td>
                    <td>{r.rounds}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        );
      })}
    </div>
  );
}
