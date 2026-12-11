import { modelFileName, rawModelDownload } from '../model/modelFile';
import { SPACES } from '../tuner/spaces';
import { downloadText } from './download';
import { engineLabel, formatNumber, leaderboard, topImportance, type AppState } from './state';

export function Leaderboard({ state }: { state: AppState }) {
  const rows = leaderboard(state);
  const best = state.results[0];
  const importance = best ? topImportance(best) : [];

  return (
    <section class="step" aria-labelledby="step-results">
      <h2 id="step-results">Results</h2>
      <p class="hint">
        Each library's best model, checked on rows it did not learn from. The score measures the size of its mistakes:
        lower is better. The starred model is the one used for predictions below.
      </p>
      {state.droppedRows > 0 && (
        <p class="warning">
          {state.droppedRows.toLocaleString('en-US')} {state.droppedRows === 1 ? 'row was' : 'rows were'} left out
          because the column to predict was empty or unreadable there.
        </p>
      )}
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
                    Download model
                  </button>
                  <button
                    type="button"
                    class="secondary"
                    data-testid="download-raw"
                    onClick={() => downloadText(raw.filename, raw.text)}
                  >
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
      <p class="hint">“Download model” saves a file you can load in the Predict step later, on any computer.</p>

      {importance.length > 0 && (
        <>
          <h3>Columns that mattered most</h3>
          <p class="hint">How much each column helped the best model, compared with the most useful one.</p>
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
        </>
      )}
    </section>
  );
}

/** The search ranges, and once trained the chosen settings. Closed by default. */
export function Advanced({ state }: { state: AppState }) {
  return (
    <details class="advanced">
      <summary>Advanced</summary>
      <p class="hint">
        For people who know gradient boosting: the hyperparameter ranges searched for each library, and the values
        chosen. Ranges marked “log” are searched on a log scale. The number of boosting rounds is chosen by early
        stopping on held-back rows.
      </p>
      {(['xgboost', 'lightgbm'] as const).map((engine) => {
        const r = state.results.find((x) => x.engine === engine);
        return (
          <div key={engine} class="advanced-engine">
            <h3>{r ? engineLabel(engine, r.version) : engineLabel(engine)}</h3>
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
    </details>
  );
}
