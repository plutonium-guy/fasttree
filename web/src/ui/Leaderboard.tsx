import type { ComponentChildren } from 'preact';
import { modelFileName, rawModelDownload } from '../model/modelFile';
import { labelNames } from '../model/labels';
import { pageFileName, modelPage, pageProblem } from '../model/page';
import { pythonProject } from '../model/python';
import { SPACES } from '../tuner/spaces';
import type { Dispatch } from './App';
import { AttemptTable, ScoreLine } from './Attempts';
import { CheckChart, hasDeeper } from './CheckChart';
import { downloadBytes, downloadText } from './download';
import { likelyWords, rangeWords, verdict } from './goals';
import { Groups } from './Groups';
import { Icon } from './icons';
import { PredictStep } from './PredictStep';
import { buildReport } from './report';
import { RunTable } from './Runs';
import { Surprises } from './Surprises';
import { tilesOf } from './tiles';
import { TreeView } from './TreeView';
import { checkedOnSentence, formatNumber, knownEngineLabel, leaderboard, plainNumber, qualitySentence, resultLabel, resultsAreStale, suspectKey, tooGoodFinding, topImportance, type AppState, type Tab } from './state';

const TABS: { tab: Tab; label: string }[] = [
  { tab: 'summary', label: 'Summary' },
  { tab: 'predict', label: 'Predict' },
  { tab: 'details', label: 'Details' },
];

/** The three views of a finished model. All stay on the page, so what was typed in one is there on return. */
function Tabs({ tab, dispatch, views }: { tab: Tab; dispatch: Dispatch; views: Record<Tab, ComponentChildren> }) {
  return (
    <>
      <div class="tabs" role="tablist" aria-label="The model">
        {TABS.map((t, i) => (
          <button
            key={t.tab}
            type="button"
            role="tab"
            id={`tab-${t.tab}`}
            data-testid={`tab-${t.tab}`}
            aria-selected={tab === t.tab}
            aria-controls={`view-${t.tab}`}
            tabIndex={tab === t.tab ? 0 : -1}
            onClick={() => dispatch({ type: 'tabChosen', tab: t.tab })}
            onKeyDown={(e) => {
              const step = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
              if (step === 0) return;
              const next = TABS[(i + step + TABS.length) % TABS.length]!.tab;
              dispatch({ type: 'tabChosen', tab: next });
              document.getElementById(`tab-${next}`)?.focus();
            }}
          >
            {t.label}
          </button>
        ))}
      </div>
      {TABS.map((t) => (
        <div key={t.tab} class="view" role="tabpanel" id={`view-${t.tab}`} aria-labelledby={`tab-${t.tab}`} hidden={tab !== t.tab}>
          {views[t.tab]}
        </div>
      ))}
    </>
  );
}

/** The model's error, or share right, beside the simplest ways to answer. */
function Against({ state }: { state: AppState }) {
  const r = state.results[0];
  const b = r?.baselines;
  const schema = state.models[0]?.schema;
  if (!r || !b || !schema || r.check?.kind === 'backtest') return null;
  const number = schema.task === 'regression';
  const of = (x: { mae?: number; accuracy?: number } | undefined): number | undefined => (number ? x?.mae : x?.accuracy);
  const rows = [
    { key: 'model', name: 'This model', value: of(r.scores) },
    { key: 'linear', name: 'A plain straight-line model', value: of(b.linear) },
    { key: 'simple', name: number ? 'Always the middle value' : 'Always the most common answer', value: of(b.simple) },
  ].filter((x): x is { key: string; name: string; value: number } => x.value !== undefined && Number.isFinite(x.value));
  if (rows.length < 2) return null;
  const top = number ? Math.max(...rows.map((x) => x.value)) || 1 : 1;
  return (
    <section class="part" data-testid="baselines">
      <h3>{number ? 'How far off, beside simpler answers' : 'How often right, beside simpler answers'}</h3>
      <ul class="chart-bars against">
        {rows.map((x) => (
          <li key={x.key} class={x.key === 'model' ? 'is-model' : ''}>
            <span class="chart-bar-name">{x.name}</span>
            <span class="importance-track" aria-hidden="true"><span class="chart-bar-fill" style={{ width: `${((x.value / top) * 100).toFixed(1)}%` }} /></span>
            <span class="chart-bar-value">{number ? plainNumber(x.value) : `${(x.value * 100).toFixed(1)}%`}</span>
          </li>
        ))}
      </ul>
      <p class="hint">All on the same rows. {number ? 'Shorter is better.' : 'Longer is better.'} If the model is not clearly ahead, the simpler answer will do.</p>
    </section>
  );
}

type Level = NonNullable<ReturnType<typeof verdict>>['level'];
const LEVELS: { level: Level; name: string }[] = [
  { level: 'none', name: 'Guessing' },
  { level: 'weak', name: 'Weak' },
  { level: 'useful', name: 'Useful' },
  { level: 'good', name: 'Good' },
];
/** A different shape for each level, so the colour is never the only sign. */
const LEVEL_ICONS = { none: 'cross', weak: 'alert', useful: 'check', good: 'star' } as const;

/** Where the model sits on the four steps from guessing to good. */
function LevelMeter({ level }: { level: Level }) {
  const at = LEVELS.findIndex((l) => l.level === level);
  return (
    <div class="meter" data-testid="verdict-meter" role="img" aria-label={`Step ${at + 1} of 4, from guessing to good: ${LEVELS[at]!.name}`}>
      {LEVELS.map((l, i) => (
        <span key={l.level} class={`is-${l.level}${i === at ? ' is-on' : ''}`}>{l.name}</span>
      ))}
    </div>
  );
}

/** After training: the result looks too good, and rests on one column that may only be known after the answer. */
function TooGoodBox({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const f = tooGoodFinding(state);
  if (!f || state.suspectDismissed === suspectKey(state, f)) return null;
  const target = state.models[0]?.schema.target ?? 'the answer';
  const share = Math.round(f.share * 100);
  return (
    <div class="warning too-good" role="alert" data-testid="too-good">
      <p>
        <strong>This looks too good to be true.</strong>{' '}
        {f.why === 'id'
          ? <>“{f.column}” looks like an ID: almost every row has a value of its own, and the model leans on it ({share}% of its weight). An ID will not help with new rows. </>
          : <>“{f.column}” decides almost every answer ({share}% of the model’s weight). </>}
        If “{f.column}” is only known after “{target}” is, the model will fail on new rows.
      </p>
      <div class="actions">
        <button
          type="button"
          data-testid="too-good-retrain"
          onClick={() => {
            dispatch({ type: 'featureToggled', name: f.column, checked: false });
            dispatch({ type: 'trainPressed' });
          }}
        >
          Train again without “{f.column}”
        </button>
        <button type="button" class="link-button" data-testid="too-good-dismiss" onClick={() => dispatch({ type: 'suspectDismissed' })}>
          Dismiss
        </button>
      </div>
    </div>
  );
}

/** The finished model: the verdict first, then what it can do, and everything behind it. */
export function Results({ state, dispatch, onRevise }: { state: AppState; dispatch: Dispatch; onRevise: () => void }) {
  const rows = leaderboard(state);
  const best = state.results[0];
  const bestRow = rows[0];
  const bestModel = state.models[0];
  if (!best || !bestRow) return null;
  const said = verdict(state);
  const range = rangeWords(state);
  const likely = likelyWords(state);
  const quality = qualitySentence(state);
  return (
    <section class="results" aria-labelledby="step-results">
      <header class="verdict" data-level={said?.level ?? 'useful'} data-testid="verdict">
        <div class="verdict-words">
          <div class="verdict-head">
            {said && (
              <span class="verdict-badge" aria-hidden="true">
                <Icon name={LEVEL_ICONS[said.level]} />
              </span>
            )}
            <h2 id="step-results">{said?.title ?? 'Your model is ready'}</h2>
          </div>
          {said && <LevelMeter level={said.level} />}
          {said && <p class="verdict-why">{said.why}</p>}
          {range && <p class="verdict-range" data-testid="range">{range}</p>}
          {likely && <p class="verdict-range" data-testid="likely-range">{likely}</p>}
          {said && <p class="verdict-next"><strong>Next:</strong> {said.next}</p>}
        </div>
        <div class="head-actions">
          <button type="button" data-testid="revise-button" onClick={onRevise}>
            Change and train again
          </button>
          {bestModel && (
            <button
              type="button"
              data-testid="download-best"
              title="Save the model to a file. It can be loaded here later, on any computer, to predict without training again."
              onClick={() => downloadText(modelFileName(bestModel), JSON.stringify(bestModel), 'application/json')}
            >
              <Icon name="down" /> Save the model
            </button>
          )}
          <details class="more-downloads" data-testid="more-downloads">
            <summary><Icon name="down" /> More downloads</summary>
            <div class="more-list" onClick={(e) => { (e.currentTarget.parentElement as HTMLDetailsElement).open = false; }}>
          {bestModel && (
            <button
              type="button"
              data-testid="download-python"
              title="A zip with the model and a script that prepares new rows the way this page does and predicts them in Python."
              onClick={() => {
                const p = pythonProject(bestModel);
                downloadBytes(p.name, p.bytes, 'application/zip');
              }}
            >
              <Icon name="down" /> Python code
            </button>
          )}
          {bestModel && pageProblem(bestModel) === null && (
            <button
              type="button"
              data-testid="download-page"
              title="One web page with a form for one row and the answer. It works offline, needs no install, and the row never leaves the computer."
              onClick={() => downloadText(pageFileName(bestModel), modelPage(bestModel), 'text/html')}
            >
              <Icon name="down" /> Download a page for this model
            </button>
          )}
          <button type="button" data-testid="report-button" onClick={() => downloadText(`${bestModel?.schema.target.replace(/[^A-Za-z0-9_-]/g, '_') || 'model'}-report.html`, buildReport(state), 'text/html')}>
            <Icon name="down" /> Report
          </button>
            </div>
          </details>
        </div>
      </header>
      <TooGoodBox state={state} dispatch={dispatch} />
      <Tabs
        tab={state.tab}
        dispatch={dispatch}
        views={{
          summary: <Summary state={state} dispatch={dispatch} quality={quality} />,
          predict: <PredictStep state={state} dispatch={dispatch} />,
          details: <Details state={state} dispatch={dispatch} />,
        }}
      />
    </section>
  );
}

function Summary({ state, dispatch, quality }: { state: AppState; dispatch: Dispatch; quality: string | null }) {
  const best = state.results[0]!;
  const bestModel = state.models[0];
  // A forecast that only repeats the last value paid attention to nothing.
  const importance = best.check?.kind === 'backtest' && best.check.keep === 0 ? [] : topImportance(best, 6);
  // A mix counts the attempts of both libraries already.
  const attempts = state.results.filter((r) => !r.blend).reduce((n, r) => n + r.trials, 0);
  const checked = checkedOnSentence(state);
  const rules = Object.entries(bestModel?.schema.monotone ?? {});
  const tiles = tilesOf(state);
  return (
    <>
      {quality && (
        <p class="quality" data-testid="quality">
          {quality}
        </p>
      )}
      <p class="hint">
        {attempts > 2 ? `The best of ${attempts.toLocaleString('en-US')} attempts, made with ` : 'Made with '}
        {resultLabel(best)}.
        {checked && <> <span data-testid="checked-on">{checked}</span></>}
      </p>
      {tiles.length > 0 && (
        <dl class="tiles" data-testid="tiles">
          {tiles.map((t) => (
            <div class="tile" key={t.key} data-testid={`tile-${t.key}`}>
              <dt>{t.label}</dt>
              <dd>
                <span class="tile-value">{t.value}</span>
                <span class="tile-note">{t.note}</span>
              </dd>
            </div>
          ))}
        </dl>
      )}
      {rules.length > 0 && (
        <p class="hint" data-testid="rules-kept">
          Made to keep to a direction: {rules.map(([name, d]) => `a higher “${name}” never ${d === 1 ? 'lowers' : 'raises'} the answer`).join('; ')}.
        </p>
      )}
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
          {bestModel?.schema.forecast
            ? ': the first rows of a history have nothing to look back to, and rows without a date or a value cannot be placed in time.'
            : ' because the column to predict was empty or unreadable there.'}
        </p>
      )}
      <div class={`dash-grid${best.check?.kind === 'backtest' ? ' is-single' : ''}`}>
        <div class="dash-main">
          {best.check && (
            <>
              <h3>How close it gets</h3>
              <Chart state={state} dispatch={dispatch} parts="main" />
            </>
          )}
          {best.check?.kind !== 'backtest' && <Surprises list={best.surprises} target={bestModel?.schema.target ?? 'answer'} />}
        </div>
        <div class="dash-side">
          <Against state={state} />
          {importance.length > 0 && (
            <section class="part">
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
            </section>
          )}
        </div>
      </div>
    </>
  );
}

function Chart({ state, dispatch, parts }: { state: AppState; dispatch: Dispatch; parts: 'main' | 'deeper' }) {
  const check = state.results[0]?.check;
  const schema = state.models[0]?.schema;
  if (!check) return null;
  return (
    <CheckChart
      check={check}
      target={schema?.target ?? 'the column'}
      labels={schema ? labelNames(schema) : []}
      threshold={schema?.threshold ?? 0.5}
      balanced={schema?.balanced === true}
      corrected={schema?.calibration !== undefined}
      parts={parts}
      onThreshold={(value) => dispatch({ type: 'cutoffChosen', value })}
    />
  );
}

function Details({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const rows = leaderboard(state);
  const best = state.results[0]!;
  const bestRow = rows[0]!;
  const bestModel = state.models[0];
  return (
    <>
      <RunTable state={state} dispatch={dispatch} />
      <TreeView key={bestModel?.createdAt ?? ''} state={state} />
      {best.check && hasDeeper(best.check) && <Chart state={state} dispatch={dispatch} parts="deeper" />}
      <Groups state={state} dispatch={dispatch} />
      <section class="part" id="model-details" data-testid="details">
        <h3>The best model of each library</h3>
        <p class="hint">
          {state.results.some((r) => r.blend) ? 'And a mix of the two, where mixing did better on the rows the settings were chosen on. ' : ''}
          {bestRow.metric} is what the search aimed at, on the rows it held back: lower is better.
          {best.checkedOn?.kind === 'test' ? ' The other numbers come from the rows set aside for the final check.' : ''} The starred one is used for predictions.
          {bestModel?.schema.balanced ? ' Rare answers were weighted up, in training and in this score.' : ''}
          {bestModel?.schema.threshold !== undefined ? ' Accuracy here is at a cut-off of 50%, not the one chosen.' : ''}
        </p>
        <ol class="leaderboard">
          {rows.map((row) => {
            const model = state.models[row.index];
            const result = state.results[row.index];
            const raw = model ? rawModelDownload(model) : null;
            return (
              <li class={`leaderboard-row${row.best ? ' is-best' : ''}`} data-testid="leaderboard-row" key={row.index}>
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
                {result && !result.blend && <p class="hint">Tried {result.trials.toLocaleString('en-US')} {result.trials === 1 ? 'setting' : 'settings'}.</p>}
                {result?.blend && <p class="hint">The two models below, their answers mixed in these shares.</p>}
                {model && raw && (
                  <div class="downloads">
                    <button type="button" data-testid="download-model" onClick={() => downloadText(modelFileName(model), JSON.stringify(model), 'application/json')}>
                      Save this model
                    </button>
                    <button type="button" data-testid="download-raw" title={raw.note} onClick={() => downloadText(raw.filename, raw.text)}>
                      Raw library model
                    </button>
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      </section>
      {state.attempts.length > 0 && (
        <section class="part" data-testid="all-attempts">
          <h3>Every attempt</h3>
          <ScoreLine attempts={state.attempts} metric={bestRow.metric} />
          <AttemptTable attempts={state.attempts} metric={bestRow.metric} live={false} />
          <p class="hint">The 25 best are listed. Point at the settings for all of them.</p>
        </section>
      )}
      <Settings state={state} />
    </>
  );
}

function rowsWords(t: { rows: number; filter: string | null }): string {
  const rows = `${t.rows.toLocaleString('en-US')} ${t.rows === 1 ? 'row' : 'rows'}`;
  return t.filter ? `${rows} where ${t.filter}` : `all ${rows}`;
}

/** The search ranges and the chosen settings, for people who know gradient boosting. */
function Settings({ state }: { state: AppState }) {
  return (
    <section class="part settings">
      <h3>Settings searched and chosen</h3>
      <p class="hint">
        Ranges marked “log” are searched on a log scale. The number of boosting rounds is chosen by early stopping on
        held-back rows.
      </p>
      {(['xgboost', 'lightgbm'] as const).filter((e) => state.results.some((r) => r.engine === e && !r.blend)).map((engine) => {
        const r = state.results.find((x) => x.engine === engine && !x.blend);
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
    </section>
  );
}
