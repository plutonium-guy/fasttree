import { Fragment } from 'preact';
import { useMemo } from 'preact/hooks';
import { Grid, type GridColumn } from './Grid';
import { DataChecks, JoinFile, MakeColumn } from './DataTools';
import { goals } from './goals';
import { HOLIDAY_COUNTRIES } from '../data/holidays';
import { HowDecided } from './HowDecided';
import { largeFileNotice } from './pace';
import type { Effort } from '../tuner/tune';
import type { Task } from '../types';
import type { Dispatch } from './App';
import { DataCharts } from './DataCharts';
import { FilterPanel } from './FilterPanel';
import { MAX_HORIZON } from '../data/forecast';
import { handOk, canRule, knownOptions, testByChosen, trainingTask, alsoChosen, alsoOptions, canForecast, dateColumns, forecastChoice, seriesOptions, canTrain, featureChoices, featureKind, taskOptions, type AppState } from './state';

const TASK_LABELS: Record<Task, string> = {
  regression: 'a number',
  binary: 'one of two answers',
  multiclass: 'one of several categories',
  multilabel: 'several labels at once',
};

const EFFORTS: { value: Effort; label: string; time: string }[] = [
  { value: 'quick', label: '30 seconds', time: 'about 30 seconds' },
  { value: 'balanced', label: '2 minutes', time: 'about 2 minutes' },
  { value: 'thorough', label: '10 minutes', time: 'about 10 minutes' },
];

/** What the page understood about the chosen column, in one sentence. */
function understood(s: AppState): string | null {
  const d = s.detection;
  if (!d || !d.ok || s.task === null || s.target === null) return null;
  const name = `“${s.target}”`;
  const forecast = forecastChoice(s);
  if (forecast?.what === 'direction') return `The model will say whether ${name} will be higher ${forecast.horizon} ${forecast.horizon === 1 ? 'step' : 'steps'} later than on the last date, with the chance of it.`;
  if (forecast?.what === 'swing') return `The model will say how far ${name} will move, up or down, in ${forecast.horizon} ${forecast.horizon === 1 ? 'step' : 'steps'}.`;
  if (forecast) {
    return `${name} holds numbers over time, so the model will forecast it ${forecast.horizon} ${forecast.horizon === 1 ? 'step' : 'steps'} ahead from its own history${forecast.series !== null ? `, separately for each “${forecast.series}”` : ''}.`;
  }
  if (s.task === 'regression') return `${name} holds numbers, so the model will predict a number.`;
  if (s.task === 'multilabel' && d.multi) {
    return `${name} lists several labels per row (${d.multi.labels.length} different labels, separated by “${d.multi.separator}”), so the model will say for each label whether a row has it. A row with an empty cell has none of them.`;
  }
  const also = alsoChosen(s);
  if (s.task === 'binary' && also.length > 0) {
    return `The model will answer ${also.length + 1} yes/no columns at the same time: ${[s.target, ...also].join(', ')}.`;
  }
  if (s.task === 'binary') {
    const labels = d.classLabels.length === 2 ? ` (${d.classLabels.join(' or ')})` : '';
    return `${name} has two answers${labels}, so the model will pick one of them.`;
  }
  return `${name} has ${d.classLabels.length} different values, so the model will pick one of them.`;
}

/** The first rows of the data. Clicking a column's name chooses it as the one to predict. */
function Preview({ state, dispatch, locked }: { state: AppState; dispatch: Dispatch; locked: boolean }) {
  const csv = state.csv;
  const { target, checked, kinds } = state;
  // A hundred rows of many columns: drawn again only when something in them changes.
  return useMemo(() => {
    if (!csv) return null;
    const used = new Set(featureChoices(state).map((f) => f.name));
    const also = new Set(alsoChosen(state));
    const info = new Map(csv.columns.map((c) => [c.name, c]));
    const columns = csv.headers.map((name): GridColumn => {
      const c = info.get(name);
      const marked = name === target || also.has(name);
      const isDate = csv.reading.dates[name] !== undefined;
      const kind = c ? featureKind(state, c) : null;
      const learns = used.has(name) || (isDate && csv.columns.some((x) => x.derivedFrom === name && used.has(x.name)));
      return {
        name,
        type: c?.made ? 'made' : marked ? 'predict this' : isDate ? 'date' : kind === 'numeric' ? 'number' : 'category',
        numeric: !isDate && (c?.canBeNumber === true),
        // An id or a code stays as it is written.
        exact: c?.kind === 'skip' || c?.kind === 'categorical',
        marked,
        faint: target !== null && !marked && !learns,
      };
    });
    return (
      <Grid
        columns={columns}
        rows={csv.preview}
        testId="preview"
        label="The first rows of your data"
        heading={(c) => (
          <button
            type="button"
            class="column-pick"
            aria-pressed={c.name === target}
            disabled={locked}
            title={`Predict ${c.name}`}
            onClick={() => dispatch({ type: 'targetChosen', target: c.name })}
          >
            {c.name}
          </button>
        )}
      />
    );
    // `state` is read only through the parts listed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [csv, target, checked, kinds, state.also, state.task, locked, dispatch]);
}

const isLocked = (s: AppState): boolean => s.training !== null || s.busy !== null;

/** The data itself, which of its rows are used, and what can be added to it. */
export function DataPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  if (!csv) return null;
  const all = csv.rows <= csv.preview.length;
  const key = state.source ? `${state.source.name}:${state.source.size}:${state.source.lastModified}` : 'none';
  return (
    <section class="data-panel" aria-labelledby="panel-data">
      <h2 id="panel-data" class="visually-hidden">Data</h2>
      {state.training === null && (
        <div class="tools">
          <FilterPanel key={`filter:${key}`} state={state} dispatch={dispatch} />
          <MakeColumn key={`make:${key}`} state={state} dispatch={dispatch} />
          <JoinFile key={`join:${key}`} state={state} dispatch={dispatch} />
        </div>
      )}
      <Preview state={state} dispatch={dispatch} locked={isLocked(state)} />
      <p class="hint grid-note">
        {all ? 'Every row is shown.' : `The first ${csv.preview.length} of ${csv.rows.toLocaleString('en-US')} rows.`}
        {state.training === null && ' Click a column’s name to predict it. Long numbers are shortened: point at one for all of it.'}
      </p>
    </section>
  );
}

export function GraphsPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  return (
    <section class="graphs-panel" aria-labelledby="graphs-title">
      <h2 id="graphs-title">Graphs of your data</h2>
      <DataCharts state={state} dispatch={dispatch} />
    </section>
  );
}

/** Two or three things worth asking of this file, each one click away. */
function Goals({ state, dispatch, locked }: { state: AppState; dispatch: Dispatch; locked: boolean }) {
  const list = useMemo(() => goals(state), [state.csv]); // eslint-disable-line react-hooks/exhaustive-deps
  if (list.length === 0) return null;
  return (
    <section class="area" aria-labelledby="goals-title" data-testid="goals">
      <h3 id="goals-title">What do you want to know?</h3>
      <ul class="goals">
        {list.map((g) => (
          <li key={g.id}>
            <button type="button" data-testid={`goal-${g.id}`} disabled={locked} onClick={() => dispatch({ type: 'goalChosen', goal: g.choice })}>
              <span class="goal-label">{g.label}</span>
              <span class="goal-note">{g.note}</span>
            </button>
          </li>
        ))}
      </ul>
      <p class="hint">Or pick any column below.</p>
    </section>
  );
}

const WHATS = [
  { value: '', label: 'its value on each date' },
  { value: 'direction', label: 'whether it will be higher' },
  { value: 'swing', label: 'how far it will move' },
] as const;

function Forecast({ state, dispatch, locked }: { state: AppState; dispatch: Dispatch; locked: boolean }) {
  const f = state.forecast;
  const chosen = forecastChoice(state);
  const known = chosen ? knownOptions(state, chosen.date, chosen.series) : [];
  const series = seriesOptions(state);
  const change = (c: Partial<AppState['forecast']>) => dispatch({ type: 'forecastChanged', change: c });
  return (
    <section class="area" aria-labelledby="forecast-title">
      <label class="switch" id="forecast-title">
        <input id="forecast-on" type="checkbox" data-testid="forecast-on" checked={f.on} disabled={locked} onChange={(e) => change({ on: e.currentTarget.checked })} />
        Forecast it over time
      </label>
      {!f.on && <p class="hint">For rows that follow one another in time, one per date. Without this, rows are taken on their own.</p>}
      {f.on && (
        <div class="fields">
          <label for="forecast-horizon">Look ahead</label>
          <span class="with-unit" title="A step is the distance between two dates: a day in daily data, a month in monthly data. Daily data without weekends is read as working days.">
            <input id="forecast-horizon" type="number" min={1} max={MAX_HORIZON} step={1} data-testid="forecast-horizon" disabled={locked} value={f.horizon} onInput={(e) => change({ horizon: Number(e.currentTarget.value) })} /> steps
          </span>
          <label for="forecast-what">Ask for</label>
          <select id="forecast-what" data-testid="forecast-what" disabled={locked} value={f.what ?? ''} onChange={(e) => change({ what: e.currentTarget.value === '' ? undefined : (e.currentTarget.value as 'direction' | 'swing') })}>
            {WHATS.map((w) => <option key={w.value} value={w.value}>{w.label}</option>)}
          </select>
          <label for="forecast-date">Dates are in</label>
          <select id="forecast-date" data-testid="forecast-date" disabled={locked} value={chosen?.date ?? ''} onChange={(e) => change({ date: e.currentTarget.value })}>
            {dateColumns(state).map((h) => <option key={h} value={h}>{h}</option>)}
          </select>
          {(series.length > 0 || chosen?.series) && (
            <>
              <label for="forecast-series">Histories</label>
              <select id="forecast-series" data-testid="forecast-series" disabled={locked} value={chosen?.series ?? ''} onChange={(e) => change({ series: e.currentTarget.value === '' ? null : e.currentTarget.value })}>
                <option value="">the whole file is one</option>
                {series.map((h) => <option key={h} value={h}>one per “{h}”</option>)}
              </select>
            </>
          )}
          <label for="forecast-fill">Missing date</label>
          <select id="forecast-fill" data-testid="forecast-fill" disabled={locked} value={f.zero ? 'zero' : 'previous'} title="A level (a price, a stock, a balance) keeps its value; an amount per day (sales, visits) counts as 0." onChange={(e) => change({ zero: e.currentTarget.value === 'zero' })}>
            <option value="previous">keeps the value before it (a price, a stock)</option>
            <option value="zero">counts as 0 (sales, visits)</option>
          </select>
          <label for="forecast-holidays">Holidays</label>
          <select id="forecast-holidays" data-testid="forecast-holidays" disabled={locked} value={f.holidays ?? ''} title="For daily histories: nationwide public holidays, worked out on this page." onChange={(e) => change({ holidays: e.currentTarget.value })}>
            <option value="">not used</option>
            {Object.entries(HOLIDAY_COUNTRIES).map(([code, name]) => <option key={code} value={code}>{name}</option>)}
          </select>
          {known.length > 0 && (
            <fieldset class="known" disabled={locked} title={`Tick a column only if you will really have its values for the dates being forecast, such as a planned price. To forecast, add rows after the end of the history with the date and these filled in, and “${state.target}” left empty.`}>
              <legend>Known in advance</legend>
              {known.map((name) => (
                <label key={name}>
                  <input
                    id={`known-${name}`}
                    type="checkbox"
                    data-testid={`known-${name}`}
                    checked={(chosen?.known ?? []).includes(name)}
                    onChange={(e) => {
                      const rest = (f.known ?? []).filter((x) => x !== name);
                      change({ known: e.currentTarget.checked ? [...rest, name] : rest });
                    }}
                  />
                  {name}
                </label>
              ))}
            </fieldset>
          )}
        </div>
      )}
    </section>
  );
}

/** How it trains: which libraries, how long it searches, or the settings themselves. */
function Training({ state, dispatch, locked }: { state: AppState; dispatch: Dispatch; locked: boolean }) {
  const h = state.hand;
  const hand = (change: Partial<AppState['hand']>) => dispatch({ type: 'handChanged', change });
  return (
    <section class="area" aria-labelledby="training-title">
      <h3 id="training-title">Training</h3>
      <fieldset class="segments" disabled={locked}>
        <legend>Libraries</legend>
        {([['both', 'Both'], ['xgboost', 'XGBoost'], ['lightgbm', 'LightGBM']] as const).map(([value, label]) => (
          <label key={value}>
            <input type="radio" name="engines" data-testid={`engines-${value}`} checked={state.engines === value} onChange={() => dispatch({ type: 'enginesChosen', engines: value })} />
            <span>{label}</span>
          </label>
        ))}
      </fieldset>
      <fieldset class="segments" disabled={locked}>
        <legend>Settings</legend>
        <label title="It tries many settings and keeps the best.">
          <input type="radio" name="hand" data-testid="hand-off" checked={!h.on} onChange={() => hand({ on: false })} />
          <span>Search for the best</span>
        </label>
        <label title="One model per library, with the settings you give.">
          <input type="radio" name="hand" data-testid="hand-on" checked={h.on} onChange={() => hand({ on: true })} />
          <span>By hand</span>
        </label>
      </fieldset>
      {h.on ? (
        <div class="fields">
          <label for="hand-depth" title="How many questions deep a tree may go">Tree depth</label>
          <input id="hand-depth" type="number" min={1} max={12} step={1} data-testid="hand-depth" disabled={locked} value={h.depth} onInput={(e) => hand({ depth: Number(e.currentTarget.value) })} />
          <label for="hand-rate" title="How much of each tree’s advice is taken. Smaller needs more rounds.">Learning rate</label>
          <input id="hand-rate" type="number" min={0.001} max={1} step="any" data-testid="hand-rate" disabled={locked} value={h.rate} onInput={(e) => hand({ rate: Number(e.currentTarget.value) })} />
          <label for="hand-rounds" title="How many trees are added, one after another">Rounds</label>
          <input id="hand-rounds" type="number" min={1} max={2000} step={1} data-testid="hand-rounds" disabled={locked} value={h.rounds} onInput={(e) => hand({ rounds: Number(e.currentTarget.value) })} />
        </div>
      ) : (
        <fieldset class="segments" disabled={locked}>
          <legend>Search for</legend>
          {EFFORTS.map((e) => (
            <label key={e.value}>
              <input id={`effort-${e.value}`} type="radio" name="effort" value={e.value} data-testid={`effort-${e.value}`} checked={state.effort === e.value} onChange={() => dispatch({ type: 'effortChosen', effort: e.value })} />
              <span>{e.label}</span>
            </label>
          ))}
        </fieldset>
      )}
      <label class="switch" title="Uses at most 4 cores, so training may be slower on big computers.">
        <input id="repeatable" type="checkbox" data-testid="repeatable-toggle" checked={state.repeatable} disabled={locked} onChange={(e) => dispatch({ type: 'repeatableToggled', checked: e.currentTarget.checked })} />
        Same result on every computer
      </label>
      <p class="hint">Uses at most 4 cores, so training may be slower on big computers.</p>
    </section>
  );
}

/** What to predict and how. Columns are chosen at the left. */
export function ModelPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  if (!csv) return null;
  const locked = isLocked(state);
  // A forecast uses the other columns as they were earlier, so they cannot give the answer away,
  // unless their future values are said to be known.
  const forecasting = forecastChoice(state) !== null;
  const warnings = state.warnings.filter((w) => w.kind !== 'leak' || !forecasting || (state.forecast.known ?? []).includes(w.column ?? ''));
  const options = taskOptions(state);
  const featureCount = featureChoices(state).length;
  const d = state.detection;
  const effort = EFFORTS.find((e) => e.value === state.effort) ?? EFFORTS[1]!;
  const sentence = understood(state);
  const cores = Math.min(4, Math.max(1, (typeof navigator === 'undefined' ? 1 : navigator.hardwareConcurrency || 1) - 1));
  const bigNotice = canTrain(state) && !state.hand.on ? largeFileNotice(csv.rows, featureCount, state.effort, cores) : null;
  const more = alsoOptions(state);
  const classes = state.task !== null && state.task !== 'regression';
  const testDates = !forecasting && state.task !== null && trainingTask(state) !== 'multilabel' ? dateColumns(state).filter((c) => c !== state.target) : [];
  const ruled = canRule(state) ? featureChoices(state).filter((f) => f.kind === 'numeric') : [];

  return (
    <section class="model-panel" aria-labelledby="step-columns">
      <h2 id="step-columns" class="visually-hidden">Model</h2>
      {state.target === null && <Goals state={state} dispatch={dispatch} locked={locked} />}

      <section class="area">
        <div class="fields">
          <label for="target-select">Predict</label>
          <select id="target-select" data-testid="target-select" value={state.target ?? ''} disabled={locked} onChange={(e) => dispatch({ type: 'targetChosen', target: e.currentTarget.value })}>
            <option value="" disabled>
              Choose a column…
            </option>
            {csv.headers.map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>
          {options.length > 1 && (
            <>
              <label for="task-select">as</label>
              <select id="task-select" data-testid="task-select" value={state.task ?? ''} disabled={locked} onChange={(e) => dispatch({ type: 'taskChosen', task: e.currentTarget.value as Task })}>
                {options.map((t) => (
                  <option key={t} value={t}>
                    {TASK_LABELS[t]}
                  </option>
                ))}
              </select>
            </>
          )}
        </div>
        <div aria-live="polite" class={state.target !== null ? 'detect-live' : undefined}>
          {state.target !== null && state.detecting > 0 && <p class="status">Looking at “{state.target}”…</p>}
          {d && !d.ok && state.detecting === 0 && <p class="warning">{d.error}</p>}
          {sentence && state.detecting === 0 && (
            <p class="understood" data-testid="task-summary" data-task={state.task ?? ''}>
              {sentence}
            </p>
          )}
        </div>
        {bigNotice && <p class="warning" data-testid="large-file-notice">{bigNotice}</p>}
        <p class="hint train-hint" data-testid="train-hint">
          {canTrain(state) ? (state.hand.on ? 'Ready to train with your settings.' : `Ready. Training takes ${effort.time}; you can finish early.`) : trainHint(state, featureCount)}
        </p>
      </section>

      {warnings.length > 0 && state.detecting === 0 && (
        <div class="data-warnings" data-testid="data-warnings">
          <h3>Worth a look before training</h3>
          <ul>
            {warnings.map((w) => (
              <li key={`${w.kind}:${w.column ?? ''}`} data-kind={w.kind}>
                {w.text}{' '}
                {w.column !== undefined &&
                  (state.checked[w.column] === true ? (
                    <button type="button" class="link-button" data-testid={`leave-out-${w.column}`} disabled={locked} onClick={() => dispatch({ type: 'featureToggled', name: w.column!, checked: false })}>
                      Leave “{w.column}” out
                    </button>
                  ) : (
                    <em>Left out.</em>
                  ))}
              </li>
            ))}
          </ul>
        </div>
      )}

      {canForecast(state) && <Forecast state={state} dispatch={dispatch} locked={locked} />}
      <Training state={state} dispatch={dispatch} locked={locked} />

      {(testDates.length > 0 || classes) && (
        <section class="area">
          {testDates.length > 0 && (
            <div class="fields">
              <label for="test-by">Check on</label>
              <select
                id="test-by"
                data-testid="test-by"
                title="Choose the latest rows when the model will be used on times after the ones in the file: it is then judged on a period it has not seen, which is harder and more honest."
                disabled={locked}
                value={testByChosen(state) ?? ''}
                onChange={(e) => dispatch({ type: 'testByChosen', column: e.currentTarget.value === '' ? null : e.currentTarget.value })}
              >
                <option value="">a fifth picked at random</option>
                {testDates.map((c) => (
                  <option key={c} value={c}>
                    the latest fifth by “{c}”
                  </option>
                ))}
              </select>
            </div>
          )}
          {classes && (
            <label class="switch" title="Rows with a rare answer count for more: fewer of them are missed, at the price of more false alarms. With enough rows the chances are corrected afterwards.">
              <input id="balance" type="checkbox" data-testid="balance-toggle" checked={state.balance} disabled={locked} onChange={(e) => dispatch({ type: 'balanceToggled', checked: e.currentTarget.checked })} />
              Pay more attention to rare answers
            </label>
          )}
        </section>
      )}

      <DataChecks state={state} dispatch={dispatch} />

      {more.length > 0 && (
        <details class="fold" open={state.also.length > 0}>
          <summary data-testid="also-toggle">Predict more yes/no columns at the same time</summary>
          <div class="fold-body">
            <p class="hint">Each ticked column gets its own answer and chance, and is no longer used to learn from.</p>
            <fieldset class="ticks" disabled={locked}>
              {more.map((name) => (
                <label key={name}>
                  <input type="checkbox" data-testid={`also-${name}`} checked={state.also.includes(name)} onChange={(e) => dispatch({ type: 'alsoToggled', name, checked: e.currentTarget.checked })} />
                  {name}
                </label>
              ))}
            </fieldset>
          </div>
        </details>
      )}
      {ruled.length > 0 && (
        <details class="fold" data-testid="rules">
          <summary data-testid="rules-toggle">Rules the model must follow</summary>
          <div class="fold-body">
            <p class="hint">
              Demand that a higher value never lowers, or never raises,{' '}
              {state.task === 'binary' && d?.ok && d.classLabels.length === 2 ? `the chance of “${[...d.classLabels].sort()[1]}”` : 'the predicted number'}, everything else
              being equal. It usually costs a little accuracy.
            </p>
            <div class="fields">
              {ruled.map((f) => (
                <Fragment key={f.name}>
                  <label for={`rule-${f.name}`}>{f.name}</label>
                  <select id={`rule-${f.name}`} data-testid={`rule-${f.name}`} disabled={locked} value={String(state.rules[f.name] ?? 0)} onChange={(e) => dispatch({ type: 'ruleChosen', name: f.name, rule: Number(e.currentTarget.value) as 0 | 1 | -1 })}>
                    <option value="0">free</option>
                    <option value="1">higher never lowers it</option>
                    <option value="-1">higher never raises it</option>
                  </select>
                </Fragment>
              ))}
            </div>
          </div>
        </details>
      )}
      {state.detecting === 0 && <HowDecided state={state} dispatch={dispatch} locked={locked} />}
    </section>
  );
}

function trainHint(s: AppState, featureCount: number): string {
  if (s.busy !== null) return 'Please wait…';
  if (s.training !== null) return '';
  if (s.target === null) return 'First choose the column to predict.';
  if (s.detecting > 0) return 'Looking at the column…';
  if (s.task === null) return 'Choose a different column to predict.';
  if (s.hand.on && !handOk(s.hand)) return 'Settings by hand: depth 1 to 12, learning rate above 0 and up to 1, rounds 1 to 2,000.';
  if (s.forecast.on && forecastChoice(s) !== null) return `Look ahead a whole number of steps, from 1 to ${MAX_HORIZON}.`;
  if (featureCount === 0) return 'Tick at least one column to learn from.';
  return '';
}
