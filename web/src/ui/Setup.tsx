import { useMemo } from 'preact/hooks';
import { Grid, type GridColumn } from './Grid';
import { Icon } from './icons';
import { HOLIDAY_COUNTRIES } from '../data/holidays';
import { HowDecided } from './HowDecided';
import type { Effort } from '../tuner/tune';
import type { Task } from '../types';
import type { Dispatch } from './App';
import { DataCharts } from './DataCharts';
import { FilterPanel } from './FilterPanel';
import { MAX_HORIZON } from '../data/forecast';
import { canRule, knownOptions, testByChosen, trainingTask, alsoChosen, alsoOptions, canForecast, dateColumns, forecastChoice, seriesOptions, canTrain, featureChoices, featureKind, taskOptions, type AppState, type FeatureKind } from './state';

const TASK_LABELS: Record<Task, string> = {
  regression: 'a number',
  binary: 'one of two answers',
  multiclass: 'one of several categories',
  multilabel: 'several labels at once',
};

/** The shortcut for training, as this computer writes it. */
const RUN_KEYS = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.userAgent) ? '⌘↵' : 'Ctrl ↵';

const EFFORTS: { value: Effort; label: string; time: string }[] = [
  { value: 'quick', label: 'Quick', time: 'about 30 seconds' },
  { value: 'balanced', label: 'Balanced', time: 'about 2 minutes' },
  { value: 'thorough', label: 'Thorough', time: 'about 10 minutes' },
];

/** What the page understood about the chosen column, in one sentence. */
function understood(s: AppState): string | null {
  const d = s.detection;
  if (!d || !d.ok || s.task === null || s.target === null) return null;
  const name = `“${s.target}”`;
  const forecast = forecastChoice(s);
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
        type: marked ? 'predict this' : isDate ? 'date' : kind === 'numeric' ? 'number' : 'category',
        numeric: !isDate && kind === 'numeric',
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

/** The data itself, and which of its rows are used. */
export function DataPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  if (!csv) return null;
  const all = csv.rows <= csv.preview.length;
  return (
    <section class="card panel data-panel" aria-labelledby="panel-data">
      <header class="panel-head">
        <h2 id="panel-data">Data</h2>
        <span class="chip">{all ? 'every row' : `first ${csv.preview.length}`}</span>
        {state.training === null && <span class="hint panel-tip">Click a column’s name to predict it.</span>}
      </header>
      {state.training === null && (
        <FilterPanel key={state.source ? `${state.source.name}:${state.source.size}:${state.source.lastModified}` : 'none'} state={state} dispatch={dispatch} />
      )}
      <Preview state={state} dispatch={dispatch} locked={isLocked(state)} />
    </section>
  );
}

export function GraphsPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  return (
    <details class="card panel graphs-panel" open>
      <summary class="panel-head" data-testid="charts-toggle">
        Graphs of your data
      </summary>
      <div class="panel-body">
        <DataCharts state={state} dispatch={dispatch} />
      </div>
    </details>
  );
}

/** What to predict and how, with the button that starts it always in view. */
export function ModelPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  if (!csv) return null;
  const locked = isLocked(state);
  // A forecast uses the other columns as they were earlier, so they cannot give the answer away,
  // unless their future values are said to be known.
  const warnings = state.warnings.filter((w) => w.kind !== 'leak' || forecastChoice(state) === null || (state.forecast.known ?? []).includes(w.column ?? ''));
  const options = taskOptions(state);
  const featureCount = featureChoices(state).length;
  const otherCount = csv.columns.filter((c) => c.name !== state.target).length;
  const d = state.detection;
  const effort = EFFORTS.find((e) => e.value === state.effort) ?? EFFORTS[1]!;
  const sentence = understood(state);
  const more = alsoOptions(state);
  const classes = state.task !== null && state.task !== 'regression';

  return (
    <section class="card panel model-panel" aria-labelledby="step-columns">
      <header class="panel-head">
        <h2 id="step-columns">Model</h2>
        <button type="button" class="primary run" data-testid="train-button" disabled={!canTrain(state)} onClick={() => dispatch({ type: 'trainPressed' })}>
          <Icon name="play" /> Train <kbd aria-hidden="true">{RUN_KEYS}</kbd>
        </button>
      </header>
      <div class="panel-body">

      <div class="field-row">
        <label for="target-select">Predict</label>
        <select
          id="target-select"
          data-testid="target-select"
          value={state.target ?? ''}
          disabled={locked}
          onChange={(e) => dispatch({ type: 'targetChosen', target: e.currentTarget.value })}
        >
          <option value="" disabled>
            Choose a column…
          </option>
          {csv.headers.map((h) => (
            <option key={h} value={h}>
              {h}
            </option>
          ))}
        </select>
      </div>

      <p class="hint train-hint" data-testid="train-hint">
        {canTrain(state) ? `Training takes ${effort.time}. You can finish early.` : trainHint(state, featureCount)}
      </p>

      <div aria-live="polite">
        {state.target !== null && state.detecting > 0 && <p class="status">Looking at “{state.target}”…</p>}
        {d && !d.ok && state.detecting === 0 && <p class="warning">{d.error}</p>}
        {sentence && state.detecting === 0 && (
          <p class="understood" data-testid="task-summary" data-task={state.task ?? ''}>
            {sentence}
          </p>
        )}
      </div>
      {warnings.length > 0 && state.detecting === 0 && (
        <div class="data-warnings" data-testid="data-warnings">
          <h3>Worth a look before training</h3>
          <ul>
            {warnings.map((w) => (
              <li key={`${w.kind}:${w.column ?? ''}`} data-kind={w.kind}>
                {w.text}{' '}
                {w.column !== undefined &&
                  (state.checked[w.column] === true ? (
                    <button
                      type="button"
                      class="link-button"
                      data-testid={`leave-out-${w.column}`}
                      disabled={locked}
                      onClick={() => dispatch({ type: 'featureToggled', name: w.column!, checked: false })}
                    >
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
      {options.length > 1 && (
        <div class="field-row field-quiet">
          <label for="task-select">Not right? Predict it as</label>
          <select
            id="task-select"
            data-testid="task-select"
            value={state.task ?? ''}
            disabled={locked}
            onChange={(e) => dispatch({ type: 'taskChosen', task: e.currentTarget.value as Task })}
          >
            {options.map((t) => (
              <option key={t} value={t}>
                {TASK_LABELS[t]}
              </option>
            ))}
          </select>
        </div>
      )}

      {state.detecting === 0 && <HowDecided state={state} dispatch={dispatch} locked={locked} />}

      {more.length > 0 && (
        <details class="fold" open={state.also.length > 0}>
          <summary data-testid="also-toggle">Predict more yes/no columns at the same time</summary>
          <div class="fold-body">
            <p class="hint">
              Tick the other columns the model should answer for every row. Each ticked column gets its own answer and
              its own chance, and is no longer used to learn from.
            </p>
            <fieldset class="columns" disabled={locked}>
              {more.map((name, i) => (
                <div class="column-choice" key={name}>
                  <input
                    id={`also-${i}`}
                    type="checkbox"
                    data-testid={`also-${name}`}
                    checked={state.also.includes(name)}
                    onChange={(e) => dispatch({ type: 'alsoToggled', name, checked: e.currentTarget.checked })}
                  />
                  <label for={`also-${i}`}>
                    <span class="column-name">{name}</span>
                  </label>
                </div>
              ))}
            </fieldset>
          </div>
        </details>
      )}

      {canForecast(state) && (
        <details class="fold" open={state.forecast.on}>
          <summary data-testid="forecast-toggle">Forecast it over time</summary>
          <div class="fold-body">
            <div class="column-choice">
              <input
                id="forecast-on"
                type="checkbox"
                data-testid="forecast-on"
                checked={state.forecast.on}
                disabled={locked}
                onChange={(e) => dispatch({ type: 'forecastChanged', change: { on: e.currentTarget.checked } })}
              />
              <label for="forecast-on">
                <span class="column-name">The rows are a history: forecast future values of “{state.target}”</span>
              </label>
            </div>
            <p class="hint">
              For values that follow one another in time, such as sales per day or a balance per month, with one row
              per date. The model then learns from earlier values and is checked on the latest part of the history,
              which it never sees while learning. Without this, rows are mixed at random and a model of a history looks
              better than it is.
            </p>
            {state.forecast.on && (
              <>
                <div class="field-row">
                  <label for="forecast-date">Dates are in</label>
                  <select
                    id="forecast-date"
                    data-testid="forecast-date"
                    disabled={locked}
                    value={forecastChoice(state)?.date ?? ''}
                    onChange={(e) => dispatch({ type: 'forecastChanged', change: { date: e.currentTarget.value } })}
                  >
                    {dateColumns(state).map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </div>
                <div class="field-row">
                  <label for="forecast-series">Separate histories</label>
                  <select
                    id="forecast-series"
                    data-testid="forecast-series"
                    disabled={locked}
                    value={forecastChoice(state)?.series ?? ''}
                    onChange={(e) => dispatch({ type: 'forecastChanged', change: { series: e.currentTarget.value === '' ? null : e.currentTarget.value } })}
                  >
                    <option value="">No: the whole file is one history</option>
                    {seriesOptions(state).map((h) => (
                      <option key={h} value={h}>
                        One per “{h}”
                      </option>
                    ))}
                  </select>
                </div>
                <div class="field-row">
                  <label for="forecast-horizon">Look ahead</label>
                  <input
                    id="forecast-horizon"
                    type="number"
                    min={1}
                    max={MAX_HORIZON}
                    step={1}
                    data-testid="forecast-horizon"
                    disabled={locked}
                    value={state.forecast.horizon}
                    onInput={(e) => dispatch({ type: 'forecastChanged', change: { horizon: Number(e.currentTarget.value) } })}
                  />
                  <span class="hint">steps. A step is the distance between two rows of a history: a day in daily data, a month in monthly data.</span>
                </div>
                <p class="hint">
                  It forecasts every step up to that one; near steps get models of their own, so they use the newest
                  values. Daily data without weekends is read as working days. The ticked columns below are used
                  as they were at the time the forecast is made; the date’s own month, weekday and so on are those of
                  the day being forecast.
                </p>
                <div class="field-row">
                  <label for="forecast-fill">A date missing from the file</label>
                  <select
                    id="forecast-fill"
                    data-testid="forecast-fill"
                    disabled={locked}
                    value={state.forecast.zero ? 'zero' : 'previous'}
                    onChange={(e) => dispatch({ type: 'forecastChanged', change: { zero: e.currentTarget.value === 'zero' } })}
                  >
                    <option value="previous">keeps the value before it (a level: a price, a stock, a balance)</option>
                    <option value="zero">counts as 0 (an amount per day: sales, visits, payments)</option>
                  </select>
                </div>
                <div class="field-row">
                  <label for="forecast-holidays">Public holidays of</label>
                  <select
                    id="forecast-holidays"
                    data-testid="forecast-holidays"
                    disabled={locked}
                    value={state.forecast.holidays ?? ''}
                    onChange={(e) => dispatch({ type: 'forecastChanged', change: { holidays: e.currentTarget.value } })}
                  >
                    <option value="">no country: do not use holidays</option>
                    {Object.entries(HOLIDAY_COUNTRIES).map(([code, name]) => (
                      <option key={code} value={code}>
                        {name}
                      </option>
                    ))}
                  </select>
                  <span class="hint">
                    For daily histories: the model is told which days are public holidays and how far the next one is.
                    Worked out from the calendar on this page, nationwide holidays only; for others, add a column and
                    tick it as known in advance.
                  </span>
                </div>
                {(() => {
                  const f = forecastChoice(state);
                  const options = f ? knownOptions(state, f.date, f.series) : [];
                  if (!f || options.length === 0) return null;
                  const chosen = new Set(f.known ?? []);
                  return (
                    <fieldset class="known" disabled={locked}>
                      <legend>Known in advance</legend>
                      <p class="hint">
                        Tick a column only if you will really have its values for the dates being forecast: a planned
                        price, a promotion, a holiday. The model then uses the value of the day itself. To forecast,
                        add rows after the end of the history with the date and these columns filled in, and
                        “{state.target}” left empty.
                      </p>
                      {options.map((name) => (
                        <div class="column-choice" key={name}>
                          <input
                            id={`known-${name}`}
                            type="checkbox"
                            data-testid={`known-${name}`}
                            checked={chosen.has(name)}
                            onChange={(e) => {
                              const rest = (state.forecast.known ?? []).filter((x) => x !== name);
                              dispatch({ type: 'forecastChanged', change: { known: e.currentTarget.checked ? [...rest, name] : rest } });
                            }}
                          />
                          <label for={`known-${name}`}>
                            <span class="column-name">{name}</span>
                          </label>
                        </div>
                      ))}
                    </fieldset>
                  );
                })()}
              </>
            )}
          </div>
        </details>
      )}

      <details class="fold">
        <summary data-testid="options-toggle">
          Choose the columns it learns from, and how long it searches
          <span class="fold-now">
            {' '}
            Now: {featureCount} of {otherCount} {otherCount === 1 ? 'column' : 'columns'}, {effort.time}.
          </span>
        </summary>
        <div class="fold-body">
          <h3 id="step-features">Columns it learns from</h3>
          <p class="hint">
            Untick anything that could not help, or that would not be known at the time of a real prediction. Columns
            that look like IDs or one repeated value start unticked. A date is used through its year, month, day and
            weekday.
          </p>
          <fieldset class="columns" aria-labelledby="step-features" disabled={locked}>
            {csv.columns
              .filter((c) => c.name !== state.target && !alsoChosen(state).includes(c.name))
              .map((c, i) => {
                const id = `col-${i}`;
                return (
                  <div class="column-choice" key={c.name}>
                    <input
                      id={id}
                      type="checkbox"
                      checked={state.checked[c.name] === true}
                      onChange={(e) => dispatch({ type: 'featureToggled', name: c.name, checked: e.currentTarget.checked })}
                    />
                    <label for={id}>
                      <span class="column-name">{c.name}</span>
                    </label>
                    <select
                      class="column-kind"
                      data-testid={`kind-${c.name}`}
                      aria-label={`Read ${c.name} as`}
                      title={c.canBeNumber ? undefined : 'This column does not hold numbers, so it can only be a category.'}
                      value={featureKind(state, c)}
                      disabled={!c.canBeNumber}
                      onChange={(e) => dispatch({ type: 'kindChosen', name: c.name, kind: e.currentTarget.value as FeatureKind })}
                    >
                      <option value="numeric">a number</option>
                      <option value="categorical">a category</option>
                    </select>
                    {(c.kind === 'skip' || c.derivedFrom !== undefined) && <p class="column-reason">{c.reason}</p>}
                  </div>
                );
              })}
          </fieldset>

          {classes && (
            <>
              <h3 id="step-balance">Rare answers</h3>
              <div class="column-choice">
                <input
                  id="balance"
                  type="checkbox"
                  data-testid="balance-toggle"
                  checked={state.balance}
                  disabled={locked}
                  onChange={(e) => dispatch({ type: 'balanceToggled', checked: e.currentTarget.checked })}
                />
                <label for="balance">
                  <span class="column-name">Pay more attention to rare answers</span>
                </label>
              </div>
              <p class="hint">
                Rows with a rare answer then count for more, so the model misses fewer of them, at the price of more
                false alarms. For two answers with enough rows, the chances it gives are corrected afterwards so
                that they are true frequencies again; otherwise they lean towards rare answers.
              </p>
            </>
          )}

          {forecastChoice(state) === null && state.task !== null && trainingTask(state) !== 'multilabel' && dateColumns(state).filter((c) => c !== state.target).length > 0 && (
            <div class="field-row">
              <label for="test-by">Rows set aside for the final check</label>
              <select
                id="test-by"
                data-testid="test-by"
                disabled={locked}
                value={testByChosen(state) ?? ''}
                onChange={(e) => dispatch({ type: 'testByChosen', column: e.currentTarget.value === '' ? null : e.currentTarget.value })}
              >
                <option value="">a fifth picked at random</option>
                {dateColumns(state).filter((c) => c !== state.target).map((c) => (
                  <option key={c} value={c}>
                    the latest fifth by “{c}”
                  </option>
                ))}
              </select>
              <span class="hint">
                Choose the latest rows when the model will be used on times after the ones in the file (loans granted
                later, next month’s customers): it is then judged on a period it has not seen, which is harder and more
                honest than random rows.
              </span>
            </div>
          )}

          {canRule(state) && featureChoices(state).some((f) => f.kind === 'numeric') && (
            <details class="fold" data-testid="rules">
              <summary data-testid="rules-toggle">Rules the model must follow</summary>
              <div class="fold-body">
                <p class="hint">
                  For a number column, you can demand that a higher value never lowers, or never raises,{' '}
                  {state.task === 'binary' && state.detection?.ok && state.detection.classLabels.length === 2
                    ? `the chance of “${[...state.detection.classLabels].sort()[1]}”`
                    : 'the predicted number'}
                  , everything else being equal. Use it where you know the direction and need the model to respect it
                  (a higher income must never look riskier). It usually costs a little accuracy.
                </p>
                {featureChoices(state).filter((f) => f.kind === 'numeric').map((f) => (
                  <div class="field-row" key={f.name}>
                    <label for={`rule-${f.name}`}>{f.name}</label>
                    <select
                      id={`rule-${f.name}`}
                      data-testid={`rule-${f.name}`}
                      disabled={locked}
                      value={String(state.rules[f.name] ?? 0)}
                      onChange={(e) => dispatch({ type: 'ruleChosen', name: f.name, rule: Number(e.currentTarget.value) as 0 | 1 | -1 })}
                    >
                      <option value="0">free</option>
                      <option value="1">higher never lowers it</option>
                      <option value="-1">higher never raises it</option>
                    </select>
                  </div>
                ))}
              </div>
            </details>
          )}

          <h3 id="step-effort">How long it searches</h3>
          <p class="hint">It tries many settings and keeps the best. Longer usually gives a slightly better model.</p>
          <fieldset class="efforts" aria-labelledby="step-effort" disabled={locked}>
            {EFFORTS.map((e) => (
              <div class="effort-choice" key={e.value}>
                <input
                  id={`effort-${e.value}`}
                  type="radio"
                  name="effort"
                  value={e.value}
                  data-testid={`effort-${e.value}`}
                  checked={state.effort === e.value}
                  onChange={() => dispatch({ type: 'effortChosen', effort: e.value })}
                />
                <label for={`effort-${e.value}`}>
                  {e.label} <span class="hint">({e.time})</span>
                </label>
              </div>
            ))}
          </fieldset>
        </div>
      </details>
      </div>
    </section>
  );
}

function trainHint(s: AppState, featureCount: number): string {
  if (s.busy !== null) return 'Please wait…';
  if (s.training !== null) return '';
  if (s.target === null) return 'First choose the column to predict.';
  if (s.detecting > 0) return 'Looking at the column…';
  if (s.task === null) return 'Choose a different column to predict.';
  if (s.forecast.on && forecastChoice(s) !== null) return `Look ahead a whole number of steps, from 1 to ${MAX_HORIZON}.`;
  if (featureCount === 0) return 'Tick at least one column to learn from.';
  return '';
}
