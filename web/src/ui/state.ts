// The page's state and the pure reducer that drives it. Requests for the worker are not sent
// from here: each transition lists them in `outbox`, and App sends them.
import { tooGoodCheck, type TooGoodFinding } from './tooGood';
import type { ColumnSummary } from '../data/describe';
import type { ColumnInfo, TaskDetection } from '../data/detect';
import type { Schema } from '../data/encode';
import { MAX_HORIZON, stepWords, type ForecastChoice } from '../data/forecast';
import type { GroupSummary } from '../data/groups';
import type { Reading } from '../data/reading';
import type { DataCheck, Fix } from '../data/checks';
import { NO_RECIPE, isPlain, type Recipe } from '../data/recipe';
import type { DataWarning } from '../data/warnings';
import type { Condition, Joiner } from '../filter/conditions';
import type { ModelFile } from '../model/modelFile';
import type { OneAnswer, PredictionResult, WhatIf } from '../model/predict';
import { snapCut, tableAt } from '../tuner/metrics';
import { BUDGETS, type Attempt, type Effort, type HandSettings } from '../tuner/tune';
import type { EngineName, Task } from '../types';
import type { FeatureChoice, Request, Response, TrainedResult } from '../worker/protocol';

/** Time budget per effort level, in ms (the tuner's own numbers). */
export const BUDGET_MS: Record<Effort, number> = BUDGETS;

export type UiEvent =
  | { type: 'csvChosen'; file: File }
  /** An Excel or Parquet file is being turned into CSV; `csvChosen` or `predictFileChosen` follows, or `importFailed`. */
  | { type: 'importing'; name: string; purpose: 'data' | 'predict' }
  | { type: 'importFailed'; message: string }
  /** `file` holds the rows the filter kept; a null `filter` means all rows of the chosen file again. */
  | { type: 'filterApplied'; file: File; filter: AppliedFilter | null }
  | { type: 'targetChosen'; target: string }
  /** Show the pictures of this column. */
  | { type: 'lookAt'; column: string }
  | { type: 'taskChosen'; task: Task }
  /** A way to predict the column, forecasting included. */
  | { type: 'wayChosen'; way: Task | 'forecast' }
  | { type: 'featureToggled'; name: string; checked: boolean }
  | { type: 'kindChosen'; name: string; kind: FeatureKind }
  | { type: 'effortChosen'; effort: Effort }
  /** Weight rare answers up in the next training. */
  | { type: 'balanceToggled'; checked: boolean }
  | { type: 'repeatableToggled'; checked: boolean }
  /** Predict this yes/no column together with the chosen one. */
  | { type: 'alsoToggled'; name: string; checked: boolean }
  /** Two answers: give the second answer from this chance (0..1) on. */
  | { type: 'cutoffChosen'; value: number }
  /** A number column the model must follow in one direction: 1 never lowers, -1 never raises, 0 free. */
  | { type: 'ruleChosen'; name: string; rule: 0 | 1 | -1 }
  /** Compare the model's answers between the groups this column makes of the rows set aside. */
  | { type: 'groupsAsked'; column: string; on?: 'file' }
  /** Which rows to set aside for the final check: random ones (null) or the latest by a date column. */
  | { type: 'testByChosen'; column: string | null }
  /** Forecasting: switch it on or off, or change one of its choices. */
  | { type: 'forecastChanged'; change: Partial<ForecastSetup> }
  /** Forecast what follows the data on screen. */
  | { type: 'forecastPressed' }
  /** The libraries to train. */
  | { type: 'enginesChosen'; engines: EngineChoice }
  /** Settings by hand instead of a search. */
  | { type: 'handChanged'; change: Partial<HandSetup> }
  /** One click on what was found in the data. */
  | { type: 'fixPressed'; fix: Fix }
  /** Rows left out and columns made, as a whole. */
  | { type: 'recipeChanged'; recipe: Recipe }
  /** One of the ready suggestions: what to predict and how, in one go. */
  | { type: 'goalChosen'; goal: GoalChoice }
  /** See how the answer changes as this column moves. */
  | { type: 'whatIfAsked'; column: string; values: Record<string, string> }
  /** Go back to a model trained earlier, or forget it. */
  | { type: 'runChosen'; id: number }
  | { type: 'runRemoved'; id: number }
  | { type: 'tabChosen'; tab: Tab }
  /** Take back the last choice, or "Start over". */
  | { type: 'undo' }
  | { type: 'trainPressed' }
  | { type: 'stopPressed' }
  | { type: 'modelFileChosen'; name: string; text: string }
  /** The browser could not read the chosen model file. */
  | { type: 'modelFileUnreadable' }
  | { type: 'useTrainedModel' }
  | { type: 'predictFileChosen'; file: File; reasons?: boolean }
  /** A row typed in by hand: text per feature name. */
  | { type: 'rowTyped'; values: Record<string, string> }
  /** What was kept in this browser from an earlier visit. */
  | { type: 'sessionRestored'; saved: SavedSession }
  /** Forget the data and the models, here and in the browser's storage. */
  | { type: 'startOver' }
  | { type: 'dismissError' }
  /** Close the "too good to be true" box for the result on show. */
  | { type: 'suspectDismissed' };

export type FeatureKind = FeatureChoice['kind'];
export type Tab = 'summary' | 'predict' | 'details';
export type EngineChoice = 'both' | EngineName;
export interface HandSetup extends HandSettings { on: boolean }
export interface GoalChoice { target: string; task: Task | null; forecast: Partial<ForecastSetup> | null }

/** One finished training, kept so that it can be compared and gone back to. */
export interface Run {
  id: number;
  target: string;
  quality: string;
  /** What was trained, in a few words. */
  about: string;
  results: TrainedResult[];
  models: ModelFile[];
  resultTask: Task | null;
  droppedRows: number;
  trainedOn: TrainedOn | null;
  attempts: Attempt[];
}
/** Most trainings kept, and most text of models among them (the latest always stays). */
export const MAX_RUNS = 8;
const MAX_RUN_TEXT = 60_000_000;
/** Most attempts listed for one training. */
const MAX_ATTEMPTS = 400;

/** The choices before one of them was changed. */
interface Snapshot {
  /** What was changed, for the button, and what may be taken back together with the next change of the same thing. */
  label: string;
  key: string;
  target: string | null;
  task: Task | null;
  also: string[];
  checked: Record<string, boolean>;
  kinds: Record<string, FeatureKind>;
  effort: Effort;
  balance: boolean;
  repeatable: boolean;
  forecast: ForecastSetup;
  rules: Record<string, 1 | -1>;
  testBy: string | null;
  engines: EngineChoice;
  hand: HandSetup;
  filter: AppliedFilter | null;
  recipe: Recipe;
  current: File | null;
}
const MAX_UNDO = 50;

/** The forecasting choices as the person left them; `date` null means the first date column. */
export interface ForecastSetup { on: boolean; date: string | null; series: string | null; horizon: number;
  /** Columns whose future values will be known when forecasting. Absent in sessions kept by an older version. */
  known?: string[];
  /** What to forecast: the value itself unless set. */
  what?: 'direction' | 'swing' | undefined;
  /** A missing date counts as 0. */
  zero?: boolean;
  /** A country whose public holidays the model is told of; '' or absent: none. */
  holidays?: string }

/** The row filter in use, kept so the filter box reopens as the person left it. */
export interface AppliedFilter {
  conditions: Condition[];
  joiner: Joiner;
  /** A condition the person wrote in SQL; when set it is used instead of `conditions`. */
  custom: string | null;
  /** The filter in plain words. */
  summary: string;
  /** Rows in the file before filtering. */
  total: number;
  /** Where each kept row was among the file's data rows, from 0. Absent in older sessions. */
  rows?: Int32Array;
}

/** Choices to put back once a filtered file has been read. */
interface Restore {
  target: string | null;
  task: Task | null;
  also: string[];
  checked: Record<string, boolean>;
  kinds: Record<string, FeatureKind>;
}

/** What the data on screen was when the model on screen was trained. */
export interface TrainedOn { rows: number; filter: string | null }

/** The result before the latest training, to compare with. */
export interface Previous { quality: string; rows: number; filter: string | null }

/** Everything needed to carry on after the page is reloaded. Kept only in this browser. */
export interface SavedSession {
  fileName: string;
  /** The file as chosen, and the rows in use (the same file unless a filter is on). */
  source: File;
  current: File;
  filter: AppliedFilter | null;
  reading: Reading;
  target: string | null;
  task: Task | null;
  checked: Record<string, boolean>;
  kinds: Record<string, FeatureKind>;
  effort: Effort;
  /** Absent in sessions kept by an older version. */
  balance?: boolean;
  repeatable?: boolean;
  also?: string[];
  forecast?: ForecastSetup;
  rules?: Record<string, 1 | -1>;
  testBy?: string | null;
  results: TrainedResult[];
  models: ModelFile[];
  resultTask: Task | null;
  droppedRows: number;
  trainedOn: TrainedOn | null;
  recipe?: Recipe;
  engines?: EngineChoice;
  hand?: HandSetup;
  runs?: Run[];
  run?: number | null;
  attempts?: Attempt[];
}

/** A one-shot worker job the page waits for. Training is tracked separately in `training`. */
export type Busy = 'csv' | 'model' | 'predict' | 'import' | null;

export interface Training {
  effort: Effort;
  task: Task;
  phase: 'starting' | 'tuning' | 'finishing';
  trial: number;
  engine: EngineName | null;
  best: number | null;
  msLeft: number;
  /** Workers training at once. */
  workers: number;
  /** Finishing: what is being done. */
  note: string | null;
  /** Every attempt finished so far. */
  attempts: Attempt[];
  /** The phase in which Stop was last pressed, or null. */
  stoppedIn: 'tuning' | 'finishing' | null;
}

export interface LoadedModel { fileName: string; engine: string; target: string; features: string[]; schema: Schema }

export interface AppState {
  busy: Busy;
  fileName: string | null;
  csv: { headers: string[]; rows: number; columns: ColumnInfo[]; warning: string | null; preview: string[][]; reading: Reading } | null;
  /** The file as the person chose it, before any filter. */
  source: File | null;
  /** The rows in use: `source`, or the rows a filter kept. */
  current: File | null;
  filter: AppliedFilter | null;
  /** Rows left out and columns made after reading. */
  recipe: Recipe;
  /** What the first look at the file found. */
  checks: DataCheck[];
  /** Set while a filtered file is being read. */
  pending: { filter: AppliedFilter | null; restore: Restore } | null;
  /** The kind of prediction to keep after the next detection, if it is still possible. */
  wantTask: Task | null;
  target: string | null;
  /** Detection requests sent and not yet answered. */
  detecting: number;
  detection: TaskDetection | null;
  /** Things about the data worth a look before training, for the chosen target. */
  warnings: DataWarning[];
  task: Task | null;
  /** Checkbox state per column name; the target's own entry is ignored while it is the target. */
  checked: Record<string, boolean>;
  /** Number/category chosen by the person, per column name; absent means the detected kind. */
  kinds: Record<string, FeatureKind>;
  effort: Effort;
  /** Rare answers are weighted up in the next training. */
  balance: boolean;
  /** Train so the same data gives the same model on any computer (at most 4 cores). */
  repeatable: boolean;
  /** Other yes/no columns predicted together with the target; any makes it a several-labels task. */
  also: string[];
  forecast: ForecastSetup;
  /** Directions number columns must keep to in the next training. */
  rules: Record<string, 1 | -1>;
  /** Set aside the latest rows by this date column; null: random rows. */
  testBy: string | null;
  /** Groups of the last predicted file that held the answers. */
  fileGroups: { column: string | null; asked: number; waiting: boolean; summary: GroupSummary | null };
  /** The comparison of groups of the rows set aside; `ready` while the worker still holds those rows' answers. */
  groups: { ready: boolean; column: string | null; asked: number; waiting: boolean; summary: GroupSummary | null };
  engines: EngineChoice;
  hand: HandSetup;
  /** Earlier choices, latest last. */
  past: Snapshot[];
  /** What "Start over" threw away, until something else is opened. */
  cleared: SavedSession | null;
  /** Trainings of this file, latest last, and the one on screen. */
  runs: Run[];
  run: number | null;
  /** Which result's "too good to be true" box was closed (its run and column), so it stays closed. */
  suspectDismissed: string | null;
  /** The training whose set-aside rows the worker still holds. */
  groupsRun: number | null;
  attempts: Attempt[];
  tab: Tab;
  /** The last what-if curve; `asked` counts the questions sent. */
  curve: { column: string | null; asked: number; waiting: boolean; curve: WhatIf | null };
  training: Training | null;
  results: TrainedResult[];
  models: ModelFile[];
  resultTask: Task | null;
  droppedRows: number;
  trainedOn: TrainedOn | null;
  previous: Previous | null;
  /** The answer for the row typed in by hand; `asked` counts the questions sent. */
  one: { asked: number; waiting: boolean; answer: OneAnswer | null; /** The row last typed. */ values?: Record<string, string> };
  /** The column whose pictures are shown; `asked` counts the questions sent. */
  look: { column: string | null; asked: number; summary: ColumnSummary | null };
  /** Shown after a run ends without an error, e.g. when it was stopped. */
  notice: string | null;
  pendingModelName: string | null;
  loadedModel: LoadedModel | null;
  useLoaded: boolean;
  prediction: PredictionResult | null;
  /** Name of the file the last predictions were made from. */
  predictedFrom: string | null;
  error: string | null;
  /** Engine versions learned from results or model files; a fact of this build, kept for the whole session. */
  versions: Partial<Record<EngineName, string>>;
  /** Requests produced by the last transition only. */
  outbox: Request[];
}

export const initialState: AppState = {
  busy: null,
  fileName: null,
  predictedFrom: null,
  csv: null,
  source: null,
  current: null,
  filter: null,
  recipe: NO_RECIPE,
  checks: [],
  pending: null,
  wantTask: null,
  target: null,
  detecting: 0,
  detection: null,
  warnings: [],
  task: null,
  checked: {},
  kinds: {},
  effort: 'balanced',
  balance: false,
  repeatable: false,
  also: [],
  forecast: { on: false, date: null, series: null, horizon: 7, known: [] },
  rules: {},
  testBy: null,
  fileGroups: { column: null, asked: 0, waiting: false, summary: null },
  groups: { ready: false, column: null, asked: 0, waiting: false, summary: null },
  engines: 'both',
  hand: { on: false, depth: 6, rate: 0.1, rounds: 200 },
  past: [],
  cleared: null,
  runs: [],
  run: null,
  suspectDismissed: null,
  groupsRun: null,
  attempts: [],
  tab: 'summary',
  curve: { column: null, asked: 0, waiting: false, curve: null },
  training: null,
  results: [],
  models: [],
  resultTask: null,
  droppedRows: 0,
  trainedOn: null,
  previous: null,
  one: { asked: 0, waiting: false, answer: null },
  look: { column: null, asked: 0, summary: null },
  notice: null,
  pendingModelName: null,
  loadedModel: null,
  useLoaded: false,
  prediction: null,
  error: null,
  versions: {},
  outbox: [],
};

const ENGINE_NAMES: Record<EngineName, string> = { xgboost: 'XGBoost', lightgbm: 'LightGBM' };

/** What made a result: a library, or a mix of the two with each one's share. */
export function resultLabel(r: TrainedResult): string {
  if (!r.blend) return engineLabel(r.engine, r.version);
  const share = Math.round(r.blend.weight * 100);
  return `a mix of ${engineLabel(r.engine, r.version)} (${share}%) and ${engineLabel(r.blend.engine, r.blend.version)} (${100 - share}%)`;
}

/** The engine's name with its version once one is known in this session. */
export function knownEngineLabel(s: AppState, engine: EngineName): string {
  return engineLabel(engine, s.versions[engine]);
}

export function engineLabel(engine: EngineName, version?: string): string {
  return version ? `${ENGINE_NAMES[engine]} ${version}` : ENGINE_NAMES[engine];
}

export function stepOf(s: AppState): 'upload' | 'columns' | 'training' | 'results' {
  if (!s.csv) return 'upload';
  if (s.training) return 'training';
  if (s.results.length > 0) return 'results';
  return 'columns';
}

export function taskOptions(s: AppState): Task[] {
  const d = s.detection;
  if (!d || !d.ok || s.detecting > 0) return [];
  return [d.task, ...d.alternatives.filter((t) => t !== d.task)];
}

/**
 * How a column is used: the person's choice, else the detected kind. A column detected as not
 * used is a category unless changed; only columns that read as numbers can be numbers.
 */
export function featureKind(s: AppState, c: ColumnInfo): FeatureKind {
  const chosen = s.kinds[c.name];
  if (chosen === 'numeric' && c.canBeNumber) return 'numeric';
  if (chosen === 'categorical') return 'categorical';
  return c.kind === 'numeric' ? 'numeric' : 'categorical';
}

/** The file's columns that are read as dates. */
export function dateColumns(s: AppState): string[] {
  if (!s.csv) return [];
  const dates = s.csv.reading.dates;
  return s.csv.headers.filter((h) => dates[h] !== undefined);
}

/** Columns that could tell several histories in one file apart. */
export function seriesOptions(s: AppState): string[] {
  if (!s.csv) return [];
  const dates = s.csv.reading.dates;
  return s.csv.headers.filter((h) => h !== s.target && dates[h] === undefined);
}

/** Forecasting can be offered: a number is predicted and the file has dates. */
export function canForecast(s: AppState): boolean {
  return s.task === 'regression' && s.detecting === 0 && dateColumns(s).length > 0;
}

/** The forecast to train, or null when forecasting is off or not possible. */
export function forecastChoice(s: AppState): ForecastChoice | null {
  if (!s.forecast.on || !canForecast(s)) return null;
  const dates = dateColumns(s);
  const date = s.forecast.date !== null && dates.includes(s.forecast.date) ? s.forecast.date : dates[0]!;
  const series = s.forecast.series !== null && seriesOptions(s).includes(s.forecast.series) ? s.forecast.series : null;
  const known = knownOptions(s, date, series).filter((name) => (s.forecast.known ?? []).includes(name));
  return {
    date, series, horizon: s.forecast.horizon, ...(s.forecast.what ? { what: s.forecast.what } : {}), ...(known.length > 0 ? { known } : {}),
    ...(s.forecast.zero ? { fill: 'zero' as const } : {}), ...(s.forecast.holidays ? { holidays: s.forecast.holidays } : {}),
  };
}

/** Ticked columns that could be known in advance: not the date, its parts, or the series. */
export function knownOptions(s: AppState, date: string, series: string | null): string[] {
  if (!s.csv) return [];
  return s.csv.columns
    .filter((c) => c.name !== s.target && c.name !== date && c.name !== series && c.derivedFrom !== date && s.checked[c.name] === true)
    .map((c) => c.name);
}

/** The date column the latest rows are set aside by, when that is chosen and possible; else null. */
export function testByChosen(s: AppState): string | null {
  if (s.testBy === null || forecastChoice(s) !== null || trainingTask(s) === 'multilabel' || s.testBy === s.target) return null;
  return dateColumns(s).includes(s.testBy) ? s.testBy : null;
}

/** Directions can be asked for: a number or two answers, not a forecast (its columns are made from the history). */
export function canRule(s: AppState): boolean {
  return (s.task === 'regression' || s.task === 'binary') && trainingTask(s) === s.task && forecastChoice(s) === null;
}

/** The directions that will be sent with the training: only ticked number columns. */
export function rulesChosen(s: AppState): Record<string, 1 | -1> {
  if (!canRule(s)) return {};
  const out: Record<string, 1 | -1> = {};
  for (const f of featureChoices(s)) {
    const r = s.rules[f.name];
    if (f.kind === 'numeric' && r !== undefined) out[f.name] = r;
  }
  return out;
}

const horizonOk = (h: number): boolean => Number.isInteger(h) && h >= 1 && h <= MAX_HORIZON;

/** Yes/no columns that can be predicted together with the chosen one. */
export function alsoOptions(s: AppState): string[] {
  if (!s.csv || s.task !== 'binary' || s.detecting > 0) return [];
  const own = new Set(s.csv.headers);
  return s.csv.columns.filter((c) => c.name !== s.target && own.has(c.name) && c.distinct === 2).map((c) => c.name);
}

/** The columns predicted together with the target, where that is possible. */
export function alsoChosen(s: AppState): string[] {
  const possible = alsoOptions(s);
  return s.also.filter((name) => possible.includes(name));
}

/** The kind of prediction that will be trained: two answers become several labels once more columns are added. */
export function trainingTask(s: AppState): Task | null {
  return s.task === 'binary' && alsoChosen(s).length > 0 ? 'multilabel' : s.task;
}

export function featureChoices(s: AppState): FeatureChoice[] {
  if (!s.csv) return [];
  const also = new Set(alsoChosen(s));
  return s.csv.columns
    .filter((c) => c.name !== s.target && !also.has(c.name) && s.checked[c.name] === true)
    .map((c) => ({ name: c.name, kind: featureKind(s, c) }));
}

/** Settings by hand that the libraries take. */
export const handOk = (h: HandSetup): boolean =>
  Number.isInteger(h.depth) && h.depth >= 1 && h.depth <= 12 && h.rate > 0 && h.rate <= 1 && Number.isInteger(h.rounds) && h.rounds >= 1 && h.rounds <= 2000;

export function canTrain(s: AppState): boolean {
  return (
    s.csv !== null &&
    s.busy === null &&
    s.training === null &&
    (!s.hand.on || handOk(s.hand)) &&
    s.target !== null &&
    s.task !== null &&
    taskOptions(s).includes(s.task) &&
    (forecastChoice(s) !== null ? horizonOk(s.forecast.horizon) : featureChoices(s).length > 0)
  );
}

export function canStop(s: AppState): boolean {
  const t = s.training;
  if (!t) return false;
  if (t.stoppedIn === null) return true;
  return t.stoppedIn === 'tuning' && t.phase === 'finishing';
}

/** Switching back from a loaded model file is not allowed while the page is busy. */
export function canUseTrainedModel(s: AppState): boolean {
  return s.busy === null && s.training === null && s.models.length > 0;
}

export function canPredict(s: AppState): boolean {
  if (s.busy !== null || s.training !== null) return false;
  return s.useLoaded ? s.loadedModel !== null : s.models.length > 0;
}

export function metricName(task: Task): string {
  return task === 'regression' ? 'RMSE' : 'Log loss';
}

export function formatNumber(v: number): string {
  if (!Number.isFinite(v)) return '–';
  return String(Number(v.toPrecision(4)));
}

export interface ProgressView {
  /** 0..1, or null for an indeterminate bar. */
  percent: number | null;
  label: string;
  trial: number;
  engine: string | null;
  metric: string;
  best: string | null;
}

export function progressView(s: AppState): ProgressView | null {
  const t = s.training;
  if (!t) return null;
  let percent: number | null = null;
  if (t.phase === 'tuning' && !s.hand.on) percent = Math.min(1, Math.max(0, 1 - t.msLeft / BUDGET_MS[t.effort]));
  else if (t.phase === 'starting') percent = 0;
  let label: string;
  if (t.stoppedIn !== null) label = 'Stopping…';
  else if (t.phase === 'finishing') label = 'Finishing';
  else label = percent === null ? '' : `${Math.round(percent * 100)}%`;
  return {
    percent,
    label,
    trial: t.trial,
    engine: t.engine ? knownEngineLabel(s, t.engine) : null,
    metric: metricName(t.task),
    best: t.best === null ? null : formatNumber(t.best),
  };
}

export interface LeaderboardRow {
  index: number;
  engine: string;
  best: boolean;
  metric: string;
  value: string;
  extras: { label: string; value: string }[];
}

const EXTRAS: [keyof TrainedResult['scores'], string][] = [
  ['mae', 'MAE'],
  ['r2', 'R²'],
  ['accuracy', 'Accuracy'],
  ['auc', 'AUC'],
];

export function leaderboard(s: AppState): LeaderboardRow[] {
  const task = s.resultTask ?? 'regression';
  return s.results.map((r, index) => ({
    index,
    engine: r.blend ? `Mix: ${Math.round(r.blend.weight * 100)}% ${ENGINE_NAMES[r.engine]}, ${100 - Math.round(r.blend.weight * 100)}% ${ENGINE_NAMES[r.blend.engine]}` : engineLabel(r.engine, r.version),
    best: index === 0,
    metric: metricName(task),
    value: formatNumber(r.scores.tuning),
    extras: EXTRAS.flatMap(([key, label]) => {
      const v = r.scores[key];
      return v === undefined ? [] : [{ label, value: formatNumber(v) }];
    }),
  }));
}

/** The top features by gain (unused ones left out), with `share` relative to the largest. */
export function topImportance(r: TrainedResult, n = 10): { name: string; share: number }[] {
  const top = r.importance.filter((f) => f.gain > 0).sort((a, b) => b.gain - a.gain).slice(0, n);
  const max = top[0]?.gain ?? 0;
  return top.map((f) => ({ name: f.name, share: max > 0 ? f.gain / max : 0 }));
}

/** Fatal messages that already tell the person what to do next. */
const RELOAD = /load your CSV|reload the page/i;

function onResponse(s: AppState, r: Response): AppState {
  switch (r.type) {
    case 'csvLoaded': {
      const checked: Record<string, boolean> = {};
      for (const c of r.columns) checked[c.name] = c.kind !== 'skip';
      const csv = { headers: r.headers, rows: r.rows, columns: r.columns, warning: r.warning, preview: r.preview, reading: r.reading };
      const base = { ...s, busy: null, csv, checks: r.checks ?? [], target: null, detecting: 0, detection: null, warnings: [], task: null, wantTask: null, pending: null };
      const p = s.pending;
      if (!p) return { ...base, checked, kinds: {}, also: [], forecast: initialState.forecast, rules: {}, groups: initialState.groups, past: [], cleared: null };
      // A filtered version of the same file: put the person's choices back where they still fit.
      const kinds: Record<string, FeatureKind> = {};
      for (const c of r.columns) {
        const was = p.restore.checked[c.name];
        if (was !== undefined) checked[c.name] = was;
        const kind = p.restore.kinds[c.name];
        if (kind !== undefined) kinds[c.name] = kind;
      }
      const target = p.restore.target !== null && r.headers.includes(p.restore.target) ? p.restore.target : null;
      return {
        ...base,
        filter: p.filter,
        // The worker read the rows afresh and no longer holds the answers for the rows set aside.
        groups: initialState.groups,
        groupsRun: null,
        checked,
        kinds,
        also: target === null ? [] : p.restore.also.filter((name) => r.headers.includes(name)),
        target,
        detecting: target === null ? 0 : 1,
        wantTask: target === null ? null : p.restore.task,
        outbox: target === null ? [] : [{ type: 'detectTask', target }],
      };
    }
    case 'taskDetected': {
      const detecting = Math.max(0, s.detecting - 1);
      const d = r.detection;
      let task: Task | null = d.ok ? d.task : null;
      if (d.ok && s.wantTask !== null && (d.task === s.wantTask || d.alternatives.includes(s.wantTask))) task = s.wantTask;
      return { ...s, detecting, detection: d, warnings: detecting === 0 ? r.warnings : [], task, wantTask: detecting === 0 ? null : s.wantTask };
    }
    case 'progress': {
      if (!s.training) return s;
      const p = r.progress;
      let best: number | null = null;
      for (const v of Object.values(p.bestByEngine)) if (v !== undefined && (best === null || v < best)) best = v;
      return {
        ...s,
        training: {
          ...s.training,
          phase: p.phase,
          trial: p.trial,
          engine: p.engine,
          msLeft: p.msLeft,
          workers: p.workers ?? 1,
          note: p.note ?? null,
          best,
          attempts: p.finished ? keptAttempts([...s.training.attempts, ...p.finished]) : s.training.attempts,
        },
      };
    }
    case 'trained': {
      const stopped = r.stoppedEarly === true;
      const next: AppState = {
        ...s,
        training: null,
        results: r.results,
        models: r.models,
        resultTask: s.training?.task ?? r.models[0]?.schema.task ?? null,
        droppedRows: r.droppedRows,
        trainedOn: s.csv ? { rows: s.csv.rows, filter: s.filter?.summary ?? null } : null,
        one: { ...s.one, waiting: false, answer: null },
        groups: { ...initialState.groups, asked: s.groups.asked, ready: r.results[0]?.checkedOn?.kind === 'test' && r.results[0]?.check?.kind !== 'backtest' && r.models[0]?.schema.task !== 'multilabel' },
        versions: { ...s.versions, ...Object.fromEntries(r.results.map((x) => [x.engine, x.version])) },
        useLoaded: false,
        notice: stopped ? 'Training was stopped early. These are the best models found so far.' : null,
        attempts: s.training?.attempts ?? [],
        tab: 'summary',
      };
      const id = 1 + Math.max(0, ...s.runs.map((x) => x.id));
      const run: Run = {
        id, target: next.models[0]?.schema.target ?? s.target ?? '', quality: qualitySentence(next) ?? '', about: aboutRun(s, r.models[0]), results: next.results, models: next.models,
        resultTask: next.resultTask, droppedRows: next.droppedRows, trainedOn: next.trainedOn, attempts: next.attempts,
      };
      return { ...next, runs: keptRuns([...s.runs, run]), run: id, groupsRun: next.groups.ready ? id : null };
    }
    case 'cancelled': {
      const back = withRun({ ...s, training: null }, s.run);
      return { ...back, notice: back.results.length > 0 ? 'Training was stopped. The model from before is back in use.' : 'Training was stopped. No model was kept.' };
    }
    case 'whatIfDone':
      return r.id === s.curve.asked ? { ...s, curve: { ...s.curve, waiting: false, curve: r.curve } } : s;
    case 'modelLoaded':
      return {
        ...s,
        busy: null,
        loadedModel: {
          fileName: s.pendingModelName ?? 'model file',
          engine: engineLabel(r.engine, r.version),
          target: r.target,
          features: r.features,
          schema: r.schema,
        },
        pendingModelName: null,
        versions: { ...s.versions, [r.engine]: r.version },
        useLoaded: true,
        prediction: null,
        one: { ...s.one, waiting: false, answer: null },
        curve: noCurve(s),
        tab: 'predict',
      };
    case 'predicted':
      // A new file: what was compared on the last one is gone.
      return { ...s, tab: 'predict', busy: null, prediction: r.result, fileGroups: { ...initialState.fileGroups, asked: s.fileGroups.asked + 1 } };
    case 'described':
      return r.id === s.look.asked ? { ...s, look: { ...s.look, summary: r.summary } } : s;
    case 'compared':
      if (r.on === 'file') return r.id === s.fileGroups.asked ? { ...s, fileGroups: { ...s.fileGroups, waiting: false, summary: r.summary } } : s;
      return r.id === s.groups.asked ? { ...s, groups: { ...s.groups, waiting: false, summary: r.summary } } : s;
    case 'predictedOne':
      // Only the answer to the latest question counts.
      return r.id === s.one.asked ? { ...s, one: { ...s.one, waiting: false, answer: r.answer } } : s;
    case 'error': {
      if (r.fatal) {
        // The worker was restarted and holds nothing: forget everything it held.
        const error = RELOAD.test(r.message) ? r.message : `${r.message} Everything was cleared, so please load your CSV file again.`;
        return { ...initialState, effort: s.effort, versions: s.versions, error };
      }
      if (r.aside) return { ...s, curve: { ...s.curve, waiting: false }, one: { ...s.one, waiting: false }, groups: { ...s.groups, waiting: false }, fileGroups: { ...s.fileGroups, waiting: false }, error: r.message };
      // A training that failed leaves the model from before in use.
      const base = s.training ? withRun({ ...s, training: null }, s.run) : s;
      return {
        ...base,
        busy: null,
        detecting: s.busy === null && s.training === null ? Math.max(0, s.detecting - 1) : s.detecting,
        training: null,
        pendingModelName: null,
        pending: null,
        one: { ...s.one, waiting: false },
        error: r.message,
      };
    }
  }
}

function onUi(state: AppState, e: UiEvent): AppState {
  // The converted file arrives while the page still shows "reading": that wait is over.
  const s = state.busy === 'import' && (e.type === 'csvChosen' || e.type === 'predictFileChosen') ? { ...state, busy: null } : state;
  switch (e.type) {
    case 'importing':
      if (s.busy !== null || s.training !== null) return s;
      return { ...s, busy: 'import', error: null, ...(e.purpose === 'data' && s.csv === null ? { fileName: e.name } : {}) };
    case 'importFailed':
      return s.busy === 'import' ? { ...s, busy: null, error: e.message } : s;
    case 'csvChosen':
      if (s.busy !== null || s.training !== null) return s;
      return {
        ...s,
        busy: 'csv',
        fileName: e.file.name,
        csv: null,
        source: e.file,
        current: e.file,
        filter: null,
        pending: null,
        wantTask: null,
        target: null,
        detecting: 0,
        detection: null,
        warnings: [],
        task: null,
        checked: {},
        kinds: {},
        also: [],
        forecast: initialState.forecast,
        rules: {},
        groups: initialState.groups,
        results: [],
        models: [],
        resultTask: null,
        droppedRows: 0,
        trainedOn: null,
        previous: null,
        recipe: NO_RECIPE,
        checks: [],
        runs: [],
        run: null,
        groupsRun: null,
        attempts: [],
        past: [],
        cleared: null,
        curve: noCurve(s),
        one: { ...s.one, waiting: false, answer: null },
        look: { ...s.look, column: null, summary: null },
        notice: null,
        useLoaded: s.loadedModel !== null,
        prediction: null,
        error: null,
        outbox: [{ type: 'loadCsv', file: e.file }],
      };
    case 'filterApplied':
      if (!s.csv || s.source === null || s.busy !== null || s.training !== null) return s;
      // The data on screen stays until the filtered rows have been read.
      return {
        ...s,
        busy: 'csv',
        current: e.file,
        pending: { filter: e.filter, restore: restoreOf(s) },
        // The model trained on the earlier rows stays usable; the page says which rows it saw.
        notice: null,
        error: null,
        // Read the kept rows the way the whole file was read, even where fewer rows leave it unclear.
        outbox: [{ type: 'loadCsv', file: e.file, hints: s.csv.reading, ...recipeOf(s.recipe), ...fileRowsOf(e.filter) }],
      };
    case 'fixPressed':
      switch (e.fix.do) {
        case 'dedupe': return onUi(s, { type: 'recipeChanged', recipe: { ...s.recipe, dedupe: true } });
        case 'outliers': return onUi(s, { type: 'recipeChanged', recipe: { ...s.recipe, outliers: [...new Set([...s.recipe.outliers, e.fix.column])] } });
        case 'leaveOut': return onUi(s, { type: 'featureToggled', name: e.fix.column, checked: false });
        case 'make': {
          const have = new Set(s.recipe.made.map((m) => m.name));
          return onUi(s, { type: 'recipeChanged', recipe: { ...s.recipe, made: [...s.recipe.made, ...e.fix.made.filter((m) => !have.has(m.name))] } });
        }
      }
    // eslint-disable-next-line no-fallthrough
    case 'recipeChanged':
      if (!s.csv || s.current === null || s.busy !== null || s.training !== null) return s;
      return {
        ...s, busy: 'csv', recipe: e.recipe, pending: { filter: s.filter, restore: restoreOf(s) }, notice: null, error: null,
        outbox: [{ type: 'loadCsv', file: s.current, hints: s.csv.reading, ...recipeOf(e.recipe), ...fileRowsOf(s.filter) }],
      };
    case 'goalChosen': {
      if (!s.csv || s.training !== null || s.busy !== null || !s.csv.headers.includes(e.goal.target)) return s;
      const g = e.goal;
      return {
        ...onUi(s, { type: 'targetChosen', target: g.target }),
        wantTask: g.task,
        forecast: g.forecast ? { ...initialState.forecast, ...g.forecast, on: true } : { ...s.forecast, on: false },
      };
    }
    case 'enginesChosen':
      return s.training !== null ? s : { ...s, engines: e.engines };
    case 'handChanged':
      return s.training !== null ? s : { ...s, hand: { ...s.hand, ...e.change } };
    case 'tabChosen':
      return { ...s, tab: e.tab };
    case 'whatIfAsked': {
      if (!canPredict(s) || activeSchema(s)?.forecast) return s;
      const asked = s.curve.asked + 1;
      return {
        ...s, curve: { column: e.column, asked, waiting: true, curve: s.curve.column === e.column ? s.curve.curve : null },
        outbox: [{ type: 'whatIf', modelIndex: s.useLoaded ? 'loaded' : 0, column: e.column, values: e.values, id: asked }],
      };
    }
    case 'runChosen':
      if (s.busy !== null || s.training !== null || !s.runs.some((r) => r.id === e.id)) return s;
      return withRun({ ...s, useLoaded: false, notice: null }, e.id);
    case 'runRemoved': {
      if (s.busy !== null || s.training !== null || s.run === e.id) return s;
      return { ...s, runs: s.runs.filter((r) => r.id !== e.id) };
    }
    case 'undo':
      return undo(s);
    case 'targetChosen':
      if (!s.csv || s.training !== null || !s.csv.headers.includes(e.target)) return s;
      return {
        ...s,
        target: e.target,
        also: [],
        detecting: s.detecting + 1,
        detection: null,
        warnings: [],
        task: null,
        error: null,
        outbox: [{ type: 'detectTask', target: e.target }],
      };
    case 'lookAt': {
      // The worker answers one job at a time and refuses during training.
      if (!s.csv || s.busy !== null || s.training !== null || s.detecting > 0) return s;
      if (!s.csv.columns.some((c) => c.name === e.column)) return s;
      const asked = s.look.asked + 1;
      // Several labels have no single answer per row to draw the column against.
      const known = s.task !== null && s.task !== 'multilabel' && s.target !== null;
      return {
        ...s,
        look: { column: e.column, asked, summary: s.look.column === e.column ? s.look.summary : null },
        outbox: [{ type: 'describe', column: e.column, target: known ? s.target : null, task: known ? s.task : null, id: asked }],
      };
    }
    case 'wayChosen': {
      if (s.training !== null) return s;
      const options = taskOptions(s);
      if (e.way === 'forecast') {
        if (!options.includes('regression') || dateColumns(s).length === 0) return s;
        return { ...s, task: 'regression', also: [], forecast: { ...s.forecast, on: true } };
      }
      if (!options.includes(e.way)) return s;
      // A plain number is each row on its own: forecasting is switched off.
      return { ...s, task: e.way, also: e.way === 'binary' ? s.also : [], forecast: e.way === 'regression' ? { ...s.forecast, on: false } : s.forecast };
    }
    case 'taskChosen':
      if (!taskOptions(s).includes(e.task)) return s;
      return { ...s, task: e.task, also: e.task === 'binary' ? s.also : [] };
    case 'featureToggled':
      if (!s.csv || s.training !== null) return s;
      return { ...s, checked: { ...s.checked, [e.name]: e.checked } };
    case 'kindChosen': {
      if (!s.csv || s.training !== null) return s;
      const c = s.csv.columns.find((x) => x.name === e.name);
      if (!c || (e.kind === 'numeric' && !c.canBeNumber)) return s;
      return { ...s, kinds: { ...s.kinds, [e.name]: e.kind } };
    }
    case 'effortChosen':
      if (s.training !== null) return s;
      return { ...s, effort: e.effort };
    case 'ruleChosen': {
      if (s.training !== null) return s;
      const { [e.name]: _was, ...rest } = s.rules;
      return { ...s, rules: e.rule === 0 ? rest : { ...rest, [e.name]: e.rule } };
    }
    case 'testByChosen':
      if (s.training !== null) return s;
      return { ...s, testBy: e.column };
    case 'groupsAsked': {
      if (e.on === 'file') {
        if (s.busy !== null || s.training !== null || !s.prediction?.checked?.columns.includes(e.column)) return s;
        const asked = s.fileGroups.asked + 1;
        return { ...s, fileGroups: { column: e.column, asked, waiting: true, summary: null }, outbox: [{ type: 'compare', column: e.column, modelIndex: 0, id: asked, on: 'file' }] };
      }
      // The worker answers one job at a time and refuses during training.
      if (s.busy !== null || s.training !== null || !s.groups.ready || !s.csv || !s.csv.headers.includes(e.column)) return s;
      const asked = s.groups.asked + 1;
      return { ...s, groups: { ...s.groups, column: e.column, asked, waiting: true, summary: null }, outbox: [{ type: 'compare', column: e.column, modelIndex: 0, id: asked }] };
    }
    case 'forecastChanged':
      if (s.training !== null) return s;
      return { ...s, forecast: { ...s.forecast, ...e.change } };
    case 'forecastPressed':
      // Uses the data the worker holds: only for the model trained here.
      if (!canPredict(s) || s.useLoaded || !s.csv || !s.models[0]?.schema.forecast) return s;
      return { ...s, busy: 'predict', prediction: null, error: null, outbox: [{ type: 'forecast', modelIndex: 0 }] };
    case 'repeatableToggled':
      if (s.training !== null) return s;
      return { ...s, repeatable: e.checked };
    case 'balanceToggled':
      if (s.training !== null) return s;
      return { ...s, balance: e.checked };
    case 'alsoToggled': {
      if (s.training !== null || !alsoOptions(s).includes(e.name)) return s;
      const rest = s.also.filter((name) => name !== e.name);
      return { ...s, also: e.checked ? [...rest, e.name] : rest };
    }
    case 'cutoffChosen': {
      // The worker holds the models too, and takes no other request while it trains.
      if (s.busy !== null || s.training !== null || s.resultTask !== 'binary' || s.models.length === 0) return s;
      if (!(e.value > 0 && e.value < 1)) return s;
      const value = snapCut(e.value);
      const models = s.models.map((m) => {
        const { threshold: _old, ...schema } = m.schema;
        return { ...m, schema: value === 0.5 ? schema : { ...schema, threshold: value } };
      });
      // Answers made with the trained model are out of date; a loaded model file is not affected.
      const stale = s.useLoaded ? {} : { prediction: null, one: { asked: s.one.asked + 1, waiting: false, answer: null } };
      // Who is given which answer changes with the cut-off: the comparison of groups is out of date.
      const groups = { ...s.groups, asked: s.groups.asked + 1, waiting: false, column: null, summary: null };
      const runs = s.runs.map((r) => (r.id === s.run ? { ...r, models } : r));
      return { ...s, models, runs, curve: noCurve(s), ...stale, groups, outbox: [{ type: 'restoreModels', models }] };
    }
    case 'trainPressed': {
      const task = trainingTask(s);
      if (!canTrain(s) || s.target === null || task === null) return s;
      const also = alsoChosen(s);
      const forecast = forecastChoice(s);
      const rules = rulesChosen(s);
      return {
        ...s,
        training: {
          effort: s.effort,
          task: forecast?.what === 'direction' ? 'binary' : task,
          phase: 'starting',
          trial: 0,
          engine: null,
          best: null,
          msLeft: BUDGET_MS[s.effort],
          workers: 1,
          note: null,
          attempts: [],
          stoppedIn: null,
        },
        results: [],
        models: [],
        resultTask: null,
        droppedRows: 0,
        previous: previousOf(s),
        trainedOn: null,
        one: { ...s.one, waiting: false, answer: null },
        curve: noCurve(s),
        groups: { ...initialState.groups, asked: s.groups.asked },
        groupsRun: null,
        notice: null,
        prediction: null,
        error: null,
        outbox: [{
          type: 'train', target: s.target, task: forecast?.what === 'direction' ? 'binary' : task, features: featureChoices(s), effort: s.effort,
          ...(s.balance && task !== 'regression' ? { balance: true } : {}),
          ...(s.repeatable ? { repeatable: true } : {}),
          ...(also.length > 0 ? { labelColumns: [s.target, ...also] } : {}),
          ...(forecast ? { forecast } : {}),
          ...(Object.keys(rules).length > 0 ? { monotone: rules } : {}),
          ...(s.engines !== 'both' ? { engines: [s.engines] } : {}),
          ...(s.hand.on ? { hand: { depth: s.hand.depth, rate: s.hand.rate, rounds: s.hand.rounds } } : {}),
          ...(testByChosen(s) !== null ? { testBy: testByChosen(s)! } : {}),
        }],
      };
    }
    case 'stopPressed': {
      const t = s.training;
      if (!t || !canStop(s)) return s;
      const stoppedIn = t.phase === 'finishing' ? 'finishing' : 'tuning';
      return { ...s, training: { ...t, stoppedIn }, outbox: [{ type: 'cancel', phase: stoppedIn }] };
    }
    case 'modelFileChosen':
      if (s.busy !== null || s.training !== null) return s;
      return { ...s, busy: 'model', pendingModelName: e.name, error: null, outbox: [{ type: 'loadModel', text: e.text }] };
    case 'modelFileUnreadable':
      return { ...s, error: 'That file could not be read.' };
    case 'useTrainedModel':
      if (!canUseTrainedModel(s)) return s;
      return { ...s, useLoaded: false, prediction: null, curve: noCurve(s), one: { ...s.one, waiting: false, answer: null } };
    case 'predictFileChosen':
      if (!canPredict(s)) return s;
      // A forecasting model takes a history, not rows to fill in.
      if (activeSchema(s)?.forecast) {
        return { ...s, busy: 'predict', prediction: null, predictedFrom: e.file.name, error: null, outbox: [{ type: 'forecast', modelIndex: s.useLoaded ? 'loaded' : 0, file: e.file }] };
      }
      return {
        ...s,
        busy: 'predict',
        prediction: null,
        predictedFrom: e.file.name,
        error: null,
        outbox: [{ type: 'predict', modelIndex: s.useLoaded ? 'loaded' : 0, file: e.file, ...(e.reasons ? { reasons: true } : {}) }],
      };
    case 'rowTyped': {
      // Not while the worker is busy with something else: it answers one job at a time.
      if (!canPredict(s)) return s;
      const asked = s.one.asked + 1;
      return {
        ...s,
        one: { ...s.one, asked, waiting: true, values: e.values },
        outbox: [{ type: 'predictOne', modelIndex: s.useLoaded ? 'loaded' : 0, values: e.values, id: asked }],
      };
    }
    case 'sessionRestored': {
      if (s.csv !== null || s.busy !== null || s.training !== null) return s;
      const v = e.saved;
      return {
        ...s,
        busy: 'csv',
        fileName: v.fileName,
        source: v.source,
        current: v.current,
        pending: { filter: v.filter, restore: { target: v.target, task: v.task, also: v.also ?? [], checked: v.checked, kinds: v.kinds } },
        effort: v.effort,
        balance: v.balance === true,
        repeatable: v.repeatable === true,
        forecast: v.forecast ?? initialState.forecast,
        rules: v.rules ?? {},
        testBy: typeof v.testBy === 'string' ? v.testBy : null,
        results: v.results,
        models: v.models,
        resultTask: v.resultTask,
        droppedRows: v.droppedRows,
        trainedOn: v.trainedOn,
        recipe: v.recipe ?? NO_RECIPE,
        engines: v.engines ?? 'both',
        hand: v.hand ?? initialState.hand,
        runs: v.runs ?? [],
        run: v.run ?? null,
        attempts: v.attempts ?? [],
        cleared: null,
        versions: { ...s.versions, ...Object.fromEntries(v.results.map((x) => [x.engine, x.version])) },
        outbox: [
          { type: 'loadCsv', file: v.current, hints: v.reading, ...recipeOf(v.recipe ?? NO_RECIPE), ...fileRowsOf(v.filter) },
          ...(v.models.length > 0 ? [{ type: 'restoreModels' as const, models: v.models }] : []),
        ],
      };
    }
    case 'startOver':
      if (s.busy !== null || s.training !== null) return s;
      return { ...initialState, effort: s.effort, versions: s.versions, loadedModel: s.loadedModel, useLoaded: s.loadedModel !== null, cleared: sessionToSave(s), outbox: [{ type: 'restoreModels', models: [] }] };
    case 'suspectDismissed': {
      const f = tooGoodFinding(s);
      return f ? { ...s, suspectDismissed: suspectKey(s, f) } : s;
    }
    case 'dismissError':
      return { ...s, error: null };
  }
}

const recipeOf = (recipe: Recipe): { recipe?: Recipe } => (isPlain(recipe) ? {} : { recipe });
/** A filtered copy's rows, by their place in the whole file: for naming a row the way the person's file does. */
const fileRowsOf = (filter: AppliedFilter | null | undefined): { fileRows?: Int32Array } => (filter?.rows ? { fileRows: filter.rows } : {});
const restoreOf = (s: AppState): Restore => ({ target: s.target, task: s.task, also: s.also, checked: s.checked, kinds: s.kinds });
const noCurve = (s: AppState): AppState['curve'] => ({ column: null, asked: s.curve.asked + 1, waiting: false, curve: null });

/** Puts an earlier training on screen and in the worker; without one, the state as it is. */
function withRun(s: AppState, id: number | null): AppState {
  const r = s.runs.find((x) => x.id === id);
  if (!r) return s;
  return {
    ...s, run: r.id, results: r.results, models: r.models, resultTask: r.resultTask, droppedRows: r.droppedRows, trainedOn: r.trainedOn, attempts: r.attempts,
    previous: null, prediction: null, curve: noCurve(s), one: { asked: s.one.asked + 1, waiting: false, answer: null },
    groups: { ...initialState.groups, asked: s.groups.asked + 1, ready: s.groupsRun === r.id },
    outbox: [{ type: 'restoreModels', models: r.models }],
  };
}

/** When there are too many: the newest, the first, and the best of those that ran to their end. */
function keptAttempts(all: Attempt[]): Attempt[] {
  if (all.length <= MAX_ATTEMPTS) return all;
  const done = all.filter((a) => a.state === 'done');
  const keep = new Set([...all.slice(-20), ...done.slice(0, 1), ...[...done].sort((a, b) => a.value - b.value).slice(0, MAX_ATTEMPTS - 100)]);
  return all.filter((a) => keep.has(a));
}

/** The latest runs, as many as there is room for. */
function keptRuns(runs: Run[]): Run[] {
  const out: Run[] = [];
  let text = 0;
  for (const r of [...runs].reverse()) {
    text += r.models.reduce((n, m) => n + m.nativeModel.length + (m.blend?.nativeModel.length ?? 0), 0);
    if (out.length > 0 && (out.length >= MAX_RUNS || text > MAX_RUN_TEXT)) break;
    out.unshift(r);
  }
  return out;
}

/** What a training was, in a few words: its columns, rows filter, time and libraries. */
function aboutRun(s: AppState, m: ModelFile | undefined): string {
  const f = m?.schema.forecast;
  const columns = featureChoices(s).length;
  const how = f ? (f.what === 'direction' ? 'up or down' : f.what === 'swing' ? 'size of the move' : 'forecast') + `, ${f.horizon} ahead` : `${columns} ${columns === 1 ? 'column' : 'columns'}`;
  const search = s.hand.on ? `by hand (depth ${s.hand.depth}, rate ${s.hand.rate}, ${s.hand.rounds} rounds)` : { quick: 'quick search', balanced: 'balanced search', thorough: 'thorough search' }[s.effort];
  return [how, search, ...(s.engines === 'both' ? [] : [`${ENGINE_NAMES[s.engines]} only`]), ...(s.filter ? [`where ${s.filter.summary}`] : [])].join(', ');
}

const UNDO_LABELS: Partial<Record<UiEvent['type'], string>> = {
  targetChosen: 'the column to predict', goalChosen: 'the suggestion', taskChosen: 'the kind of prediction', wayChosen: 'the kind of prediction',
  featureToggled: 'the columns', kindChosen: 'the columns', effortChosen: 'the search time', ruleChosen: 'the rules', testByChosen: 'the rows for checking',
  forecastChanged: 'the forecast', balanceToggled: 'rare answers', repeatableToggled: 'the repeatable result', alsoToggled: 'the other columns to predict', enginesChosen: 'the libraries', handChanged: 'the settings',
  filterApplied: 'the row filter', recipeChanged: 'the data', fixPressed: 'the data',
};

function snapshotOf(s: AppState, label: string, key: string): Snapshot {
  const { target, task, also, checked, kinds, effort, balance, repeatable, forecast, rules, testBy, engines, hand, filter, recipe, current } = s;
  return { label, key, target, task, also, checked, kinds, effort, balance, repeatable, forecast, rules, testBy, engines, hand, filter, recipe, current };
}

/** What the next undo takes back, or null. */
export function undoLabel(s: AppState): string | null {
  if (s.training !== null || s.busy !== null) return null;
  if (s.csv === null) return s.cleared ? 'Start over' : null;
  return s.past.at(-1)?.label ?? null;
}

function undo(s: AppState): AppState {
  if (undoLabel(s) === null) return s;
  if (s.csv === null) return onUi({ ...s, cleared: null }, { type: 'sessionRestored', saved: s.cleared! });
  const { label: _label, key: _key, filter, recipe, current, target, task, ...choices } = s.past.at(-1)!;
  const base: AppState = { ...s, ...choices, past: s.past.slice(0, -1), error: null };
  if (current !== s.current || recipe !== s.recipe) {
    return {
      ...base, busy: 'csv', current, recipe, notice: null, pending: { filter, restore: { target, task, also: choices.also, checked: choices.checked, kinds: choices.kinds } },
      outbox: [{ type: 'loadCsv', file: current!, hints: s.csv.reading, ...recipeOf(recipe), ...fileRowsOf(filter) }],
    };
  }
  if (target === s.target) return { ...base, task };
  if (target === null) return { ...base, target, task: null, detection: null, warnings: [] };
  return { ...base, target, task: null, wantTask: task, detection: null, warnings: [], detecting: s.detecting + 1, outbox: [{ type: 'detectTask', target }] };
}

/** Runs one event, and remembers the choices before it when it changed any. */
function remembering(s: AppState, e: UiEvent): AppState {
  const next = onUi(s, e);
  const label = UNDO_LABELS[e.type];
  if (!label || next === s || s.csv === null) return next;
  // Typing a number changes it key by key: that is one change.
  const typed = e.type === 'forecastChanged' || e.type === 'handChanged' ? `${e.type}:${Object.keys(e.change).join()}` : '';
  const typing = typed !== '' && /horizon|depth|rate|rounds/.test(typed);
  if (typing && s.past.at(-1)?.key === typed) return next;
  return { ...next, past: [...s.past, snapshotOf(s, label, typed)].slice(-MAX_UNDO) };
}

export function reduce(state: AppState, event: Response | UiEvent): AppState {
  const s = state.outbox.length > 0 ? { ...state, outbox: [] } : state;
  switch (event.type) {
    case 'csvLoaded':
    case 'taskDetected':
    case 'progress':
    case 'trained':
    case 'cancelled':
    case 'modelLoaded':
    case 'predicted':
    case 'predictedOne':
    case 'compared':
    case 'described':
    case 'whatIfDone':
    case 'error':
      return onResponse(s, event);
    default:
      return remembering(s, event);
  }
}

/** A number for a sentence: three significant digits, with thousands separators. */
export function plainNumber(v: number): string {
  if (!Number.isFinite(v)) return '–';
  return v.toLocaleString('en-US', { maximumSignificantDigits: 3 });
}

/** Numbers read together, such as an answer and its likely range: as plain as `plainNumber`, with more digits only where two would otherwise look the same. */
export function plainNumbers(values: number[]): string[] {
  const want = new Set(values).size;
  let out = values.map(plainNumber);
  for (let d = 4; d <= 9 && new Set(out).size < want; d++) out = values.map((v) => (Number.isFinite(v) ? v.toLocaleString('en-US', { maximumSignificantDigits: d }) : '–'));
  return out;
}

/** How long is left, in words a person would use. */
export function timeLeft(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 10) return 'a few seconds left';
  if (s < 60) return `about ${Math.round(s / 10) * 10} seconds left`;
  const m = Math.round(s / 60);
  return m === 1 ? 'about 1 minute left' : `about ${m} minutes left`;
}

/** The best model's quality in one plain sentence, or null when there is no result. */
export function qualitySentence(s: AppState): string | null {
  const r = s.results[0];
  if (!r) return null;
  const target = s.models[0]?.schema.target ?? s.target ?? 'the column';
  if (r.check?.kind === 'backtest') {
    return `Forecasting “${target}” ${r.check.ahead} ahead, on the latest part of the history it had not seen, it was off by about ${plainNumber(r.check.mae)} on average.`;
  }
  const f = s.models[0]?.schema.forecast;
  if (f?.what) {
    const ahead = stepWords(f.step, f.horizon);
    if (f.what === 'direction') {
      return r.scores.accuracy === undefined ? null : `On the latest dates it had not seen, it said rightly whether “${target}” would be higher ${ahead} later ${(r.scores.accuracy * 100).toLocaleString('en-US', { maximumFractionDigits: 1 })}% of the time.`;
    }
    return r.scores.mae === undefined ? null : `On the latest dates it had not seen, its guess of how far “${target}” would move in ${ahead} was off by about ${plainNumber(r.scores.mae)}${f.scaled ? ' percentage points' : ''} on average.`;
  }
  if (s.resultTask === 'regression') {
    return r.scores.mae === undefined
      ? null
      : `On rows it had not seen, its guess for “${target}” was off by about ${plainNumber(r.scores.mae)} on average.`;
  }
  if (r.scores.accuracy === undefined) return null;
  const percent = (share: number) => (share * 100).toLocaleString('en-US', { maximumFractionDigits: 1 });
  if (s.resultTask === 'multilabel') {
    const labels = s.models[0]?.schema.classLabels.length ?? 0;
    return `On rows it had not seen, it was right about each of the ${labels} labels ${percent(r.scores.accuracy)}% of the time on average.`;
  }
  // A cut-off chosen by hand changes how often it is right.
  const threshold = s.models[0]?.schema.threshold;
  const cut = r.check?.kind === 'table' ? r.check.cut : undefined;
  if (threshold !== undefined && cut && cut.pos + cut.neg > 0) {
    const t = tableAt(cut, threshold);
    return `On rows it had not seen, it got “${target}” right ${percent((t[0]![0]! + t[1]![1]!) / (cut.pos + cut.neg))}% of the time.`;
  }
  return `On rows it had not seen, it got “${target}” right ${percent(r.scores.accuracy)}% of the time.`;
}

/** The result on screen, kept for comparison when training starts again for the same column. */
function previousOf(s: AppState): Previous | null {
  const quality = qualitySentence(s);
  const sameTarget = s.models[0]?.schema.target === s.target;
  if (!quality || !s.trainedOn || !sameTarget) return null;
  return { quality, rows: s.trainedOn.rows, filter: s.trainedOn.filter };
}

/** True when the rows on screen are not the ones the model on screen was trained on. */
export function resultsAreStale(s: AppState): boolean {
  if (!s.csv || !s.trainedOn || s.results.length === 0 || s.pending !== null) return false;
  return s.trainedOn.rows !== s.csv.rows || s.trainedOn.filter !== (s.filter?.summary ?? null);
}

/** The schema of the model predictions are made with, or null. */
export function activeSchema(s: AppState): Schema | null {
  if (s.useLoaded) return s.loadedModel?.schema ?? null;
  return s.models[0]?.schema ?? null;
}

/** What to keep so a reload can carry on, or null when there is nothing worth keeping (or it is in flux). */
export function sessionToSave(s: AppState): SavedSession | null {
  if (!s.csv || !s.source || !s.current || s.fileName === null || s.busy !== null || s.training !== null) return null;
  return {
    fileName: s.fileName, source: s.source, current: s.current, filter: s.filter, reading: s.csv.reading,
    target: s.target, task: s.task, checked: s.checked, kinds: s.kinds, effort: s.effort, balance: s.balance, repeatable: s.repeatable, also: s.also, forecast: s.forecast, testBy: s.testBy, rules: s.rules,
    results: s.results, models: s.models, resultTask: s.resultTask, droppedRows: s.droppedRows, trainedOn: s.trainedOn,
    recipe: s.recipe, engines: s.engines, hand: s.hand, runs: s.runs, run: s.run, attempts: s.attempts,
  };
}

/** The rows of the data on screen, in words. */
export function rowsLabel(s: AppState): string {
  if (!s.csv) return '';
  const rows = `${s.csv.rows.toLocaleString('en-US')} ${s.csv.rows === 1 ? 'row' : 'rows'}`;
  return s.filter ? `${rows} of ${s.filter.total.toLocaleString('en-US')}` : rows;
}

/** Which rows the best model's numbers come from, in a sentence. */
export function checkedOnSentence(s: AppState): string | null {
  const r = s.results[0];
  const c = r?.checkedOn;
  if (!r || !c) return null;
  const rows = `${c.rows.toLocaleString('en-US')} ${c.rows === 1 ? 'row' : 'rows'}`;
  if (r.check?.kind === 'backtest') return null;
  if (c.kind === 'test' && c.latest) {
    return `Measured on the ${rows} with the latest dates in “${c.latest.column}” (from ${c.latest.from} on), set aside before anything was tried: a time the model had not seen. The model you keep has since learned from every row.`;
  }
  if (c.kind === 'test') {
    return `Measured on ${rows} that were set aside before anything was tried and used only once, for this. The model you keep has since learned from every row.`;
  }
  return `There were too few rows to set a part aside for a final check, so this is measured on the ${rows} the settings were chosen on (each held back in turn): expect it to be a little optimistic.`;
}

/**
 * A result that looks too good to be true (see `tooGoodCheck`): the column it leans on, why, or null.
 * Not for forecasts, which only see earlier values.
 */
export function tooGoodFinding(s: AppState): TooGoodFinding | null {
  const r = s.results[0];
  if (!r || r.check?.kind === 'backtest' || !s.csv) return null;
  const columns = s.csv.columns.map((c) => ({ name: c.name, distinct: c.distinct, numeric: featureKind(s, c) === 'numeric' }));
  return tooGoodCheck({ scores: r.scores, importance: r.importance, rows: s.csv.rows, columns, flagged: s.warnings.filter((w) => w.kind === 'leak' && w.column).map((w) => w.column!) });
}

/** What a closed box is remembered by: the result and the column. */
export const suspectKey = (s: AppState, f: TooGoodFinding): string => `${s.run ?? 'x'}|${f.column}`;

/** The column the result leans on too much, or null. */
export function tooGood(s: AppState): string | null {
  return tooGoodFinding(s)?.column ?? null;
}
