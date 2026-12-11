// The page's state and the pure reducer that drives it. Requests for the worker are not sent
// from here: each transition lists them in `outbox`, and App sends them.
import type { ColumnInfo, TaskDetection } from '../data/detect';
import type { ModelFile } from '../model/modelFile';
import type { PredictionResult } from '../model/predict';
import { BUDGETS, type Effort } from '../tuner/tune';
import type { EngineName, Task } from '../types';
import type { FeatureChoice, Request, Response, TrainedResult } from '../worker/protocol';

/** Time budget per effort level, in ms (the tuner's own numbers). */
export const BUDGET_MS: Record<Effort, number> = BUDGETS;

export type UiEvent =
  | { type: 'csvChosen'; file: File }
  | { type: 'targetChosen'; target: string }
  | { type: 'taskChosen'; task: Task }
  | { type: 'featureToggled'; name: string; checked: boolean }
  | { type: 'kindChosen'; name: string; kind: FeatureKind }
  | { type: 'effortChosen'; effort: Effort }
  | { type: 'trainPressed' }
  | { type: 'stopPressed' }
  | { type: 'modelFileChosen'; name: string; text: string }
  /** The browser could not read the chosen model file. */
  | { type: 'modelFileUnreadable' }
  | { type: 'useTrainedModel' }
  | { type: 'predictFileChosen'; file: File }
  | { type: 'dismissError' };

export type FeatureKind = FeatureChoice['kind'];

/** A one-shot worker job the page waits for. Training is tracked separately in `training`. */
export type Busy = 'csv' | 'model' | 'predict' | null;

export interface Training {
  effort: Effort;
  task: Task;
  phase: 'starting' | 'tuning' | 'finishing';
  trial: number;
  engine: EngineName | null;
  best: number | null;
  msLeft: number;
  /** The phase in which Stop was last pressed, or null. */
  stoppedIn: 'tuning' | 'finishing' | null;
}

export interface LoadedModel { fileName: string; engine: string; target: string; features: string[] }

export interface AppState {
  busy: Busy;
  fileName: string | null;
  csv: { headers: string[]; rows: number; columns: ColumnInfo[]; warning: string | null } | null;
  target: string | null;
  /** Detection requests sent and not yet answered. */
  detecting: number;
  detection: TaskDetection | null;
  task: Task | null;
  /** Checkbox state per column name; the target's own entry is ignored while it is the target. */
  checked: Record<string, boolean>;
  /** Number/category chosen by the person, per column name; absent means the detected kind. */
  kinds: Record<string, FeatureKind>;
  effort: Effort;
  training: Training | null;
  results: TrainedResult[];
  models: ModelFile[];
  resultTask: Task | null;
  droppedRows: number;
  /** Shown after a run ends without an error, e.g. when it was stopped. */
  notice: string | null;
  pendingModelName: string | null;
  loadedModel: LoadedModel | null;
  useLoaded: boolean;
  prediction: PredictionResult | null;
  error: string | null;
  /** Engine versions learned from results or model files; a fact of this build, kept for the whole session. */
  versions: Partial<Record<EngineName, string>>;
  /** Requests produced by the last transition only. */
  outbox: Request[];
}

export const initialState: AppState = {
  busy: null,
  fileName: null,
  csv: null,
  target: null,
  detecting: 0,
  detection: null,
  task: null,
  checked: {},
  kinds: {},
  effort: 'balanced',
  training: null,
  results: [],
  models: [],
  resultTask: null,
  droppedRows: 0,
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

export function featureChoices(s: AppState): FeatureChoice[] {
  if (!s.csv) return [];
  return s.csv.columns
    .filter((c) => c.name !== s.target && s.checked[c.name] === true)
    .map((c) => ({ name: c.name, kind: featureKind(s, c) }));
}

export function canTrain(s: AppState): boolean {
  return (
    s.csv !== null &&
    s.busy === null &&
    s.training === null &&
    s.target !== null &&
    s.task !== null &&
    taskOptions(s).includes(s.task) &&
    featureChoices(s).length > 0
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
  if (t.phase === 'tuning') percent = Math.min(1, Math.max(0, 1 - t.msLeft / BUDGET_MS[t.effort]));
  else if (t.phase === 'starting') percent = 0;
  let label: string;
  if (t.stoppedIn !== null) label = 'Stopping…';
  else if (t.phase === 'finishing') label = 'Finishing';
  else label = `${Math.round((percent ?? 0) * 100)}%`;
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
    engine: engineLabel(r.engine, r.version),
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
      return {
        ...s,
        busy: null,
        csv: { headers: r.headers, rows: r.rows, columns: r.columns, warning: r.warning },
        target: null,
        detecting: 0,
        detection: null,
        task: null,
        checked,
        kinds: {},
      };
    }
    case 'taskDetected': {
      const detecting = Math.max(0, s.detecting - 1);
      const d = r.detection;
      return { ...s, detecting, detection: d, task: d.ok ? d.task : null };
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
          best,
        },
      };
    }
    case 'trained': {
      const stopped = s.training?.stoppedIn != null;
      return {
        ...s,
        training: null,
        results: r.results,
        models: r.models,
        resultTask: s.training?.task ?? r.models[0]?.schema.task ?? null,
        droppedRows: r.droppedRows,
        versions: { ...s.versions, ...Object.fromEntries(r.results.map((x) => [x.engine, x.version])) },
        useLoaded: false,
        notice: stopped ? 'Training was stopped early. These are the best models found so far.' : null,
      };
    }
    case 'cancelled':
      return { ...s, training: null, notice: 'Training was stopped. No model was kept.' };
    case 'modelLoaded':
      return {
        ...s,
        busy: null,
        loadedModel: {
          fileName: s.pendingModelName ?? 'model file',
          engine: engineLabel(r.engine, r.version),
          target: r.target,
          features: r.features,
        },
        pendingModelName: null,
        versions: { ...s.versions, [r.engine]: r.version },
        useLoaded: true,
        prediction: null,
      };
    case 'predicted':
      return { ...s, busy: null, prediction: r.result };
    case 'error': {
      if (r.fatal) {
        // The worker was restarted and holds nothing: forget everything it held.
        const error = RELOAD.test(r.message) ? r.message : `${r.message} Everything was cleared, so please load your CSV file again.`;
        return { ...initialState, effort: s.effort, versions: s.versions, error };
      }
      return {
        ...s,
        busy: null,
        detecting: s.busy === null && s.training === null ? Math.max(0, s.detecting - 1) : s.detecting,
        training: null,
        pendingModelName: null,
        error: r.message,
      };
    }
  }
}

function onUi(s: AppState, e: UiEvent): AppState {
  switch (e.type) {
    case 'csvChosen':
      if (s.busy !== null || s.training !== null) return s;
      return {
        ...s,
        busy: 'csv',
        fileName: e.file.name,
        csv: null,
        target: null,
        detecting: 0,
        detection: null,
        task: null,
        checked: {},
        kinds: {},
        results: [],
        models: [],
        resultTask: null,
        droppedRows: 0,
        notice: null,
        useLoaded: s.loadedModel !== null,
        prediction: null,
        error: null,
        outbox: [{ type: 'loadCsv', file: e.file }],
      };
    case 'targetChosen':
      if (!s.csv || s.training !== null || !s.csv.headers.includes(e.target)) return s;
      return {
        ...s,
        target: e.target,
        detecting: s.detecting + 1,
        detection: null,
        task: null,
        error: null,
        outbox: [{ type: 'detectTask', target: e.target }],
      };
    case 'taskChosen':
      if (!taskOptions(s).includes(e.task)) return s;
      return { ...s, task: e.task };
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
    case 'trainPressed': {
      if (!canTrain(s) || s.target === null || s.task === null) return s;
      return {
        ...s,
        training: {
          effort: s.effort,
          task: s.task,
          phase: 'starting',
          trial: 0,
          engine: null,
          best: null,
          msLeft: BUDGET_MS[s.effort],
          stoppedIn: null,
        },
        results: [],
        models: [],
        resultTask: null,
        droppedRows: 0,
        notice: null,
        prediction: null,
        error: null,
        outbox: [{ type: 'train', target: s.target, task: s.task, features: featureChoices(s), effort: s.effort }],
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
      return { ...s, useLoaded: false, prediction: null };
    case 'predictFileChosen':
      if (!canPredict(s)) return s;
      return {
        ...s,
        busy: 'predict',
        prediction: null,
        error: null,
        outbox: [{ type: 'predict', modelIndex: s.useLoaded ? 'loaded' : 0, file: e.file }],
      };
    case 'dismissError':
      return { ...s, error: null };
  }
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
    case 'error':
      return onResponse(s, event);
    default:
      return onUi(s, event);
  }
}
