import { describe, expect, it } from 'vitest';
import {
  BUDGET_MS,
  canPredict,
  canStop,
  canTrain,
  canUseTrainedModel,
  featureChoices,
  featureKind,
  formatNumber,
  initialState,
  leaderboard,
  metricName,
  plainNumber,
  qualitySentence,
  rowsLabel,
  timeLeft,
  progressView,
  reduce,
  stepOf,
  taskOptions,
  topImportance,
  type AppliedFilter,
  type AppState,
  type UiEvent, resultsAreStale, sessionToSave, activeSchema,
} from '../../src/ui/state';
import { BUDGETS } from '../../src/tuner/tune';
import type { ColumnInfo, TaskDetection } from '../../src/data/detect';
import type { ModelFile } from '../../src/model/modelFile';
import type { Response, TrainedResult } from '../../src/worker/protocol';

const col = (name: string, kind: ColumnInfo['kind'], canBeNumber = kind === 'numeric'): ColumnInfo => ({
  name, kind, reason: '', distinct: 3, missing: 0, canBeNumber,
});
const COLUMNS: ColumnInfo[] = [col('id', 'skip'), col('size', 'numeric'), col('city', 'categorical'), col('price', 'numeric')];
const csvFile = new File(['id,size,city,price\n'], 'houses.csv');

function run(state: AppState, ...events: (Response | UiEvent)[]): AppState {
  return events.reduce(reduce, state);
}

const loaded = (): AppState =>
  run(
    initialState,
    { type: 'csvChosen', file: csvFile },
    { type: 'csvLoaded', headers: COLUMNS.map((c) => c.name), rows: 600, columns: COLUMNS, warning: null, preview: [], reading: { decimalComma: [], dates: {} } },
  );

const regression: TaskDetection = { ok: true, task: 'regression', alternatives: [], classLabels: [] };
const binaryNumeric: TaskDetection = { ok: true, task: 'binary', alternatives: ['regression'], classLabels: ['0', '1'] };

const SCHEMA = { target: 'price', task: 'regression' as const, classLabels: [], features: [{ name: 'size', kind: 'numeric' as const }] };
const ready = (): AppState => run(loaded(), { type: 'targetChosen', target: 'price' }, { type: 'taskDetected', detection: regression, warnings: [] });

const result = (engine: 'xgboost' | 'lightgbm', tuning: number): TrainedResult => ({
  engine,
  version: engine === 'xgboost' ? '3.4.2' : '4.7.0',
  scores: { tuning, mae: 0.3, r2: 0.91 },
  trials: 12,
  importance: [
    { name: 'size', gain: 10 },
    { name: 'city', gain: 40 },
  ],
  params: { eta: 0.1 },
  rounds: 120,
});
const model = (engine: 'xgboost' | 'lightgbm'): ModelFile => ({
  format: 'fasttree-model',
  formatVersion: 1,
  engine,
  engineVersion: engine === 'xgboost' ? '3.4.2' : '4.7.0',
  schema: { target: 'price', task: 'regression', classLabels: [], features: [] },
  params: {},
  rounds: 1,
  scores: { tuning: 0 },
  createdAt: '',
  nativeModel: '',
});
const trained: Response = {
  type: 'trained',
  results: [result('lightgbm', 0.412), result('xgboost', 0.431)],
  droppedRows: 3,
  models: [model('lightgbm'), model('xgboost')],
};

describe('steps unlock in order', () => {
  it('starts at the upload step with nothing to train', () => {
    expect(stepOf(initialState)).toBe('upload');
    expect(canTrain(initialState)).toBe(false);
  });

  it('choosing a CSV asks the worker to load it and marks the page busy', () => {
    const s = reduce(initialState, { type: 'csvChosen', file: csvFile });
    expect(s.outbox).toEqual([{ type: 'loadCsv', file: csvFile }]);
    expect(s.busy).toBe('csv');
    expect(s.fileName).toBe('houses.csv');
    expect(stepOf(s)).toBe('upload');
  });

  it('unlocks the columns step after csvLoaded', () => {
    const s = loaded();
    expect(stepOf(s)).toBe('columns');
    expect(s.busy).toBeNull();
    expect(s.csv?.rows).toBe(600);
    expect(canTrain(s)).toBe(false);
  });

  it('keeps the size warning from csvLoaded', () => {
    const s = run(initialState, { type: 'csvChosen', file: csvFile }, {
      type: 'csvLoaded', headers: ['a', 'b'], rows: 600_001, columns: [col('a', 'numeric'), col('b', 'numeric')], warning: 'big', preview: [], reading: { decimalComma: [], dates: {} },
    });
    expect(s.csv?.warning).toBe('big');
  });

  it('enables training only with a target, a valid task and at least one feature', () => {
    const s = ready();
    expect(canTrain(s)).toBe(true);
    const none = run(s, { type: 'featureToggled', name: 'size', checked: false }, { type: 'featureToggled', name: 'city', checked: false });
    expect(featureChoices(none)).toEqual([]);
    expect(canTrain(none)).toBe(false);
  });

  it('does not enable training while detection is pending', () => {
    const s = reduce(loaded(), { type: 'targetChosen', target: 'price' });
    expect(canTrain(s)).toBe(false);
  });

  it('ignores trainPressed when training is not allowed', () => {
    const s = reduce(loaded(), { type: 'trainPressed' });
    expect(s.outbox).toEqual([]);
    expect(s.training).toBeNull();
  });
});

describe('feature columns', () => {
  it('starts skip columns unchecked and others checked; the target is never a feature', () => {
    expect(featureChoices(ready())).toEqual([
      { name: 'size', kind: 'numeric' },
      { name: 'city', kind: 'categorical' },
    ]);
  });

  it('a skip column the person checks is used as categorical', () => {
    const s = reduce(ready(), { type: 'featureToggled', name: 'id', checked: true });
    expect(featureChoices(s)).toContainEqual({ name: 'id', kind: 'categorical' });
  });

  describe('choosing number or category', () => {
    const KIND_COLUMNS: ColumnInfo[] = [
      col('id', 'skip', true), col('rooms', 'categorical', true), col('size', 'numeric'), col('city', 'categorical'),
      col('note', 'skip'), col('price', 'numeric'),
    ];
    const kindsReady = (): AppState => run(
      initialState,
      { type: 'csvChosen', file: csvFile },
      { type: 'csvLoaded', headers: KIND_COLUMNS.map((c) => c.name), rows: 600, columns: KIND_COLUMNS, warning: null, preview: [], reading: { decimalComma: [], dates: {} } },
      { type: 'targetChosen', target: 'price' },
      { type: 'taskDetected', detection: regression, warnings: [] },
    );
    const kindOf = (s: AppState, name: string) => featureChoices(s).find((f) => f.name === name)?.kind;

    it('defaults to the detected kind', () => {
      const s = kindsReady();
      expect(featureKind(s, KIND_COLUMNS[1]!)).toBe('categorical');
      expect(featureKind(s, KIND_COLUMNS[2]!)).toBe('numeric');
      expect(featureKind(s, KIND_COLUMNS[0]!)).toBe('categorical');
    });

    it('a whole-number column detected as a category can be used as a number', () => {
      const s = reduce(kindsReady(), { type: 'kindChosen', name: 'rooms', kind: 'numeric' });
      expect(kindOf(s, 'rooms')).toBe('numeric');
      expect(s.outbox).toEqual([]);
      expect(kindOf(reduce(s, { type: 'kindChosen', name: 'rooms', kind: 'categorical' }), 'rooms')).toBe('categorical');
    });

    it('a number column can be used as a category', () => {
      expect(kindOf(reduce(kindsReady(), { type: 'kindChosen', name: 'size', kind: 'categorical' }), 'size')).toBe('categorical');
    });

    it('a column that cannot be read as numbers cannot be made a number', () => {
      const s = reduce(kindsReady(), { type: 'kindChosen', name: 'city', kind: 'numeric' });
      expect(kindOf(s, 'city')).toBe('categorical');
      const note = run(kindsReady(), { type: 'featureToggled', name: 'note', checked: true }, { type: 'kindChosen', name: 'note', kind: 'numeric' });
      expect(kindOf(note, 'note')).toBe('categorical');
    });

    it('a not-used column the person ticks is a category unless changed', () => {
      let s = reduce(kindsReady(), { type: 'featureToggled', name: 'id', checked: true });
      expect(kindOf(s, 'id')).toBe('categorical');
      s = reduce(s, { type: 'kindChosen', name: 'id', kind: 'numeric' });
      expect(kindOf(s, 'id')).toBe('numeric');
    });

    it('the chosen kind is sent with the training request', () => {
      const s = run(kindsReady(), { type: 'kindChosen', name: 'rooms', kind: 'numeric' }, { type: 'trainPressed' });
      const req = s.outbox[0];
      if (req?.type !== 'train') throw new Error('no train request');
      expect(req.features).toContainEqual({ name: 'rooms', kind: 'numeric' });
    });

    it('is ignored during training and for unknown columns, and reset by a new file', () => {
      let s = run(kindsReady(), { type: 'trainPressed' }, { type: 'kindChosen', name: 'rooms', kind: 'numeric' });
      expect(s.kinds).toEqual({});
      s = reduce(kindsReady(), { type: 'kindChosen', name: 'nope', kind: 'numeric' });
      expect(s.kinds).toEqual({});
      s = run(kindsReady(), { type: 'kindChosen', name: 'rooms', kind: 'numeric' }, { type: 'csvChosen', file: csvFile });
      expect(s.kinds).toEqual({});
    });
  });

  it('a former target becomes a feature again with its own checkbox state', () => {
    const s = run(ready(), { type: 'targetChosen', target: 'size' });
    expect(featureChoices(s).map((f) => f.name)).toEqual(['city', 'price']);
  });
});

describe('task detection', () => {
  it('changing the target requests detection and clears the old task', () => {
    const s = reduce(ready(), { type: 'targetChosen', target: 'city' });
    expect(s.outbox).toEqual([{ type: 'detectTask', target: 'city' }]);
    expect(s.target).toBe('city');
    expect(s.task).toBeNull();
    expect(s.detection).toBeNull();
  });

  it('sets the task to the detected one, replacing a task chosen by hand', () => {
    let s = run(loaded(), { type: 'targetChosen', target: 'price' }, { type: 'taskDetected', detection: binaryNumeric, warnings: [] });
    s = reduce(s, { type: 'taskChosen', task: 'regression' });
    expect(s.task).toBe('regression');
    s = run(s, { type: 'targetChosen', target: 'size' }, { type: 'taskDetected', detection: binaryNumeric, warnings: [] });
    expect(s.task).toBe('binary');
  });

  it('offers the detected task plus the alternatives', () => {
    const s = run(loaded(), { type: 'targetChosen', target: 'price' }, { type: 'taskDetected', detection: binaryNumeric, warnings: [] });
    expect(taskOptions(s)).toEqual(['binary', 'regression']);
    expect(taskOptions(loaded())).toEqual([]);
  });

  it('refuses a task that is not offered', () => {
    const s = reduce(ready(), { type: 'taskChosen', task: 'multiclass' });
    expect(s.task).toBe('regression');
  });

  it('a failed detection shows its error and disables training', () => {
    const s = run(loaded(), { type: 'targetChosen', target: 'id' }, {
      type: 'taskDetected', detection: { ok: false, error: 'only one value' }, warnings: [],
    });
    expect(s.detection).toEqual({ ok: false, error: 'only one value' });
    expect(s.task).toBeNull();
    expect(taskOptions(s)).toEqual([]);
    expect(canTrain(s)).toBe(false);
  });

  it('with two quick target changes, waits for the last answer', () => {
    let s = run(loaded(), { type: 'targetChosen', target: 'size' }, { type: 'targetChosen', target: 'price' });
    s = reduce(s, { type: 'taskDetected', detection: binaryNumeric, warnings: [] });
    expect(canTrain(s)).toBe(false);
    s = reduce(s, { type: 'taskDetected', detection: regression, warnings: [] });
    expect(s.task).toBe('regression');
    expect(canTrain(s)).toBe(true);
  });
});

describe('training', () => {
  it('sends the train request with the choices and the effort', () => {
    const s = run(ready(), { type: 'effortChosen', effort: 'quick' }, { type: 'trainPressed' });
    expect(s.outbox).toEqual([{
      type: 'train', target: 'price', task: 'regression', effort: 'quick',
      features: [{ name: 'size', kind: 'numeric' }, { name: 'city', kind: 'categorical' }],
    }]);
    expect(stepOf(s)).toBe('training');
    expect(canTrain(s)).toBe(false);
  });

  it('defaults to balanced effort', () => {
    expect(initialState.effort).toBe('balanced');
  });

  it('uses the same time budgets as the tuner', () => {
    expect(BUDGET_MS).toEqual(BUDGETS);
  });

  it('progress during tuning shows 1 - msLeft/budget, the trial, the engine and the best score', () => {
    const s = run(ready(), { type: 'effortChosen', effort: 'quick' }, { type: 'trainPressed' }, {
      type: 'progress',
      progress: { phase: 'tuning', trial: 7, engine: 'xgboost', bestByEngine: { xgboost: 0.5, lightgbm: 0.42 }, msLeft: 7_500 },
    });
    const p = progressView(s);
    expect(p?.percent).toBeCloseTo(0.75);
    expect(p?.label).toBe('75%');
    expect(p?.trial).toBe(7);
    expect(p?.engine).toBe('XGBoost');
    expect(p?.best).toBe('0.42');
    expect(p?.metric).toBe('RMSE');
  });

  it('clamps percent to [0, 1]', () => {
    const base = run(ready(), { type: 'effortChosen', effort: 'quick' }, { type: 'trainPressed' });
    const prog = (msLeft: number): Response => ({
      type: 'progress', progress: { phase: 'tuning', trial: 1, engine: 'lightgbm', bestByEngine: {}, msLeft },
    });
    expect(progressView(reduce(base, prog(-5)))?.percent).toBe(1);
    expect(progressView(reduce(base, prog(90_000)))?.percent).toBe(0);
    expect(progressView(reduce(base, prog(1)))?.best).toBeNull();
  });

  it('shows "Finishing" with an indeterminate bar in the finishing phase', () => {
    const s = run(ready(), { type: 'trainPressed' }, {
      type: 'progress', progress: { phase: 'finishing', trial: 30, engine: 'lightgbm', bestByEngine: { lightgbm: 0.4 }, msLeft: 0 },
    });
    expect(progressView(s)?.label).toBe('Finishing');
    expect(progressView(s)?.percent).toBeNull();
  });

  it('trained fills the leaderboard, best first, with a star on the first row', () => {
    const s = run(ready(), { type: 'trainPressed' }, trained);
    expect(stepOf(s)).toBe('results');
    expect(s.droppedRows).toBe(3);
    const rows = leaderboard(s);
    expect(rows.map((r) => r.engine)).toEqual(['LightGBM 4.7.0', 'XGBoost 3.4.2']);
    expect(rows.map((r) => r.best)).toEqual([true, false]);
    expect(rows[0]?.metric).toBe('RMSE');
    expect(rows[0]?.value).toBe('0.412');
    expect(rows[0]?.extras).toEqual([{ label: 'MAE', value: '0.3' }, { label: 'R²', value: '0.91' }]);
    expect(canTrain(s)).toBe(true);
  });

  it('starting a new training clears the previous results', () => {
    const s = run(ready(), { type: 'trainPressed' }, trained, { type: 'trainPressed' });
    expect(s.results).toEqual([]);
    expect(s.models).toEqual([]);
    expect(leaderboard(s)).toEqual([]);
    expect(stepOf(s)).toBe('training');
  });
});

describe('stopping', () => {
  const training = (): AppState => run(ready(), { type: 'trainPressed' }, {
    type: 'progress', progress: { phase: 'tuning', trial: 2, engine: 'xgboost', bestByEngine: {}, msLeft: 60_000 },
  });

  it('Stop during tuning sends cancel once and shows "Stopping…" until a result arrives', () => {
    let s = reduce(training(), { type: 'stopPressed' });
    expect(s.outbox).toEqual([{ type: 'cancel', phase: 'tuning' }]);
    expect(progressView(s)?.label).toBe('Stopping…');
    expect(canStop(s)).toBe(false);
    s = reduce(s, { type: 'stopPressed' });
    expect(s.outbox).toEqual([]);
    s = reduce(s, { type: 'progress', progress: { phase: 'finishing', trial: 2, engine: 'xgboost', bestByEngine: {}, msLeft: 0 } });
    expect(progressView(s)?.label).toBe('Stopping…');
    s = reduce(s, trained);
    expect(s.training).toBeNull();
    expect(leaderboard(s)).toHaveLength(2);
  });

  it('Stop during finishing sends cancel again', () => {
    let s = reduce(training(), { type: 'stopPressed' });
    s = reduce(s, { type: 'progress', progress: { phase: 'finishing', trial: 2, engine: 'xgboost', bestByEngine: {}, msLeft: 0 } });
    expect(canStop(s)).toBe(true);
    s = reduce(s, { type: 'stopPressed' });
    expect(s.outbox).toEqual([{ type: 'cancel', phase: 'finishing' }]);
    expect(canStop(s)).toBe(false);
  });

  it('Stop before any progress is a stop of the search', () => {
    const s = run(ready(), { type: 'trainPressed' }, { type: 'stopPressed' });
    expect(s.outbox).toEqual([{ type: 'cancel', phase: 'tuning' }]);
  });

  it('Stop first pressed during finishing sends the finishing phase', () => {
    const s = run(training(), {
      type: 'progress', progress: { phase: 'finishing', trial: 2, engine: 'xgboost', bestByEngine: {}, msLeft: 0 },
    }, { type: 'stopPressed' });
    expect(s.outbox).toEqual([{ type: 'cancel', phase: 'finishing' }]);
    expect(s.training?.stoppedIn).toBe('finishing');
  });

  it('shows the stopped-early note only when the worker says the search was cut short', () => {
    const early = run(training(), { type: 'stopPressed' }, { ...trained, stoppedEarly: true } as Response);
    expect(early.notice).toBe('Training was stopped early. These are the best models found so far.');
  });

  it('shows no stopped-early note when Stop was ignored and the run completed', () => {
    const s = run(training(), { type: 'stopPressed' }, trained);
    expect(s.notice).toBeNull();
    expect(s.models).toHaveLength(2);
  });

  it('cancelled returns to the columns step with the choices kept and no results', () => {
    const s = run(training(), { type: 'stopPressed' }, { type: 'cancelled' });
    expect(stepOf(s)).toBe('columns');
    expect(s.target).toBe('price');
    expect(s.task).toBe('regression');
    expect(featureChoices(s)).toHaveLength(2);
    expect(s.results).toEqual([]);
    expect(s.error).toBeNull();
    expect(canTrain(s)).toBe(true);
  });
});

describe('errors', () => {
  it('a non-fatal error during training shows the banner and returns to the columns step', () => {
    const s = run(ready(), { type: 'trainPressed' }, { type: 'error', message: 'No model could be trained.', fatal: false });
    expect(s.error).toBe('No model could be trained.');
    expect(stepOf(s)).toBe('columns');
    expect(s.target).toBe('price');
    expect(canTrain(s)).toBe(true);
  });

  it('a non-fatal error while loading a CSV leaves the upload step usable', () => {
    const s = run(initialState, { type: 'csvChosen', file: csvFile }, { type: 'error', message: 'Only one column.', fatal: false });
    expect(s.error).toBe('Only one column.');
    expect(s.busy).toBeNull();
    expect(stepOf(s)).toBe('upload');
  });

  it('a fatal error clears the data and asks to load the file again', () => {
    const s = run(ready(), { type: 'trainPressed' }, { type: 'error', message: 'Out of memory.', fatal: true });
    expect(s.csv).toBeNull();
    expect(s.target).toBeNull();
    expect(s.training).toBeNull();
    expect(stepOf(s)).toBe('upload');
    expect(s.error).toMatch(/^Out of memory\. .*load your CSV file again/);
  });

  it('a fatal error that already says to load the CSV again is not repeated', () => {
    const msg = 'It has been restarted; load your CSV again.';
    const s = reduce(ready(), { type: 'error', message: msg, fatal: true });
    expect(s.error).toBe(msg);
  });

  it('a fatal error that says to reload the page is shown as it is', () => {
    const msg = 'The page could not start its background worker. Reload the page.';
    expect(reduce(ready(), { type: 'error', message: msg, fatal: true }).error).toBe(msg);
  });

  it('a model file that cannot be read shows an error', () => {
    const s = reduce(ready(), { type: 'modelFileUnreadable' });
    expect(s.error).toBe('That file could not be read.');
    expect(s.busy).toBeNull();
  });

  it('a fatal error also forgets trained and loaded models', () => {
    let s = run(ready(), { type: 'trainPressed' }, trained, { type: 'modelFileChosen', name: 'm.fasttree.json', text: '{}' }, {
      type: 'modelLoaded', engine: 'xgboost', version: '3.4.2', target: 'price', features: ['size'], schema: SCHEMA,
    });
    s = reduce(s, { type: 'error', message: 'boom', fatal: true });
    expect(s.models).toEqual([]);
    expect(s.loadedModel).toBeNull();
    expect(canPredict(s)).toBe(false);
  });

  it('a new user action clears the banner, and it can be dismissed', () => {
    const s = run(initialState, { type: 'csvChosen', file: csvFile }, { type: 'error', message: 'x', fatal: false });
    expect(reduce(s, { type: 'dismissError' }).error).toBeNull();
    expect(reduce(s, { type: 'csvChosen', file: csvFile }).error).toBeNull();
  });
});

describe('predict', () => {
  const newCsv = new File(['size,city\n'], 'new.csv');

  it('is disabled until there is a trained or loaded model', () => {
    expect(canPredict(ready())).toBe(false);
    expect(canPredict(run(ready(), { type: 'trainPressed' }, trained))).toBe(true);
  });

  it('predicts with the starred model', () => {
    const s = run(ready(), { type: 'trainPressed' }, trained, { type: 'predictFileChosen', file: newCsv });
    expect(s.outbox).toEqual([{ type: 'predict', modelIndex: 0, file: newCsv }]);
    expect(s.busy).toBe('predict');
  });

  it('loading a model file works on a fresh page and that model is used', () => {
    let s = reduce(initialState, { type: 'modelFileChosen', name: 'price-xgboost.fasttree.json', text: '{"a":1}' });
    expect(s.outbox).toEqual([{ type: 'loadModel', text: '{"a":1}' }]);
    s = reduce(s, { type: 'modelLoaded', engine: 'xgboost', version: '3.4.2', target: 'price', features: ['size', 'city'], schema: SCHEMA });
    expect(s.loadedModel).toEqual({ fileName: 'price-xgboost.fasttree.json', engine: 'XGBoost 3.4.2', target: 'price', features: ['size', 'city'], schema: SCHEMA });
    expect(s.useLoaded).toBe(true);
    expect(canPredict(s)).toBe(true);
    s = reduce(s, { type: 'predictFileChosen', file: newCsv });
    expect(s.outbox).toEqual([{ type: 'predict', modelIndex: 'loaded', file: newCsv }]);
  });

  it('can go back to the trained model after loading a file', () => {
    const s = run(ready(), { type: 'trainPressed' }, trained, { type: 'modelFileChosen', name: 'm', text: '{}' }, {
      type: 'modelLoaded', engine: 'xgboost', version: '3.4.2', target: 'price', features: ['size'], schema: SCHEMA,
    }, { type: 'useTrainedModel' }, { type: 'predictFileChosen', file: newCsv });
    expect(s.outbox).toEqual([{ type: 'predict', modelIndex: 0, file: newCsv }]);
  });

  it('ignores switching back to the trained model while a prediction runs', () => {
    let s = run(ready(), { type: 'trainPressed' }, trained, { type: 'modelFileChosen', name: 'm', text: '{}' }, {
      type: 'modelLoaded', engine: 'xgboost', version: '3.4.2', target: 'price', features: ['size'], schema: SCHEMA,
    }, { type: 'predictFileChosen', file: newCsv });
    expect(s.busy).toBe('predict');
    s = reduce(s, { type: 'useTrainedModel' });
    expect(s.useLoaded).toBe(true);
    expect(canUseTrainedModel(s)).toBe(false);
    s = reduce(s, { type: 'predicted', result: { csv: 'a\n1', rows: 1, unseenCategories: 0, unparsedNumbers: 0, probabilityOf: null } });
    expect(canUseTrainedModel(s)).toBe(true);
    s = reduce(s, { type: 'useTrainedModel' });
    expect(s.useLoaded).toBe(false);
  });

  it('a new training switches predictions back to the newly trained model', () => {
    const s = run(initialState, { type: 'modelFileChosen', name: 'm', text: '{}' }, {
      type: 'modelLoaded', engine: 'xgboost', version: '3.4.2', target: 'price', features: ['size'], schema: SCHEMA,
    });
    const after = run({ ...ready(), loadedModel: s.loadedModel, useLoaded: true }, { type: 'trainPressed' }, trained, {
      type: 'predictFileChosen', file: newCsv,
    });
    expect(after.outbox).toEqual([{ type: 'predict', modelIndex: 0, file: newCsv }]);
  });

  it('a bad model file shows an error and keeps the previous model', () => {
    const s = run(initialState, { type: 'modelFileChosen', name: 'x.json', text: 'nope' }, {
      type: 'error', message: 'Not a fasttree model file.', fatal: false,
    });
    expect(s.error).toBe('Not a fasttree model file.');
    expect(s.loadedModel).toBeNull();
    expect(s.busy).toBeNull();
  });

  it('stores the prediction result', () => {
    const r = { csv: 'a\n1', rows: 1, unseenCategories: 1, unparsedNumbers: 0, probabilityOf: 'yes' };
    const s = run(ready(), { type: 'trainPressed' }, trained, { type: 'predictFileChosen', file: newCsv }, { type: 'predicted', result: r });
    expect(s.prediction).toEqual(r);
    expect(s.busy).toBeNull();
  });
});

describe('display helpers', () => {
  it('names the tuning metric by task', () => {
    expect(metricName('regression')).toBe('RMSE');
    expect(metricName('binary')).toBe('Log loss');
    expect(metricName('multiclass')).toBe('Log loss');
  });

  it('formats numbers with 4 significant digits', () => {
    expect(formatNumber(0.412345)).toBe('0.4123');
    expect(formatNumber(12345.6)).toBe('12350');
    expect(formatNumber(1)).toBe('1');
    expect(formatNumber(Number.NaN)).toBe('–');
  });

  it('lists the top features by gain, scaled to the largest', () => {
    const imp = Array.from({ length: 12 }, (_, i) => ({ name: `f${i}`, gain: i }));
    const top = topImportance({ ...result('xgboost', 1), importance: imp });
    expect(top).toHaveLength(10);
    expect(top[0]).toEqual({ name: 'f11', share: 1 });
    expect(top[9]?.name).toBe('f2');
  });

  it('leaves out features that were never used', () => {
    const top = topImportance({ ...result('xgboost', 1), importance: [{ name: 'a', gain: 0 }, { name: 'b', gain: 2 }] });
    expect(top).toEqual([{ name: 'b', share: 1 }]);
  });

  it('shows classification extras in order', () => {
    const cls: Response = {
      ...trained,
      results: [{ ...result('lightgbm', 0.2), scores: { tuning: 0.2, accuracy: 0.9, auc: 0.95 } }],
    } as Response;
    let s = run(loaded(), { type: 'targetChosen', target: 'price' }, { type: 'taskDetected', detection: binaryNumeric, warnings: [] });
    s = run(s, { type: 'trainPressed' }, cls);
    expect(leaderboard(s)[0]?.metric).toBe('Log loss');
    expect(leaderboard(s)[0]?.extras).toEqual([{ label: 'Accuracy', value: '0.9' }, { label: 'AUC', value: '0.95' }]);
  });
});

describe('engine versions', () => {
  it('names engines without versions only before any version is known', () => {
    const s = run(ready(), { type: 'trainPressed' }, {
      type: 'progress', progress: { phase: 'tuning', trial: 1, engine: 'xgboost', bestByEngine: {}, msLeft: 1 },
    });
    expect(progressView(s)?.engine).toBe('XGBoost');
    expect(s.versions).toEqual({});
  });

  it('remembers versions from results and shows them in a later run and after a fatal error', () => {
    let s = run(ready(), { type: 'trainPressed' }, trained);
    expect(s.versions).toEqual({ lightgbm: '4.7.0', xgboost: '3.4.2' });
    s = run(s, { type: 'trainPressed' }, {
      type: 'progress', progress: { phase: 'tuning', trial: 1, engine: 'xgboost', bestByEngine: {}, msLeft: 1 },
    });
    expect(progressView(s)?.engine).toBe('XGBoost 3.4.2');
    expect(s.versions.lightgbm).toBe('4.7.0');
    s = reduce(s, { type: 'error', message: 'boom', fatal: true });
    expect(s.versions).toEqual({ lightgbm: '4.7.0', xgboost: '3.4.2' });
  });

  it('learns a version from a loaded model file', () => {
    const s = run(initialState, { type: 'modelFileChosen', name: 'm', text: '{}' }, {
      type: 'modelLoaded', engine: 'lightgbm', version: '4.7.0', target: 'price', features: ['size'], schema: SCHEMA,
    });
    expect(s.versions).toEqual({ lightgbm: '4.7.0' });
  });
});

describe('row filter', () => {
  const filtered = new File(['id,size,city,price\n'], 'houses.csv');
  const filter: AppliedFilter = {
    conditions: [{ column: 'city', op: 'eq', value: 'Oslo' }],
    joiner: 'all',
    custom: null,
    summary: 'city is Oslo',
    total: 600,
  };
  const loadedAgain = (rows: number, columns = COLUMNS): Response => ({
    type: 'csvLoaded', headers: columns.map((c) => c.name), rows, columns, warning: null, preview: [], reading: { decimalComma: [], dates: {} },
  });

  it('remembers the chosen file as the source and starts without a filter', () => {
    const s = loaded();
    expect(s.source).toBe(csvFile);
    expect(s.filter).toBeNull();
    expect(rowsLabel(s)).toBe('600 rows');
  });

  it('tells the worker where the kept rows were in the whole file, also when the data is read again', () => {
    const rows = Int32Array.from([0, 2, 5]);
    const reading = run(ready(), { type: 'filterApplied', file: filtered, filter: { ...filter, rows } });
    expect(reading.outbox).toEqual([{ type: 'loadCsv', file: filtered, hints: { decimalComma: [], dates: {} }, fileRows: rows }]);
    const after = run(reading, loadedAgain(3));
    const again = run(after, { type: 'recipeChanged', recipe: { ...after.recipe, dedupe: true } });
    expect(again.outbox[0]).toMatchObject({ type: 'loadCsv', file: filtered, fileRows: rows });
  });

  it('reads the kept rows while the data on screen stays, then shows the filter', () => {
    const before = run(ready(), { type: 'featureToggled', name: 'id', checked: true }, { type: 'kindChosen', name: 'size', kind: 'categorical' });
    const reading = run(before, { type: 'filterApplied', file: filtered, filter });
    expect(reading.outbox).toEqual([{ type: 'loadCsv', file: filtered, hints: { decimalComma: [], dates: {} } }]);
    expect(reading.busy).toBe('csv');
    expect(reading.csv).toBe(before.csv);
    expect(reading.filter).toBeNull();
    expect(reading.source).toBe(csvFile);

    const after = run(reading, loadedAgain(150));
    expect(after.filter).toEqual(filter);
    expect(after.source).toBe(csvFile);
    expect(rowsLabel(after)).toBe('150 rows of 600');
    // The person's choices come back, and the column to predict is looked at again.
    expect(after.target).toBe('price');
    expect(after.checked.id).toBe(true);
    expect(after.kinds.size).toBe('categorical');
    expect(after.detecting).toBe(1);
    expect(after.outbox).toEqual([{ type: 'detectTask', target: 'price' }]);
    expect(canTrain(after)).toBe(false);
    expect(canTrain(run(after, { type: 'taskDetected', detection: regression, warnings: [] }))).toBe(true);
  });

  it('keeps the kind of prediction the person chose when it is still possible', () => {
    const chosen = run(loaded(), { type: 'targetChosen', target: 'price' }, { type: 'taskDetected', detection: binaryNumeric, warnings: [] }, { type: 'taskChosen', task: 'regression' });
    const reloaded = run(chosen, { type: 'filterApplied', file: filtered, filter }, loadedAgain(150));
    expect(run(reloaded, { type: 'taskDetected', detection: binaryNumeric, warnings: [] }).task).toBe('regression');
    // Not possible any more: fall back to what was detected.
    expect(run(reloaded, { type: 'taskDetected', detection: { ok: true, task: 'binary', alternatives: [], classLabels: ['0', '1'] }, warnings: [] }).task).toBe('binary');
  });

  it('drops a target the filtered file no longer has', () => {
    const fewer = COLUMNS.slice(0, 3);
    const s = run(ready(), { type: 'filterApplied', file: filtered, filter }, loadedAgain(150, fewer));
    expect(s.target).toBeNull();
    expect(s.detecting).toBe(0);
    expect(s.outbox).toEqual([]);
  });

  it('removing the filter reads the source again and clears it', () => {
    const on = run(ready(), { type: 'filterApplied', file: filtered, filter }, loadedAgain(150), { type: 'taskDetected', detection: regression, warnings: [] });
    const off = run(on, { type: 'filterApplied', file: csvFile, filter: null });
    expect(off.outbox).toEqual([{ type: 'loadCsv', file: csvFile, hints: { decimalComma: [], dates: {} } }]);
    const s = run(off, loadedAgain(600));
    expect(s.filter).toBeNull();
    expect(rowsLabel(s)).toBe('600 rows');
    expect(s.target).toBe('price');
  });

  it('keeps the previous data and filter when the kept rows cannot be read', () => {
    const before = ready();
    const s = run(before, { type: 'filterApplied', file: filtered, filter }, { type: 'error', message: 'Bad file.', fatal: false });
    expect(s.csv).toBe(before.csv);
    expect(s.filter).toBeNull();
    expect(s.pending).toBeNull();
    expect(s.busy).toBeNull();
    expect(s.error).toBe('Bad file.');
    // A later plain load must not be mistaken for a filtered one.
    expect(run(s, { type: 'csvChosen', file: csvFile }, loadedAgain(600)).target).toBeNull();
  });

  it('keeps the earlier model, says it is out of date, and compares after training again', () => {
    const done = run(ready(), { type: 'trainPressed' }, trained);
    expect(done.results.length).toBeGreaterThan(0);
    expect(done.trainedOn).toEqual({ rows: 600, filter: null });
    expect(resultsAreStale(done)).toBe(false);
    const s = run(done, { type: 'filterApplied', file: filtered, filter }, loadedAgain(150), { type: 'taskDetected', detection: regression, warnings: [] });
    expect(s.results).toEqual(done.results);
    expect(s.models).toEqual(done.models);
    expect(resultsAreStale(s)).toBe(true);
    const again = run(s, { type: 'trainPressed' });
    expect(again.previous).toEqual({ quality: qualitySentence(done), rows: 600, filter: null });
    const after = run(again, trained);
    expect(after.trainedOn).toEqual({ rows: 150, filter: filter.summary });
    expect(resultsAreStale(after)).toBe(false);
  });

  it('is ignored while busy, training or without data', () => {

    const training = run(ready(), { type: 'trainPressed' });
    expect(run(training, { type: 'filterApplied', file: filtered, filter }).outbox).toEqual([]);
    expect(run(initialState, { type: 'filterApplied', file: filtered, filter })).toEqual(initialState);
    const busy = run(ready(), { type: 'filterApplied', file: filtered, filter });
    expect(run(busy, { type: 'filterApplied', file: filtered, filter }).outbox).toEqual([]);
  });

  it('a newly chosen file drops the filter', () => {
    const on = run(ready(), { type: 'filterApplied', file: filtered, filter }, loadedAgain(150));
    const other = new File(['a,b\n'], 'other.csv');
    const s = run(on, { type: 'csvChosen', file: other });
    expect(s.filter).toBeNull();
    expect(s.source).toBe(other);
  });
});

describe('plain words', () => {
  it('says how long is left the way a person would', () => {
    expect(timeLeft(120_000)).toBe('about 2 minutes left');
    expect(timeLeft(61_000)).toBe('about 1 minute left');
    expect(timeLeft(44_000)).toBe('about 40 seconds left');
    expect(timeLeft(9_000)).toBe('a few seconds left');
    expect(timeLeft(-5)).toBe('a few seconds left');
  });

  it('rounds numbers for a sentence', () => {
    expect(plainNumber(23_712.4)).toBe('23,700');
    expect(plainNumber(0.30412)).toBe('0.304');
    expect(plainNumber(Number.NaN)).toBe('–');
  });

  it('describes a number model by its average miss', () => {
    const s = run(ready(), { type: 'trainPressed' }, trained);
    expect(qualitySentence(s)).toBe('On rows it had not seen, its guess for “price” was off by about 0.3 on average.');
    expect(qualitySentence(ready())).toBeNull();
  });

  it('describes a category model by how often it was right', () => {
    const s = run(loaded(), { type: 'targetChosen', target: 'price' }, { type: 'taskDetected', detection: binaryNumeric, warnings: [] }, { type: 'trainPressed' }, {
      ...trained,
      results: [{ ...result('xgboost', 0.2), scores: { tuning: 0.2, accuracy: 0.9349, auc: 0.97 } }],
    } as Response);
    expect(qualitySentence(s)).toBe('On rows it had not seen, it got “price” right 93.5% of the time.');
  });
});

describe('a row typed by hand', () => {
  it('asks the worker, numbers the questions, and keeps only the latest answer', () => {
    const done = run(ready(), { type: 'trainPressed' }, trained);
    const a = run(done, { type: 'rowTyped', values: { size: '80' } });
    expect(a.outbox).toEqual([{ type: 'predictOne', modelIndex: 0, values: { size: '80' }, id: 1 }]);
    const b = run(a, { type: 'rowTyped', values: { size: '90' } });
    expect(b.one.asked).toBe(2);
    const answer = { task: 'regression' as const, prediction: '5', probability: null, reasons: [], unusable: [] };
    expect(run(b, { type: 'predictedOne', id: 1, answer }).one.answer).toBeNull();
    const got = run(b, { type: 'predictedOne', id: 2, answer });
    expect(got.one).toEqual({ asked: 2, waiting: false, answer, values: { size: '90' } });
  });

  it('is not sent without a model or while training', () => {
    expect(run(ready(), { type: 'rowTyped', values: {} }).outbox).toEqual([]);
    expect(run(ready(), { type: 'trainPressed' }, { type: 'rowTyped', values: {} }).outbox).toEqual([]);
  });
});

describe('keeping the session', () => {
  it('saves what is on screen and puts it back after a reload', () => {
    const done = run(ready(), { type: 'trainPressed' }, trained);
    const saved = sessionToSave(done)!;
    expect(saved.target).toBe('price');
    expect(saved.models).toEqual(done.models);
    expect(sessionToSave(run(ready(), { type: 'trainPressed' }))).toBeNull();
    expect(sessionToSave(initialState)).toBeNull();

    const back = reduce(initialState, { type: 'sessionRestored', saved });
    expect(back.outbox).toEqual([
      { type: 'loadCsv', file: saved.current, hints: saved.reading },
      { type: 'restoreModels', models: saved.models },
    ]);
    expect(back.results).toEqual(done.results);
    const shown = run(back, { type: 'csvLoaded', headers: COLUMNS.map((c) => c.name), rows: 600, columns: COLUMNS, warning: null, preview: [], reading: { decimalComma: [], dates: {} } }, { type: 'taskDetected', detection: regression, warnings: [] });
    expect(shown.target).toBe('price');
    expect(shown.task).toBe('regression');
    expect(canPredict(shown)).toBe(true);
    expect(activeSchema(shown)).toEqual(done.models[0]!.schema);
  });

  it('is ignored once a file is on screen, and start over forgets everything', () => {
    const done = run(ready(), { type: 'trainPressed' }, trained);
    const saved = sessionToSave(done)!;
    expect(reduce(done, { type: 'sessionRestored', saved })).toEqual({ ...done, outbox: [] });
    const fresh = reduce(done, { type: 'startOver' });
    expect(fresh.csv).toBeNull();
    expect(fresh.results).toEqual([]);
    expect(fresh.outbox).toEqual([{ type: 'restoreModels', models: [] }]);
  });
});

describe('files that need converting', () => {
  it('shows reading, then takes the converted file, or reports the failure', () => {
    const waiting = reduce(initialState, { type: 'importing', name: 'homes.xlsx', purpose: 'data' });
    expect(waiting.busy).toBe('import');
    expect(waiting.fileName).toBe('homes.xlsx');
    const chosen = reduce(waiting, { type: 'csvChosen', file: csvFile });
    expect(chosen.busy).toBe('csv');
    expect(chosen.outbox).toEqual([{ type: 'loadCsv', file: csvFile }]);
    const failed = reduce(waiting, { type: 'importFailed', message: 'no' });
    expect(failed.busy).toBeNull();
    expect(failed.error).toBe('no');
  });
});

describe('rare answers, more yes/no columns, and the cut-off', () => {
  const two = (name: string): ColumnInfo => ({ ...col(name, 'categorical'), distinct: 2 });
  const COLS: ColumnInfo[] = [col('size', 'numeric'), two('late'), two('refund'), two('fraud')];
  const yesNo: TaskDetection = { ok: true, task: 'binary', alternatives: [], classLabels: ['no', 'yes'] };
  const start = (): AppState =>
    run(
      initialState,
      { type: 'csvChosen', file: csvFile },
      { type: 'csvLoaded', headers: COLS.map((c) => c.name), rows: 600, columns: COLS, warning: null, preview: [], reading: { decimalComma: [], dates: {} } },
      { type: 'targetChosen', target: 'fraud' },
      { type: 'taskDetected', detection: yesNo, warnings: [] },
    );
  const trainRequest = (s: AppState) => {
    const req = run(s, { type: 'trainPressed' }).outbox[0];
    if (req?.type !== 'train') throw new Error('no train request');
    return req;
  };

  it('weights rare answers up only when asked', () => {
    expect(trainRequest(start()).balance).toBeUndefined();
    expect(trainRequest(run(start(), { type: 'balanceToggled', checked: true })).balance).toBe(true);
  });

  it('asks for a repeatable result only when ticked', () => {
    expect(initialState.repeatable).toBe(false);
    expect(trainRequest(start()).repeatable).toBeUndefined();
    expect(trainRequest(run(start(), { type: 'repeatableToggled', checked: true })).repeatable).toBe(true);
  });

  it('ticking more yes/no columns makes it a several-labels task and takes them out of the columns learned from', () => {
    const s = run(start(), { type: 'alsoToggled', name: 'late', checked: true }, { type: 'alsoToggled', name: 'size', checked: true });
    expect(s.also).toEqual(['late']); // "size" is not a yes/no column
    const req = trainRequest(s);
    expect(req).toMatchObject({ task: 'multilabel', target: 'fraud', labelColumns: ['fraud', 'late'] });
    expect(req.features.map((f) => f.name)).toEqual(['size', 'refund']);
    // Another column to predict starts afresh.
    expect(run(s, { type: 'targetChosen', target: 'late' }).also).toEqual([]);
    expect(trainRequest(run(s, { type: 'alsoToggled', name: 'late', checked: false }))).toMatchObject({ task: 'binary' });
  });

  it('a cut-off is written into the models, sent to the worker, and changes the quality sentence', () => {
    const check = { kind: 'table' as const, counts: [[90, 0], [6, 4]], cut: { pos: 10, neg: 90, tp: Array.from({ length: 99 }, (_, i) => (i < 20 ? 9 : 4)), fp: Array.from({ length: 99 }, (_, i) => (i < 20 ? 30 : 0)) } };
    const binaryModel = (engine: 'xgboost' | 'lightgbm'): ModelFile => ({ ...model(engine), schema: { target: 'fraud', task: 'binary', classLabels: ['no', 'yes'], features: [] } });
    const done = run(start(), { type: 'trainPressed' }, {
      type: 'trained', droppedRows: 0, models: [binaryModel('lightgbm'), binaryModel('xgboost')],
      results: [{ ...result('lightgbm', 0.2), scores: { tuning: 0.2, accuracy: 0.94 }, check }, { ...result('xgboost', 0.3), scores: { tuning: 0.3, accuracy: 0.9 } }],
    });
    expect(qualitySentence(done)).toContain('94%');
    const moved = run(done, { type: 'cutoffChosen', value: 0.1 });
    expect(moved.models.map((m) => m.schema.threshold)).toEqual([0.1, 0.1]);
    expect(moved.outbox).toEqual([{ type: 'restoreModels', models: moved.models }]);
    expect(qualitySentence(moved)).toContain('69%'); // (60 + 9) of 100
    expect(sessionToSave(moved)?.models[0]?.schema.threshold).toBe(0.1);
    // Back at one half the model file carries no cut-off at all.
    expect('threshold' in run(moved, { type: 'cutoffChosen', value: 0.5 }).models[0]!.schema).toBe(false);
    // Not while training, and never outside 0..1.
    expect(run(moved, { type: 'cutoffChosen', value: 1 })).toMatchObject({ outbox: [] });
    expect(run(moved, { type: 'trainPressed' }, { type: 'cutoffChosen', value: 0.3 }).outbox).toEqual([]);
  });
});

describe('forecasting', () => {
  const COLS: ColumnInfo[] = [col('day', 'skip'), col('shop', 'categorical'), col('sales', 'numeric'), { ...col('day (month)', 'numeric'), derivedFrom: 'day' }];
  const start = (dates: Record<string, 'ymd'> = { day: 'ymd' }): AppState =>
    run(
      initialState,
      { type: 'csvChosen', file: csvFile },
      { type: 'csvLoaded', headers: ['day', 'shop', 'sales'], rows: 600, columns: COLS, warning: null, preview: [], reading: { decimalComma: [], dates } },
      { type: 'targetChosen', target: 'sales' },
      { type: 'taskDetected', detection: regression, warnings: [] },
    );
  const trainRequest = (s: AppState) => {
    const req = run(s, { type: 'trainPressed' }).outbox[0];
    if (req?.type !== 'train') throw new Error('no train request');
    return req;
  };

  it('is sent with the training only when switched on, with the first date column unless another is chosen', () => {
    expect(trainRequest(start()).forecast).toBeUndefined();
    const on = run(start(), { type: 'forecastChanged', change: { on: true } });
    expect(trainRequest(on).forecast).toEqual({ date: 'day', series: null, horizon: 7 });
    const more = run(on, { type: 'forecastChanged', change: { series: 'shop', horizon: 3 } });
    expect(trainRequest(more).forecast).toEqual({ date: 'day', series: 'shop', horizon: 3 });
    expect(sessionToSave(more)?.forecast).toEqual({ on: true, date: null, series: 'shop', horizon: 3, known: [] });
  });

  it('needs a date column and a whole number of steps', () => {
    const none = run(start({}), { type: 'forecastChanged', change: { on: true } });
    expect(trainRequest(none).forecast).toBeUndefined();
    const bad = run(start(), { type: 'forecastChanged', change: { on: true, horizon: 2.5 } });
    expect(canTrain(bad)).toBe(false);
    expect(run(bad, { type: 'trainPressed' }).outbox).toEqual([]);
  });

  it('a forecasting model takes a history file, or the data on screen', () => {
    const spec = { date: 'day', series: null, horizon: 7, order: 'ymd' as const, step: { unit: 'day' as const, n: 1 }, offsets: [0], windows: [], carried: [], calendar: [] };
    const fm = (engine: 'xgboost' | 'lightgbm'): ModelFile => ({ ...model(engine), schema: { target: 'sales', task: 'regression', classLabels: [], features: [], forecast: spec } });
    const done = run(start(), { type: 'forecastChanged', change: { on: true } }, { type: 'trainPressed' }, {
      type: 'trained', droppedRows: 7, models: [fm('lightgbm')],
      results: [{ ...result('lightgbm', 2), check: { kind: 'backtest', series: null, when: ['2024-01-01'], actual: [1], predicted: [1.5], mae: 3.21, naiveMae: 9, ahead: '1 week' } }],
    });
    expect(qualitySentence(done)).toBe('Forecasting “sales” 1 week ahead, on the latest part of the history it had not seen, it was off by about 3.21 on average.');
    expect(run(done, { type: 'forecastPressed' })).toMatchObject({ busy: 'predict', outbox: [{ type: 'forecast', modelIndex: 0 }] });
    const f = new File(['x'], 'newer.csv');
    expect(run(done, { type: 'predictFileChosen', file: f }).outbox).toEqual([{ type: 'forecast', modelIndex: 0, file: f }]);
    // Not for a model that does not forecast.
    expect(run(ready(), { type: 'forecastPressed' }).outbox).toEqual([]);
  });
});
