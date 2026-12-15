// The page's side of the final check: rules, the comparison of groups, the sentences about
// where a number comes from, and the report.
import { describe, expect, it } from 'vitest';
import type { ColumnInfo, TaskDetection } from '../../src/data/detect';
import type { ModelFile } from '../../src/model/modelFile';
import { buildReport } from '../../src/ui/report';
import { MAX_TILES, tilesOf } from '../../src/ui/tiles';
import { canRule, checkedOnSentence, initialState, leaderboard, reduce, resultLabel, rulesChosen, sessionToSave, suspectKey, tooGood, tooGoodFinding, type AppState, type UiEvent } from '../../src/ui/state';
import type { Request, Response, TrainedResult } from '../../src/worker/protocol';

const col = (name: string, kind: ColumnInfo['kind']): ColumnInfo => ({ name, kind, reason: '', distinct: 3, missing: 0, canBeNumber: kind === 'numeric' });
const COLUMNS = [col('income', 'numeric'), col('debt', 'numeric'), col('region', 'categorical'), col('default', 'categorical')];
const binary: TaskDetection = { ok: true, task: 'binary', alternatives: [], classLabels: ['no', 'yes'] };

function run(state: AppState, ...events: (Response | UiEvent)[]): AppState {
  return events.reduce(reduce, state);
}
const sent = (s: AppState, type: Request['type']) => s.outbox.filter((r) => r.type === type);
const ready = (): AppState =>
  run(
    initialState,
    { type: 'csvChosen', file: new File(['x'], 'loans.csv') },
    { type: 'csvLoaded', headers: COLUMNS.map((c) => c.name), rows: 3000, columns: COLUMNS, warning: null, preview: [], reading: { decimalComma: [], dates: {} } },
    { type: 'targetChosen', target: 'default' },
    { type: 'taskDetected', detection: binary, warnings: [] },
  );

const check: TrainedResult['check'] = {
  kind: 'table',
  counts: [[420, 30], [50, 100]],
  cut: { pos: 150, neg: 450, tp: Array.from({ length: 99 }, (_, i) => 150 - i), fp: Array.from({ length: 99 }, (_, i) => Math.max(0, 300 - i * 6)) },
  card: { ks: 0.52, gini: 0.71, deciles: Array.from({ length: 10 }, (_, i) => ({ from: 0.9 - i * 0.09, to: 1 - i * 0.09, rows: 60, hits: Math.max(0, 45 - i * 6) })) },
  reliability: [{ stated: 0.1, rate: 0.12, rows: 400 }, { stated: 0.7, rate: 0.66, rows: 200 }],
};
const result = (engine: 'xgboost' | 'lightgbm', extra: Partial<TrainedResult> = {}): TrainedResult => ({
  engine,
  version: engine === 'xgboost' ? '3.4.2' : '4.7.0',
  scores: { tuning: 0.41, accuracy: 0.87, auc: 0.855 },
  trials: 12,
  importance: [{ name: 'income', gain: 60 }, { name: 'debt', gain: 40 }],
  params: engine === 'xgboost' ? { eta: 0.1 } : { learning_rate: 0.1 },
  rounds: 120,
  check,
  checkedOn: { kind: 'test', rows: 600 },
  ...extra,
});
const model = (engine: 'xgboost' | 'lightgbm', schema: Partial<ModelFile['schema']> = {}): ModelFile => ({
  format: 'fasttree-model',
  formatVersion: 1,
  engine,
  engineVersion: engine === 'xgboost' ? '3.4.2' : '4.7.0',
  schema: {
    target: 'default', task: 'binary', classLabels: ['no', 'yes'],
    features: [{ name: 'income', kind: 'numeric', typical: '55' }, { name: 'debt', kind: 'numeric', typical: '20' }],
    ...schema,
  } as ModelFile['schema'],
  params: {},
  rounds: 1,
  scores: { tuning: 0 },
  createdAt: '2026-12-11T10:00:00.000Z',
  nativeModel: '',
});
const mixed = result('lightgbm', { trials: 24, blend: { engine: 'xgboost', version: '3.4.2', weight: 0.6 } });
const trained = (first = mixed, schema: Partial<ModelFile['schema']> = {}): Response => ({
  type: 'trained',
  results: [first, result('lightgbm'), result('xgboost')],
  droppedRows: 0,
  models: [model('lightgbm', schema), model('lightgbm', schema), model('xgboost', schema)],
});
const done = (first = mixed, schema: Partial<ModelFile['schema']> = {}) => run(ready(), { type: 'trainPressed' }, trained(first, schema));

describe('rules', () => {
  it('are offered for numbers and two answers, sent for ticked number columns only, and saved', () => {
    let s = ready();
    expect(canRule(s)).toBe(true);
    s = run(s, { type: 'ruleChosen', name: 'income', rule: -1 }, { type: 'ruleChosen', name: 'debt', rule: 1 }, { type: 'ruleChosen', name: 'region', rule: 1 });
    expect(rulesChosen(s)).toEqual({ income: -1, debt: 1 }); // "region" is text
    expect(sessionToSave(s)?.rules).toEqual({ income: -1, debt: 1, region: 1 });
    s = run(s, { type: 'ruleChosen', name: 'debt', rule: 0 }, { type: 'featureToggled', name: 'income', checked: false });
    expect(rulesChosen(s)).toEqual({});
    s = run(s, { type: 'featureToggled', name: 'income', checked: true }, { type: 'trainPressed' });
    expect(sent(s, 'train')[0]).toMatchObject({ monotone: { income: -1 } });
    // Nothing changes while training runs.
    expect(run(s, { type: 'ruleChosen', name: 'income', rule: 1 }).rules).toEqual(s.rules);
  });

  it('are not sent when there are none', () => {
    const s = run(ready(), { type: 'trainPressed' });
    expect(sent(s, 'train')[0]).not.toHaveProperty('monotone');
  });
});

describe('after training', () => {
  it('names a mix by its parts and shares, and lists it first', () => {
    const s = done();
    expect(resultLabel(s.results[0]!)).toBe('a mix of LightGBM 4.7.0 (60%) and XGBoost 3.4.2 (40%)');
    expect(resultLabel(s.results[1]!)).toBe('LightGBM 4.7.0');
    const rows = leaderboard(s);
    expect(rows).toHaveLength(3);
    expect(rows[0]).toMatchObject({ best: true, index: 0 });
    expect(rows[0]!.engine).toMatch(/^Mix/);
  });

  it('says which rows the numbers come from', () => {
    expect(checkedOnSentence(done())).toMatch(/^Measured on 600 rows that were set aside before anything was tried/);
    expect(checkedOnSentence(done(result('lightgbm', { checkedOn: { kind: 'validation', rows: 150 } })))).toMatch(/too few rows to set a part aside.*a little optimistic/);
    expect(checkedOnSentence(ready())).toBeNull();
  });

  it('warns when a nearly perfect result rests on one column', () => {
    expect(tooGood(done())).toBeNull();
    const leak = result('lightgbm', { scores: { tuning: 0.01, accuracy: 0.999, auc: 0.9995 }, importance: [{ name: 'days overdue', gain: 95 }, { name: 'income', gain: 5 }] });
    expect(tooGood(done(leak))).toBe('days overdue');
    // Perfect but spread over several columns: an easy problem, not a leak.
    expect(tooGood(done({ ...leak, importance: [{ name: 'a', gain: 50 }, { name: 'b', gain: 50 }] }))).toBeNull();
    // Closing the box is remembered for this result; training again without the column starts a run.
    let s = done(leak);
    expect(s.suspectDismissed).toBeNull();
    s = run(s, { type: 'suspectDismissed' });
    expect(s.suspectDismissed).toBe(suspectKey(s, tooGoodFinding(s)!));
    s = run(done(leak), { type: 'featureToggled', name: 'days overdue', checked: false }, { type: 'trainPressed' });
    expect(sent(s, 'train')[0]).toBeDefined();
  });

  it('compares groups once at a time, keeps only the latest answer, and forgets it when the cut-off moves', () => {
    let s = done();
    expect(s.groups.ready).toBe(true);
    s = run(s, { type: 'groupsAsked', column: 'nowhere' });
    expect(s.outbox).toEqual([]);
    s = run(s, { type: 'groupsAsked', column: 'region' });
    expect(sent(s, 'compare')).toEqual([{ type: 'compare', column: 'region', modelIndex: 0, id: s.groups.asked }]);
    expect(s.groups.waiting).toBe(true);
    const summary = { column: 'region', task: 'binary' as const, rows: 600, unlisted: 0, second: 'yes', groups: [{ group: 'north', rows: 300, given: 0.2, caught: 0.6, falseAlarms: 0.05, right: 0.9 }] };
    const stale = run(s, { type: 'compared', id: s.groups.asked - 1, summary });
    expect(stale.groups.summary).toBeNull();
    s = run(s, { type: 'compared', id: s.groups.asked, summary });
    expect(s.groups).toMatchObject({ waiting: false, summary });
    s = run(s, { type: 'cutoffChosen', value: 0.3 });
    expect(s.groups).toMatchObject({ summary: null, column: null });
    // Without rows set aside there is nothing to compare on.
    expect(done(result('lightgbm', { checkedOn: { kind: 'validation', rows: 150 } })).groups.ready).toBe(false);
  });
});

describe('the report', () => {
  it('is one self-contained page with the numbers, where they come from, and the limits', () => {
    const s = done(mixed, { calibration: { a: 0.9, b: -0.1 }, monotone: { income: -1 }, balanced: true, threshold: 0.2 });
    const html = buildReport(s);
    expect(html.startsWith('<!DOCTYPE html>')).toBe(true);
    expect(html).toContain('<title>Model report: default</title>');
    // Nothing is fetched: no scripts, no links, no images.
    expect(html).not.toMatch(/<script|<link|<img|https?:\/\//);
    expect(html).toContain('a mix of LightGBM 4.7.0 (60%) and XGBoost 3.4.2 (40%)');
    expect(html).toContain('600 rows set aside before the search');
    expect(html).toContain('24 settings were tried');
    expect(html).toMatch(/<th>Gini<\/th><td>71%<\/td>/);
    expect(html).toMatch(/<th>KS<\/th><td>52%<\/td>/);
    expect(html).toContain('income (higher never raises the answer)');
    expect(html).toContain('Rare answers were weighted up');
    expect(html).toContain('Its chances were corrected');
    expect(html).toContain('from a chance of 20% on');
    expect(html).toContain('60% of the mix');
    expect(html).toContain('40% of the mix');
    expect(html).toContain('It finds patterns, not causes');
    expect(html).not.toContain('Groups by');
    const withGroups = run(s, { type: 'groupsAsked', column: 'region' });
    const summary = { column: 'region', task: 'binary' as const, rows: 600, unlisted: 0, second: 'yes', groups: [{ group: 'north <b>', rows: 300, given: 0.2, caught: null, falseAlarms: 0.05, right: 0.9 }] };
    const g = buildReport(run(withGroups, { type: 'compared', id: withGroups.groups.asked, summary }));
    expect(g).toContain('Groups by “region”');
    expect(g).toContain('north &lt;b&gt;'); // what the file says is text, never markup
    expect(buildReport(ready())).toBe('');
  });
});

describe('the figures at the top of a finished model', () => {
  const by = (s: AppState) => Object.fromEntries(tilesOf(s).map((t) => [t.key, t]));

  it('two answers: how often right at the cut-off in use, what is found, false alarms, and the order', () => {
    const t = by(done());
    // At 50%: 101 of 150 caught, 6 false alarms.
    expect(t.right).toMatchObject({ label: 'Right', value: '90.8%' });
    expect(t.found).toMatchObject({ label: '“yes” found', value: '67%', note: '101 of 150' });
    expect(t.alarms).toMatchObject({ value: '6%', note: 'of the 107 times it says “yes”' });
    expect(t.auc!.value).toBe('0.855');
    expect(t.ks!.value).toBe('52%');
    expect(t.rows).toMatchObject({ value: '600', note: 'rows set aside before anything was tried' });
    expect(tilesOf(done())).toHaveLength(MAX_TILES);
    expect(tilesOf(done())[0]!.key).toBe('right');
    // A cut-off chosen by hand moves the first three.
    const low = by(run(done(), { type: 'cutoffChosen', value: 0.2 }));
    expect(low.found!.note).toBe('131 of 150');
    expect(low.right!.value).not.toBe('90.8%');
  });

  it('says where the rows came from, and shows a number by its miss', () => {
    expect(by(done(result('lightgbm', { checkedOn: { kind: 'test', rows: 600, latest: { column: 'granted', from: '2022-11-19' } } }))).rows!.note).toBe('latest rows, from 2022-11-19');
    expect(by(done(result('lightgbm', { checkedOn: { kind: 'validation', rows: 150 } }))).rows!.note).toBe('rows the settings were chosen on');
    const number = done(
      result('xgboost', { scores: { tuning: 3, mae: 2.5, r2: 0.912 }, check: { kind: 'points', actual: [1], predicted: [1], total: 1 } as TrainedResult['check'] }),
      { task: 'regression', classLabels: [] },
    );
    const t = tilesOf(number);
    expect(t.map((x) => x.key)).toEqual(['miss', 'r2', 'rows', 'attempts']);
    expect(t[0]).toMatchObject({ value: '2.5', note: 'in the units of “default”' });
    expect(t[3]).toMatchObject({ value: '36', note: 'best: XGBoost' });
    expect(tilesOf(ready())).toEqual([]);
  });
});
