// What the page says about its own decision, the ways it offers instead, and the plan for training.
import { describe, expect, it } from 'vitest';
import { detectTask, type ColumnInfo } from '../../src/data/detect';
import { factsSentence, kindChoices, trainingPlan } from '../../src/ui/plan';
import { canTrain, forecastChoice, initialState, reduce, type AppState, type UiEvent } from '../../src/ui/state';
import type { Request, Response } from '../../src/worker/protocol';

const col = (name: string, kind: ColumnInfo['kind']): ColumnInfo => ({ name, kind, reason: '', distinct: 3, missing: 0, canBeNumber: kind === 'numeric' });
const run = (state: AppState, ...events: (Response | UiEvent)[]): AppState => events.reduce(reduce, state);
const COLUMNS = [col('day', 'skip'), col('size', 'numeric'), col('city', 'categorical'), col('y', 'numeric')];

function on(cells: string[], rows = cells.length, dates: Record<string, 'ymd'> = { day: 'ymd' }): AppState {
  return run(
    initialState,
    { type: 'csvChosen', file: new File(['x'], 'data.csv') },
    { type: 'csvLoaded', headers: COLUMNS.map((c) => c.name), rows, columns: COLUMNS, warning: null, preview: [], reading: { decimalComma: [], dates } },
    { type: 'targetChosen', target: 'y' },
    { type: 'taskDetected', detection: detectTask(cells), warnings: [] },
  );
}
const by = (s: AppState) => Object.fromEntries(kindChoices(s).map((k) => [k.kind, k]));
const grades = Array.from({ length: 300 }, (_, i) => String(1 + (i % 5)));
const amounts = Array.from({ length: 300 }, (_, i) => (i * 1.37).toFixed(2));
const ages = Array.from({ length: 300 }, (_, i) => String(18 + (i % 30)));

describe('what the page saw', () => {
  it('says what it counted and which rule applied', () => {
    const s = on([...grades, '', '']);
    expect(factsSentence(s)).toBe('“y” has 300 filled cells and 2 empty, all whole numbers, with 5 different values.');
    expect(s.detection).toMatchObject({ ok: true, task: 'multiclass', facts: { rule: expect.stringContaining('10 or fewer different values') } });
    expect(factsSentence(on(['yes', 'no', 'yes', 'no']))).toBe('“y” has 4 filled cells, all text, with 2 different values.');
    expect(factsSentence(on(amounts))).toContain('all numbers, some with decimals, with 300 different values');
  });

  it('a number with up to 50 different values may be taken as categories instead', () => {
    expect(detectTask(ages)).toMatchObject({ task: 'regression', alternatives: ['multiclass'] });
    expect(detectTask(ages)).toMatchObject({ classLabels: expect.arrayContaining(['18', '47']) });
    expect(detectTask(amounts)).toMatchObject({ task: 'regression', alternatives: [], classLabels: [] });
    expect(detectTask(['0.5', '1.5', '0.5', '1.5'])).toMatchObject({ task: 'regression', alternatives: ['binary'] });
  });
});

describe('every way to predict the column', () => {
  it('marks the page’s pick, what is chosen, and why the others cannot be', () => {
    const k = by(on(grades));
    expect(k.multiclass).toMatchObject({ chosen: true, suggested: true, possible: true, why: null });
    expect(k.regression).toMatchObject({ chosen: false, possible: true });
    expect(k.binary).toMatchObject({ possible: false, why: 'The column has 5 different values, not two.' });
    expect(k.multilabel!.why).toMatch(/No cells list several values/);
    expect(k.forecast).toMatchObject({ possible: true, chosen: false });

    const text = by(on(['red', 'green', 'blue', 'red', 'green', 'blue']));
    expect(text.regression!.why).toBe('The column holds text, and an amount cannot be made of text.');
    expect(text.forecast!.why).toBe('Only a number can be forecast.');
    expect(by(on(amounts, 300, {})).forecast!.why).toBe('The file has no column that reads as a date.');
    expect(by(on(amounts)).multiclass!.why).toMatch(/300 different values: too many to be categories/);
  });

  it('choosing a way switches the kind of model, and forecasting on and off with it', () => {
    let s = on(grades);
    s = run(s, { type: 'wayChosen', way: 'forecast' });
    expect(s.task).toBe('regression');
    expect(forecastChoice(s)).toMatchObject({ date: 'day' });
    expect(by(s).forecast!.chosen).toBe(true);
    expect(by(s).regression!.chosen).toBe(false);
    s = run(s, { type: 'wayChosen', way: 'regression' });
    expect(forecastChoice(s)).toBeNull();
    expect(by(s).regression!.chosen).toBe(true);
    s = run(s, { type: 'wayChosen', way: 'multiclass' });
    expect(s.task).toBe('multiclass');
    // What is not possible is refused.
    expect(run(s, { type: 'wayChosen', way: 'binary' })).toBe(s);
    expect(run(on(amounts, 300, {}), { type: 'wayChosen', way: 'forecast' }).forecast.on).toBe(false);
    // A number with few enough values can be made categories, and trains as such.
    s = run(on(ages), { type: 'wayChosen', way: 'multiclass' });
    expect(canTrain(s)).toBe(true);
    s = run(s, { type: 'trainPressed' });
    expect((s.outbox.find((r) => r.type === 'train') as Extract<Request, { type: 'train' }>).task).toBe('multiclass');
  });
});

describe('what training will do', () => {
  const titles = (s: AppState) => trainingPlan(s).map((p) => p.title);
  const text = (s: AppState) => trainingPlan(s).map((p) => p.text).join(' ');

  it('follows the choices on screen', () => {
    const s = on(['yes', 'no'].flatMap((v) => Array(150).fill(v) as string[]), 3000);
    expect(titles(s)).toEqual(['Set rows aside', 'Prepare the columns', 'Search for good settings', 'Check and finish']);
    expect(text(s)).toContain('Of the 3,000 rows, about 600 (a fifth, picked at random with each answer in its share)');
    expect(text(s)).toContain('1 number column is used as it is');
    expect(text(s)).toContain('1 category column is turned into codes');
    expect(text(s)).toContain('take turns for 2 minutes');
    expect(text(s)).toContain('one fifth');
    expect(text(s)).toContain('log loss');
    expect(text(s)).toContain('“70%” means right about 7 times in 10');
    const quick = run(s, { type: 'effortChosen', effort: 'quick' }, { type: 'balanceToggled', checked: true }, { type: 'ruleChosen', name: 'size', rule: 1 });
    expect(text(quick)).toContain('take turns for 30 seconds');
    expect(text(quick)).toContain('Rare answers are weighted up');
    expect(text(quick)).toContain('a higher “size” may never lower the answer');
  });

  it('says so when there are too few rows to set any aside', () => {
    const s = on(amounts.slice(0, 150), 150);
    expect(text(s)).toContain('With 150 rows there are too few to set a part aside (it takes 200)');
    expect(text(s)).toContain('each fifth in turn');
    expect(text(s)).not.toContain('scored once on the rows set aside');
  });

  it('describes a forecast as a forecast', () => {
    const s = run(on(amounts), { type: 'wayChosen', way: 'forecast' });
    expect(titles(s)).toEqual(['Build rows from the history', 'Hold back the latest dates', 'Search for good settings', 'Check and finish']);
    expect(text(s)).toContain('what was known 7 steps earlier');
    expect(text(s)).toContain('compared with simply repeating the earlier value');
  });

  it('is empty until a column is chosen', () => {
    expect(trainingPlan(initialState)).toEqual([]);
    expect(kindChoices(initialState)).toEqual([]);
  });
});
