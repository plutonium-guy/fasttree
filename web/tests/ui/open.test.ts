// Suggestions, the verdict, undo, trainings kept, and how long numbers are shown.
import { describe, expect, it } from 'vitest';
import { loadEngine } from '../../src/engine/engine';
import type { Response } from '../../src/worker/protocol';
import { Handlers } from '../../src/worker/handlers';
import { goals, pipeline, verdict } from '../../src/ui/goals';
import { EXAMPLES } from '../../src/ui/sample';
import { initialState, reduce, undoLabel, type AppState } from '../../src/ui/state';
import { tidyCell, yesOf } from '../../src/ui/tidy';

async function opened(text: string): Promise<AppState> {
  const h = new Handlers({ loadEngine: () => loadEngine({ quiet: true }), now: () => 0, yieldToEvents: async () => {} });
  const out: Response[] = [];
  await h.handle({ type: 'loadCsv', file: new File([text], 'x.csv') }, (r) => out.push(r));
  return reduce({ ...initialState, busy: 'csv' }, out.at(-1)!);
}

describe('goals', () => {
  it('suggests something fitting for each example', async () => {
    const ids: string[][] = [];
    for (const x of EXAMPLES) ids.push(goals(await opened(await x.file().text())).map((g) => `${g.id}:${g.choice.target}`));
    expect(ids[0]).toContain('number:price');
    expect(ids[1]![0]).toBe('class:flower');
    expect(ids[2]!.slice(0, 2)).toEqual(['forecast:sales', 'direction:sales']);
  });

  it('one click sets the target, and undo takes it back', async () => {
    const s = await opened(await EXAMPLES[2]!.file().text());
    const g = goals(s)[0]!;
    expect(g.label).toBe('Forecast sales for the next week');
    const next = reduce(s, { type: 'goalChosen', goal: g.choice });
    expect(next).toMatchObject({ target: 'sales', forecast: { on: true, horizon: 7, date: 'date' } });
    expect(next.outbox).toEqual([{ type: 'detectTask', target: 'sales' }]);
    expect(undoLabel(next)).toBe('the suggestion');
    expect(reduce(next, { type: 'undo' })).toMatchObject({ target: null, forecast: { on: false } });
  });
});

describe('undo', () => {
  it('takes back one change at a time, and typing counts as one', async () => {
    let s = await opened('a,b,c\n1.5,x,2\n2.5,y,3\n');
    s = reduce(s, { type: 'featureToggled', name: 'a', checked: false });
    for (const depth of [1, 12]) s = reduce(s, { type: 'handChanged', change: { depth } });
    s = reduce(s, { type: 'undo' });
    expect(s.hand.depth).toBe(6);
    expect(s.checked.a).toBe(false);
    s = reduce(s, { type: 'undo' });
    expect(s.checked.a).toBe(true);
    expect(undoLabel(s)).toBeNull();
  });

  it('reads the file again when the rows or columns were changed', async () => {
    let s = await opened('a,b\n1.5,x\n2.5,y\n');
    s = { ...s, current: new File(['a'], 'a.csv'), source: new File(['a'], 'a.csv') };
    const plain = s;
    s = reduce(s, { type: 'recipeChanged', recipe: { ...s.recipe, dedupe: true } });
    expect(s.outbox[0]).toMatchObject({ type: 'loadCsv', recipe: { dedupe: true } });
    s = reduce({ ...s, busy: null }, { type: 'undo' });
    expect(s.recipe).toBe(plain.recipe);
    expect(s.outbox[0]).toMatchObject({ type: 'loadCsv' });
    expect(s.outbox[0]).not.toHaveProperty('recipe');
  });
});

it('the top line says what will happen', async () => {
  const s = await opened(await EXAMPLES[0]!.file().text());
  expect(pipeline(s).map((p) => p.text)).toEqual(['500 rows', '6 columns', 'choose what to predict', 'XGBoost + LightGBM', 'search 2 min', 'check on 20%']);
  expect(verdict(s)).toBeNull();
  expect(initialState.runs).toEqual([]);
});

it('tells which of two answers means yes, only when they read as yes and no', () => {
  expect(yesOf('yes', 'no')).toBe('yes');
  expect(yesOf('True', 'False')).toBe('True');
  expect(yesOf('0', '1')).toBe('1');
  expect(yesOf('no', undefined)).toBeNull();
  expect(yesOf('Y', undefined)).toBe('Y');
  expect(yesOf('cat', 'dog')).toBeNull();
  expect(yesOf('yes', 'maybe')).toBeNull();
});

it('shortens long numbers and leaves the rest alone', () => {
  expect(tidyCell('138473620397.52')).toBe('138.5B');
  expect(tidyCell('0.00000671138', true)).toBe('<0.1%');
  expect(tidyCell('0.99999', true)).toBe('>99.9%');
  expect(tidyCell('0.70912', true)).toBe('70.9%');
  expect(tidyCell('64291.072345')).toBe('64291.07');
  expect(tidyCell('5.10')).toBe('5.10');
  expect(tidyCell('2024-04-25')).toBe('2024-04-25');
  expect(tidyCell('30,5')).toBe('30,5');
});
