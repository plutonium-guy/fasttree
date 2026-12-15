import { describe, expect, it } from 'vitest';
import { parseCsv } from '../../src/data/csv';
import { buildSchema } from '../../src/data/encode';
import { applyRecipe, NO_RECIPE } from '../../src/data/recipe';
import { SURPRISE_COLUMNS, SURPRISE_ROWS, surprisesOf, worstRows } from '../../src/tuner/surprises';

describe('worstRows', () => {
  it('numbers: the largest misses first, either way, and never an exact answer', () => {
    const y = [10, 20, 30, 40, 50];
    const pred = [11, 5, 30, 41, 80];
    expect(worstRows('regression', y, pred, 1)).toEqual([4, 1, 0, 3]);
  });

  it('two answers: only wrong answers, the lowest chance given to the true one first', () => {
    // Chances of the second answer.
    const y = [1, 0, 1, 0, 1, 0];
    const pred = [0.9, 0.95, 0.05, 0.2, 0.4, 0.6];
    // Wrong: row 1 (true 0, 5% for it), row 2 (true 1, 5%), row 4 (40%), row 5 (true 0, 40%). Ties by row.
    const out = worstRows('binary', y, pred, 1);
    expect(out.slice(0, 2).sort()).toEqual([1, 2]);
    expect(out.slice(2).sort()).toEqual([4, 5]);
    expect(out).not.toContain(0);
    expect(out).not.toContain(3);
  });

  it('two answers: a cut-off other than 50% decides what was answered', () => {
    // At 30%, 0.4 is the second answer: right for row 0, wrong for row 1.
    expect(worstRows('binary', [1, 0], [0.4, 0.4], 1, 0.3)).toEqual([1]);
    expect(worstRows('binary', [1, 0], [0.4, 0.4], 1, 0.5)).toEqual([0]);
  });

  it('several categories: wrong picks by the chance given to the true category', () => {
    const k = 3;
    const y = [0, 1, 2, 0];
    const pred = [
      0.7, 0.2, 0.1, // right
      0.6, 0.3, 0.1, // wrong, 30% for the truth
      0.5, 0.45, 0.05, // wrong, 5%
      0.4, 0.5, 0.1, // wrong, 40%
    ];
    expect(worstRows('multiclass', y, pred, k)).toEqual([2, 1, 3]);
  });

  it('keeps at most the number asked for', () => {
    const y = Array.from({ length: 50 }, (_, i) => i);
    const pred = y.map((v) => v + 1 + v / 100);
    expect(worstRows('regression', y, pred, 1)).toHaveLength(SURPRISE_ROWS);
    expect(worstRows('regression', y, pred, 1)[0]).toBe(49);
  });
});

describe('surprisesOf', () => {
  const csv = ['size,colour,note,price', '10,red,a,100', '20,blue,b,200', '10,red,a,100', '30,green,c,300', '40,red,d,400'].join('\n');

  it('names rows as a spreadsheet does, after copies were left out, with the cells of the columns used', async () => {
    const t = await parseCsv(csv);
    applyRecipe(t, { ...NO_RECIPE, dedupe: true });
    expect(t.rows).toBe(4);
    const schema = buildSchema(t, 'price', 'regression', [{ name: 'size', kind: 'numeric' }, { name: 'colour', kind: 'categorical' }]);
    // Table rows: 0 = file row 2, 1 = file row 3, 2 = file row 5 (row 4 was a copy), 3 = file row 6.
    const source = [0, 1, 2, 3];
    const y = [100, 200, 300, 400];
    const pred = [101, 200, 250, 390];
    const out = surprisesOf(t, schema, source, y, pred, 1, [1, 3])!;
    expect(out.columns).toEqual(['colour', 'size']);
    expect(out.rows.map((r) => r.row)).toEqual([5, 6, 2]);
    expect(out.rows[0]).toEqual({ row: 5, actual: '300', answer: '250', cells: ['green', '30'] });
  });

  it('follows the rows a filter kept', async () => {
    const t = await parseCsv(csv);
    // As if this were a filtered copy holding the file's data rows 3 to 7.
    t.fileRow = Int32Array.from([3, 4, 5, 6, 7]);
    applyRecipe(t, NO_RECIPE);
    const schema = buildSchema(t, 'price', 'regression', [{ name: 'size', kind: 'numeric' }]);
    const out = surprisesOf(t, schema, [4], [400], [10], 1, [1])!;
    expect(out.rows[0]!.row).toBe(9);
  });

  it('two answers: the answer given and how sure it was', async () => {
    const t = await parseCsv(['x,ok', '1,no', '2,yes', '3,no', '4,yes'].join('\n'));
    const schema = buildSchema(t, 'ok', 'binary', [{ name: 'x', kind: 'numeric' }]);
    const yes = schema.classLabels.indexOf('yes');
    const y = [0, 1, 2, 3].map((r) => (['no', 'yes', 'no', 'yes'][r] === 'yes' ? yes : 1 - yes));
    // A chance of the second label: 90% for every row.
    const out = surprisesOf(t, schema, [0, 1, 2, 3], y, [0.9, 0.9, 0.9, 0.9], 1, [1])!;
    expect(out.rows).toHaveLength(2);
    for (const r of out.rows) {
      expect(r.answer).toBe(schema.classLabels[1]);
      expect(r.actual).not.toBe(r.answer);
      expect(r.sure).toBeCloseTo(0.9);
    }
  });

  it('nothing when every answer was right, and at most a few columns', async () => {
    const names = Array.from({ length: SURPRISE_COLUMNS + 4 }, (_, i) => `c${i}`);
    const t = await parseCsv([[...names, 'y'].join(','), [...names.map(() => '1'), '5'].join(','), [...names.map(() => '2'), '6'].join(',')].join('\n'));
    const schema = buildSchema(t, 'y', 'regression', names.map((name) => ({ name, kind: 'numeric' as const })));
    expect(surprisesOf(t, schema, [0, 1], [5, 6], [5, 6], 1, names.map(() => 1))).toBeNull();
    const out = surprisesOf(t, schema, [0, 1], [5, 6], [9, 6], 1, names.map((_, i) => i))!;
    expect(out.columns).toHaveLength(SURPRISE_COLUMNS);
    expect(out.columns[0]).toBe(names.at(-1));
  });
});
