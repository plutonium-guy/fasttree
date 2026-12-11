import { describe, expect, it } from 'vitest';
import type { Table } from '../../src/data/csv';
import { DataError, buildSchema, encodeFeatures, encodeTraining, takeRows } from '../../src/data/encode';

function table(cols: Record<string, string[]>): Table {
  const headers = Object.keys(cols);
  const columns = headers.map((h) => cols[h]!);
  return { headers, columns, rows: columns[0]!.length };
}
const feats = [
  { name: 'n', kind: 'numeric' as const },
  { name: 'c', kind: 'categorical' as const },
];

describe('buildSchema', () => {
  const t = table({ n: ['1', '2', '3', '4'], c: [' b', 'a', '', 'b'], y: ['no', 'yes', 'no', 'yes'] });
  it('fills categories and class labels', () => {
    const s = buildSchema(t, 'y', 'binary', feats);
    expect(s.classLabels).toEqual(['no', 'yes']);
    expect(s.features[0]).toMatchObject({ name: 'n', kind: 'numeric' });
    expect(typeof s.features[0]!.typical).toBe('string');
    expect(s.features[1]!.categories).toEqual(['a', 'b']);
  });
  it('numeric target labels ordered numerically, "1" and "1.0" one class', () => {
    const t2 = table({ n: ['1', '2', '3', '4'], y: ['10', '2', '2.0', '10'] });
    expect(buildSchema(t2, 'y', 'binary', [feats[0]!]).classLabels).toEqual(['2', '10']);
  });
  it('regression has empty classLabels', () => {
    expect(buildSchema(t, 'n', 'regression', [feats[1]!]).classLabels).toEqual([]);
  });
  it('throws DataError on bad inputs', () => {
    expect(() => buildSchema(t, 'zz', 'binary', feats)).toThrow(DataError);
    expect(() => buildSchema(t, 'y', 'binary', [{ name: 'q', kind: 'numeric' }])).toThrow(DataError);
    expect(() => buildSchema(t, 'y', 'binary', [{ name: 'y', kind: 'categorical' }])).toThrow(DataError);
    expect(() => buildSchema(t, 'y', 'binary', [])).toThrow(DataError);
  });
});

describe('encodeTraining', () => {
  it('encodes classification, row-major, missing -> NaN, drops bad targets', () => {
    const t = table({
      n: ['1', 'x', '3', '4', '5'],
      c: ['b', 'a', '', 'b', 'a'],
      y: ['yes', 'no', 'maybe', '', 'no'],
    });
    const s = buildSchema(t, 'y', 'binary', feats);
    const e = encodeTraining(t, s);
    // labels: maybe,no,yes ; rows 3 (missing) dropped; "maybe" is a valid class here
    expect(s.classLabels).toEqual(['maybe', 'no', 'yes']);
    expect(e.rows).toBe(4);
    expect(e.cols).toBe(2);
    expect(e.droppedRows).toBe(1);
    expect(e.catIdx).toEqual([1]);
    expect(Array.from(e.y)).toEqual([2, 1, 0, 1]);
    expect(e.x[0]).toBe(1);
    expect(e.x[1]).toBe(1); // b
    expect(Number.isNaN(e.x[2])).toBe(true); // 'x'
    expect(e.x[3]).toBe(0); // a
    expect(Number.isNaN(e.x[5])).toBe(true); // missing cat
  });
  it('regression parses y and drops non-finite', () => {
    const t = table({ n: ['1', '2', '3'], c: ['a', 'b', 'a'], y: ['1.5', 'abc', '-2'] });
    const s = buildSchema(t, 'y', 'regression', feats);
    const e = encodeTraining(t, s);
    expect(Array.from(e.y)).toEqual([1.5, -2]);
    expect(e.droppedRows).toBe(1);
  });
  it('numeric target matches by numeric value', () => {
    const t = table({ n: ['1', '2', '3'], y: ['1', '2.0', '2'] });
    const s = buildSchema(t, 'y', 'binary', [feats[0]!]);
    expect(s.classLabels).toEqual(['1', '2.0']);
    expect(Array.from(encodeTraining(t, s).y)).toEqual([0, 1, 1]);
  });
});

describe('encodeFeatures', () => {
  const train = table({ n: ['1', '2', '3'], c: ['a', 'b', 'a'], y: ['0', '1', '0'] });
  const s = buildSchema(train, 'y', 'binary', feats);
  it('matches by name, ignores extras, counts unseen and unparsed', () => {
    const t = table({ extra: ['q', 'q', 'q'], c: ['b', 'zzz', ''], n: ['7', 'oops', ''] });
    const r = encodeFeatures(t, s);
    expect(r.rows).toBe(3);
    expect(r.cols).toBe(2);
    expect(r.catIdx).toEqual([1]);
    expect(r.x[0]).toBe(7);
    expect(r.x[1]).toBe(1);
    expect(Number.isNaN(r.x[3])).toBe(true);
    expect(r.unseenCategories).toBe(1);
    expect(r.unparsedNumbers).toBe(1);
  });
  it('throws naming a missing column', () => {
    expect(() => encodeFeatures(table({ n: ['1'] }), s)).toThrow(/"c"|\bc\b/);
    expect(() => encodeFeatures(table({ n: ['1'] }), s)).toThrow(DataError);
  });
});

describe('takeRows', () => {
  it('copies selected rows', () => {
    const e = { x: new Float32Array([1, 2, 3, 4, 5, 6]), y: new Float32Array([7, 8, 9]), rows: 3, cols: 2, catIdx: [], droppedRows: 0 };
    const r = takeRows(e, new Int32Array([2, 0]));
    expect(Array.from(r.x)).toEqual([5, 6, 1, 2]);
    expect(Array.from(r.y)).toEqual([9, 7]);
    expect(r.rows).toBe(2);
  });
});
