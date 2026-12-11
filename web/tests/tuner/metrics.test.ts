import { describe, it, expect } from 'vitest';
import { computeScores } from '../../src/tuner/metrics';

describe('computeScores', () => {
  it('regression: MAE and R² on 4 points', () => {
    // errors 0.5, 0, 1, 1 -> MAE 0.625; SSres 2.25, SStot 5 -> R² 0.55
    const s = computeScores('regression', Float32Array.from([1, 2, 3, 4]), Float64Array.from([1.5, 2, 2, 5]), 1);
    expect(s.mae).toBeCloseTo(0.625, 12);
    expect(s.r2).toBeCloseTo(0.55, 12);
    expect(s.accuracy).toBeUndefined();
    expect(s.auc).toBeUndefined();
  });

  it('regression: constant target gives R² 1 when perfect and 0 otherwise', () => {
    expect(computeScores('regression', Float32Array.from([2, 2]), Float64Array.from([2, 2]), 1).r2).toBe(1);
    expect(computeScores('regression', Float32Array.from([2, 2]), Float64Array.from([2, 3]), 1).r2).toBe(0);
  });

  it('binary: accuracy at 0.5 and rank AUC with a tie', () => {
    const y = Float32Array.from([0, 0, 1, 1, 0, 1]);
    const p = Float64Array.from([0.1, 0.4, 0.35, 0.8, 0.5, 0.5]);
    // classes 0,0,0,1,1,1 -> correct 4/6. AUC pairs: 0.35 beats 1; 0.8 beats 3; 0.5 beats 2 + tie 0.5 -> 6.5/9
    const s = computeScores('binary', y, p, 1);
    expect(s.accuracy).toBeCloseTo(4 / 6, 12);
    expect(s.auc).toBeCloseTo(6.5 / 9, 12);
    expect(s.mae).toBeUndefined();
  });

  it('binary: AUC omitted when only one class is present', () => {
    const s = computeScores('binary', Float32Array.from([1, 1]), Float64Array.from([0.7, 0.2]), 1);
    expect(s.accuracy).toBe(0.5);
    expect(s.auc).toBeUndefined();
  });

  it('multiclass: accuracy by arg-max over numOutputs columns', () => {
    const y = Float32Array.from([0, 1, 2, 1]);
    const p = Float64Array.from([0.7, 0.2, 0.1, 0.1, 0.3, 0.6, 0.2, 0.2, 0.6, 0.3, 0.4, 0.3]);
    const s = computeScores('multiclass', y, p, 3);
    expect(s.accuracy).toBeCloseTo(0.75, 12);
    expect(s.auc).toBeUndefined();
  });
});

describe('cut-off curve and label tables', () => {
  it('counts what every cut-off would have given', async () => {
    const { holdoutCheck, tableAt } = await import('../../src/tuner/metrics');
    const y = Float32Array.from([0, 0, 0, 1, 1, 1]);
    const pred = Float64Array.from([0.05, 0.3, 0.7, 0.2, 0.6, 0.95]);
    const check = holdoutCheck('binary', [{ y, pred }], 1);
    if (check.kind !== 'table' || !check.cut) throw new Error('kind');
    expect(check.cut).toMatchObject({ pos: 3, neg: 3 });
    expect(tableAt(check.cut, 0.5)).toEqual([[2, 1], [1, 2]]);
    expect(tableAt(check.cut, 0.5)).toEqual(check.counts);
    expect(tableAt(check.cut, 0.1)).toEqual([[1, 2], [0, 3]]);
    expect(tableAt(check.cut, 0.9)).toEqual([[3, 0], [2, 1]]);
    // A chance exactly on the cut-off counts as the second answer.
    expect(tableAt(check.cut, 0.3)).toEqual([[1, 2], [1, 2]]);
    expect(tableAt(check.cut, 0.31)).toEqual([[2, 1], [1, 2]]);
  });

  it('keeps one table per label', async () => {
    const { holdoutCheck } = await import('../../src/tuner/metrics');
    const check = holdoutCheck('multilabel', [
      { y: Float32Array.from([1, 0]), pred: Float64Array.from([0.9, 0.8]), label: 0 },
      { y: Float32Array.from([1, 0]), pred: Float64Array.from([0.2, 0.1]), label: 1 },
      { y: Float32Array.from([1]), pred: Float64Array.from([0.7]), label: 0 },
    ], 2);
    expect(check).toEqual({ kind: 'labels', tables: [[[0, 1], [0, 2]], [[1, 0], [1, 0]]] });
  });
});
