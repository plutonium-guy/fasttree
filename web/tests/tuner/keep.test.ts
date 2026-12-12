// How much of a forecast model's expected change is acted on.
import { describe, expect, it } from 'vitest';
import { keepShare } from '../../src/tuner/forecastFit';

describe('keepShare', () => {
  const truth = [4, -2, 6, -8, 10, -4];
  it('keeps all of a change that comes true', () => {
    expect(keepShare(truth, truth)).toBe(1);
  });
  it('holds back a model that swings twice too far', () => {
    expect(keepShare(truth, truth.map((v) => v * 2))).toBe(0.5);
  });
  it('repeats the last value when the model points the wrong way', () => {
    expect(keepShare(truth, truth.map((v) => -v))).toBe(0);
  });
  it('repeats the last value when the model expects nothing, or its gain is only noise', () => {
    expect(keepShare(truth, truth.map(() => 0))).toBe(0);
    expect(keepShare(truth, truth.map((v) => v * 0.004))).toBe(0);
  });
});
