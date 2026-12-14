import { describe, it, expect } from 'vitest';
import { SPACES, DEFAULTS, engineParams } from '../../src/tuner/spaces';

const row = (name: string, type: 'float' | 'int', low: number, high: number, log: boolean) => ({ name, type, low, high, log });

describe('SPACES', () => {
  it('xgboost matches spec', () => {
    expect(SPACES.xgboost).toEqual([
      row('eta', 'float', 0.01, 0.3, true),
      row('max_depth', 'int', 3, 10, false),
      row('min_child_weight', 'float', 1, 20, true),
      row('subsample', 'float', 0.5, 1, false),
      row('colsample_bytree', 'float', 0.5, 1, false),
      row('lambda', 'float', 0.001, 10, true),
      row('alpha', 'float', 0.001, 10, true),
      row('gamma', 'float', 0, 5, false),
      row('max_bin', 'int', 63, 255, false),
    ]);
  });
  it('lightgbm matches spec', () => {
    expect(SPACES.lightgbm).toEqual([
      row('learning_rate', 'float', 0.01, 0.3, true),
      row('num_leaves', 'int', 8, 255, true),
      row('min_data_in_leaf', 'int', 5, 100, true),
      row('feature_fraction', 'float', 0.5, 1, false),
      row('bagging_fraction', 'float', 0.5, 1, false),
      row('lambda_l1', 'float', 0.001, 10, true),
      row('lambda_l2', 'float', 0.001, 10, true),
      row('max_bin', 'int', 63, 255, false),
    ]);
  });
  it('defaults', () => {
    expect(DEFAULTS.xgboost).toEqual({ eta: 0.3, max_depth: 6, min_child_weight: 1, subsample: 1, colsample_bytree: 1, lambda: 1, alpha: 0, gamma: 0, max_bin: 256 });
    expect(DEFAULTS.lightgbm).toEqual({ learning_rate: 0.1, num_leaves: 31, min_data_in_leaf: 20, feature_fraction: 1, bagging_fraction: 1, lambda_l1: 0, lambda_l2: 0, max_bin: 255 });
  });
});

describe('engineParams', () => {
  const xp = DEFAULTS.xgboost, lp = DEFAULTS.lightgbm;
  it('xgboost regression', () => {
    const o = engineParams('xgboost', 'regression', 0, xp, 42);
    expect(o).toMatchObject({ nthread: 1, tree_method: 'hist', verbosity: 0, objective: 'reg:squarederror', eval_metric: 'rmse', seed: 42, eta: 0.3, max_depth: 6 });
    expect('num_class' in o).toBe(false);
  });
  it('xgboost binary and multiclass', () => {
    expect(engineParams('xgboost', 'binary', 2, xp, 1)).toMatchObject({ objective: 'binary:logistic', eval_metric: 'logloss' });
    const m = engineParams('xgboost', 'multiclass', 4, xp, 1);
    expect(m).toMatchObject({ objective: 'multi:softprob', eval_metric: 'mlogloss', num_class: 4 });
  });
  it('lightgbm', () => {
    const o = engineParams('lightgbm', 'regression', 0, lp, 5);
    expect(o).toMatchObject({ num_threads: 1, deterministic: 'true', force_row_wise: 'true', verbosity: -1, feature_pre_filter: 'false', objective: 'regression', metric: 'rmse', bagging_freq: 1, seed: 5, num_leaves: 31 });
    expect('num_class' in o).toBe(false);
    expect(engineParams('lightgbm', 'binary', 2, lp, 5)).toMatchObject({ objective: 'binary', metric: 'binary_logloss' });
    expect(engineParams('lightgbm', 'multiclass', 3, lp, 5)).toMatchObject({ objective: 'multiclass', metric: 'multi_logloss', num_class: 3 });
  });
  it('emits ints as integers', () => {
    const o = engineParams('lightgbm', 'regression', 0, { ...lp, num_leaves: 30.6, min_data_in_leaf: 7.2 }, 1);
    expect(o.num_leaves).toBe(31);
    expect(o.min_data_in_leaf).toBe(7);
    expect(engineParams('xgboost', 'regression', 0, { ...xp, max_depth: 5.7 }, 1).max_depth).toBe(6);
  });
});

describe('LightGBM bins', () => {
  it('snaps to 63 or 255', async () => {
    const { snapBins, snapParams } = await import('../../src/tuner/spaces');
    expect([63, 100, 158, 159, 255].map(snapBins)).toEqual([63, 63, 63, 255, 255]);
    expect(snapParams('lightgbm', { max_bin: 70, num_leaves: 9 })).toEqual({ max_bin: 63, num_leaves: 9 });
    expect(snapParams('xgboost', { max_bin: 70 })).toEqual({ max_bin: 70 });
  });
});
