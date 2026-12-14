import type { EngineName, Task } from '../types';
import { DEFAULTS, type Params } from './spaces';

export type SizeBucket = 'small' | 'medium' | 'large';

/** Few rows want shallow, strongly regularised trees; many rows can use bigger ones. */
export function sizeBucket(rows: number): SizeBucket {
  return rows < 5_000 ? 'small' : rows < 50_000 ? 'medium' : 'large';
}

type Kind = 'regression' | 'classification';
const kindOf = (task: Task): Kind => (task === 'regression' ? 'regression' : 'classification');

/** Settings that tend to do well, in the engine's own words. Tried right after the defaults. */
const WARM: Record<EngineName, Record<Kind, Record<SizeBucket, Params>>> = {
  xgboost: {
    regression: {
      small: { eta: 0.05, max_depth: 4, min_child_weight: 3, subsample: 0.8, colsample_bytree: 0.8, lambda: 3, alpha: 0.1, gamma: 0, max_bin: 127 },
      medium: { eta: 0.05, max_depth: 6, min_child_weight: 3, subsample: 0.8, colsample_bytree: 0.8, lambda: 1, alpha: 0.01, gamma: 0, max_bin: 255 },
      large: { eta: 0.08, max_depth: 8, min_child_weight: 5, subsample: 0.8, colsample_bytree: 0.7, lambda: 1, alpha: 0.01, gamma: 0, max_bin: 127 },
    },
    classification: {
      small: { eta: 0.05, max_depth: 3, min_child_weight: 2, subsample: 0.8, colsample_bytree: 0.8, lambda: 3, alpha: 0.1, gamma: 0, max_bin: 127 },
      medium: { eta: 0.05, max_depth: 5, min_child_weight: 2, subsample: 0.8, colsample_bytree: 0.8, lambda: 1, alpha: 0.01, gamma: 0, max_bin: 255 },
      large: { eta: 0.08, max_depth: 7, min_child_weight: 3, subsample: 0.8, colsample_bytree: 0.7, lambda: 1, alpha: 0.01, gamma: 0, max_bin: 127 },
    },
  },
  lightgbm: {
    regression: {
      small: { learning_rate: 0.05, num_leaves: 15, min_data_in_leaf: 10, feature_fraction: 0.8, bagging_fraction: 0.8, lambda_l1: 0.1, lambda_l2: 3 },
      medium: { learning_rate: 0.05, num_leaves: 31, min_data_in_leaf: 20, feature_fraction: 0.8, bagging_fraction: 0.8, lambda_l1: 0.01, lambda_l2: 1 },
      large: { learning_rate: 0.08, num_leaves: 127, min_data_in_leaf: 40, feature_fraction: 0.7, bagging_fraction: 0.8, lambda_l1: 0.01, lambda_l2: 1 },
    },
    classification: {
      small: { learning_rate: 0.05, num_leaves: 8, min_data_in_leaf: 10, feature_fraction: 0.8, bagging_fraction: 0.8, lambda_l1: 0.1, lambda_l2: 3 },
      medium: { learning_rate: 0.05, num_leaves: 31, min_data_in_leaf: 20, feature_fraction: 0.8, bagging_fraction: 0.8, lambda_l1: 0.01, lambda_l2: 1 },
      large: { learning_rate: 0.08, num_leaves: 63, min_data_in_leaf: 40, feature_fraction: 0.7, bagging_fraction: 0.8, lambda_l1: 0.01, lambda_l2: 1 },
    },
  },
};

/** The known-good settings for this engine, task and data size (a fresh copy, with any missing setting from the defaults). */
export function warmStarts(engine: EngineName, task: Task, rows: number): Params[] {
  return [{ ...DEFAULTS[engine], ...WARM[engine][kindOf(task)][sizeBucket(rows)] }];
}
