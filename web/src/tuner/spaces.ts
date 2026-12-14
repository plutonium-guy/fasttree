import type { EngineName, Task } from '../types';

export interface ParamSpec {
  name: string;
  type: 'float' | 'int';
  low: number;
  high: number;
  log: boolean;
}
export type Params = Record<string, number>;

const f = (name: string, low: number, high: number, log = false): ParamSpec => ({ name, type: 'float', low, high, log });
const i = (name: string, low: number, high: number, log = false): ParamSpec => ({ name, type: 'int', low, high, log });

export const SPACES: Record<EngineName, ParamSpec[]> = {
  xgboost: [
    f('eta', 0.01, 0.3, true),
    i('max_depth', 3, 10),
    f('min_child_weight', 1, 20, true),
    f('subsample', 0.5, 1),
    f('colsample_bytree', 0.5, 1),
    f('lambda', 0.001, 10, true),
    f('alpha', 0.001, 10, true),
    f('gamma', 0, 5),
    // Histogram bins. Only XGBoost can take it per trial: LightGBM bins once, when the data is loaded.
    i('max_bin', 63, 255),
  ],
  lightgbm: [
    f('learning_rate', 0.01, 0.3, true),
    i('num_leaves', 8, 255, true),
    i('min_data_in_leaf', 5, 100, true),
    f('feature_fraction', 0.5, 1),
    f('bagging_fraction', 0.5, 1),
    f('lambda_l1', 0.001, 10, true),
    f('lambda_l2', 0.001, 10, true),
  ],
};

/** Library defaults. May lie outside a log range's lower bound. */
export const DEFAULTS: Record<EngineName, Params> = {
  xgboost: { eta: 0.3, max_depth: 6, min_child_weight: 1, subsample: 1, colsample_bytree: 1, lambda: 1, alpha: 0, gamma: 0, max_bin: 256 },
  lightgbm: { learning_rate: 0.1, num_leaves: 31, min_data_in_leaf: 20, feature_fraction: 1, bagging_fraction: 1, lambda_l1: 0, lambda_l2: 0 },
};

const XGB_TASK: Record<Task, [string, string]> = {
  regression: ['reg:squarederror', 'rmse'],
  binary: ['binary:logistic', 'logloss'],
  multiclass: ['multi:softprob', 'mlogloss'],
  multilabel: ['binary:logistic', 'logloss'], // one model per label
};
const LGB_TASK: Record<Task, [string, string]> = {
  regression: ['regression', 'rmse'],
  binary: ['binary', 'binary_logloss'],
  multiclass: ['multiclass', 'multi_logloss'],
  multilabel: ['binary', 'binary_logloss'],
};

export function engineParams(engine: EngineName, task: Task, numClass: number, p: Params, seed: number, monotone?: number[]): Record<string, string | number> {
  const out: Record<string, string | number> = {};
  const specs = SPACES[engine];
  for (const [k, v] of Object.entries(p)) {
    const spec = specs.find((s) => s.name === k);
    out[k] = spec?.type === 'int' ? Math.round(v) : v;
  }
  if (engine === 'xgboost') {
    const [objective, metric] = XGB_TASK[task];
    Object.assign(out, { nthread: 1, tree_method: 'hist', verbosity: 0, objective, eval_metric: metric, seed });
  } else {
    const [objective, metric] = LGB_TASK[task];
    Object.assign(out, {
      num_threads: 1, deterministic: 'true', force_row_wise: 'true', verbosity: -1, feature_pre_filter: 'false',
      objective, metric, bagging_freq: 1, seed,
    });
  }
  if (task === 'multiclass') out.num_class = numClass;
  if (monotone && monotone.some((v) => v !== 0)) {
    out.monotone_constraints = engine === 'xgboost' ? `(${monotone.join(',')})` : monotone.join(',');
  }
  return out;
}
