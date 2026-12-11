export type EngineName = 'xgboost' | 'lightgbm';
/**
 * `multilabel`: a row can carry several labels at once (or none). Each label is its own
 * yes/no question, answered by its own model.
 */
export type Task = 'regression' | 'binary' | 'multiclass' | 'multilabel';
