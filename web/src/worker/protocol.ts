// Messages between the UI thread and the worker. Type-only imports: the UI thread
// imports this file and must never pull in the WASM module.
import type { ColumnSummary } from '../data/describe';
import type { ColumnInfo, TaskDetection } from '../data/detect';
import type { Schema } from '../data/encode';
import type { ForecastChoice } from '../data/forecast';
import type { GroupSummary } from '../data/groups';
import type { Reading } from '../data/reading';
import type { CheckedOn } from '../tuner/finish';
import type { DataCheck } from '../data/checks';
import type { Recipe } from '../data/recipe';
import type { DataWarning } from '../data/warnings';
import type { Baselines } from '../tuner/baseline';
import type { ScoreRange } from '../tuner/range';
import type { ModelFile } from '../model/modelFile';
import type { OneAnswer, PredictionResult, WhatIf } from '../model/predict';
import type { HoldoutCheck, Scores } from '../tuner/metrics';
import type { Surprises } from '../tuner/surprises';
import type { Params } from '../tuner/spaces';
import type { Effort, HandSettings, TuneProgress } from '../tuner/tune';
import type { EngineName, Task } from '../types';

export type FeatureChoice = { name: string; kind: 'numeric' | 'categorical' };

export type Request =
  /** `hints` forces how the named columns are read: used for a filtered copy of a file already on screen. */
  | { type: 'loadCsv'; file: File; hints?: Partial<Reading>;
      /** Rows to leave out and columns to make once the file is read. */
      recipe?: Recipe;
      /** A filtered copy: each of its rows' place among the rows of the whole file as last read (blank lines skipped), from 0. */
      fileRows?: Int32Array }
  | { type: 'detectTask'; target: string }
  /** Numbers for the pictures of one column, and of how it goes with `target`. `id` comes back with them. */
  | { type: 'describe'; column: string; target: string | null; task: Task | null; id: number }
  /**
   * `balance` weights rare answers up. `labelColumns` (several labels from several yes/no
   * columns): the columns predicted together, the target first.
   */
  | { type: 'train'; target: string; task: Task; features: FeatureChoice[]; effort: Effort; balance?: boolean;
      /** Plan the work for at most 4 cores and finish with at most 4 threads, so the same data gives the same model on any machine with 4 or more cores. */
      repeatable?: boolean; labelColumns?: string[];
      /** A number over time: learn from the history and forecast ahead. */
      forecast?: ForecastChoice;
      /** Number columns the model must follow in one direction (a number or two answers only): 1 never lowers, -1 never raises. */
      monotone?: Record<string, 1 | -1>;
      /** Set aside the latest rows by this date column instead of random ones. Not for forecasts or several labels. */
      testBy?: string;
      /** The libraries to use; both when absent. */
      engines?: EngineName[];
      /** Settings chosen by hand: no search. */
      hand?: HandSettings }
  /** `phase` is the training phase the page showed when Stop was pressed. */
  | { type: 'cancel'; phase: 'tuning' | 'finishing' }
  | { type: 'loadModel'; text: string }
  /** `reasons` adds a column saying what moved each answer most. */
  | { type: 'predict'; modelIndex: number | 'loaded'; file: File; reasons?: boolean }
  /** A forecasting model: the moments after the end of the history in `file`, or of the data on screen when absent. Answered with `predicted`. */
  | { type: 'forecast'; modelIndex: number | 'loaded'; file?: File }
  /** One row typed in by hand: a cell of text per feature name. `id` comes back with the answer. */
  | { type: 'predictOne'; modelIndex: number | 'loaded'; values: Record<string, string>; id: number }
  /** How the answer for a typed row changes as one column moves. `id` comes back with the answer. */
  | { type: 'whatIf'; modelIndex: number | 'loaded'; values: Record<string, string>; column: string; id: number }
  /** The trained model's answers for the rows set aside, compared between the groups `column` makes of them. `id` comes back with the answer. */
  /** `on`: the rows set aside in training (default), or the last predicted file that held the answers too. */
  | { type: 'compare'; column: string; modelIndex: number; id: number; on?: 'file' }
  /** Puts back models trained earlier (kept by the page across a reload). No response. */
  | { type: 'restoreModels'; models: ModelFile[] };

/** One trained engine, best first. `importance` follows the schema's feature order (unsorted). */
/** One row the model was checked on: what was true, what it answered, and which columns moved the answer most. */
export interface Example { title: string; actual: string; answer: OneAnswer }

export interface TrainedResult {
  engine: EngineName;
  version: string;
  scores: Scores;
  trials: number;
  importance: { name: string; gain: number }[];
  params: Params;
  rounds: number;
  /** Its answers next to the true ones on rows it did not train on. Absent in results kept from an older version. */
  check?: HoldoutCheck;
  /** Which rows the scores and the check come from. Absent in results kept from an older version. */
  checkedOn?: CheckedOn;
  /** The best model only: what it has to beat, on the same rows. */
  baselines?: Baselines;
  /** The best model only: the band its score would likely fall in on other rows like these. */
  range?: ScoreRange;
  /** The best model only: a few of the rows set aside, with what it answered and why. */
  examples?: Example[];
  /** The best model only: the rows set aside it got most wrong. Absent in older results, forecasts and several labels. */
  surprises?: Surprises;
  /** A mix: this share (`weight`) of `engine`'s answers, the rest from the library named here. */
  blend?: { engine: EngineName; version: string; weight: number; weights?: number[] };
}

export type Response =
  /**
   * `headers` are the file's own columns; `columns` also lists the ones made from dates.
   * `preview` holds the first few rows, one array of cells per row, in header order.
   */
  | { type: 'csvLoaded'; headers: string[]; rows: number; columns: ColumnInfo[]; warning: string | null; preview: string[][]; reading: Reading; checks?: DataCheck[]; removed?: { duplicates: number; outliers: number } }
  | { type: 'taskDetected'; detection: TaskDetection; warnings: DataWarning[] }
  | { type: 'described'; id: number; summary: ColumnSummary | null }
  | { type: 'progress'; progress: TuneProgress }
  | { type: 'trained'; results: TrainedResult[]; droppedRows: number; models: ModelFile[]; stoppedEarly?: boolean }
  /** Training was stopped before any model existed, or during the refit: nothing to show, nothing went wrong. */
  | { type: 'cancelled' }
  | { type: 'modelLoaded'; engine: EngineName; version: string; target: string; features: string[]; schema: Schema }
  | { type: 'predicted'; result: PredictionResult }
  | { type: 'predictedOne'; id: number; answer: OneAnswer }
  | { type: 'whatIfDone'; id: number; curve: WhatIf | null }
  | { type: 'compared'; id: number; summary: GroupSummary; on?: 'file' }
  /** `aside`: the failed request was a side question; nothing else the page waits for is affected. */
  | { type: 'error'; message: string; fatal: boolean; aside?: boolean };
