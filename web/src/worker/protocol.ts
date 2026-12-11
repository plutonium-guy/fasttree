// Messages between the UI thread and the worker. Type-only imports: the UI thread
// imports this file and must never pull in the WASM module.
import type { ColumnInfo, TaskDetection } from '../data/detect';
import type { ModelFile } from '../model/modelFile';
import type { PredictionResult } from '../model/predict';
import type { Scores } from '../tuner/metrics';
import type { Params } from '../tuner/spaces';
import type { Effort, TuneProgress } from '../tuner/tune';
import type { EngineName, Task } from '../types';

export type FeatureChoice = { name: string; kind: 'numeric' | 'categorical' };

export type Request =
  | { type: 'loadCsv'; file: File }
  | { type: 'detectTask'; target: string }
  | { type: 'train'; target: string; task: Task; features: FeatureChoice[]; effort: Effort }
  /** `phase` is the training phase the page showed when Stop was pressed. */
  | { type: 'cancel'; phase: 'tuning' | 'finishing' }
  | { type: 'loadModel'; text: string }
  | { type: 'predict'; modelIndex: number | 'loaded'; file: File };

/** One trained engine, best first. `importance` follows the schema's feature order (unsorted). */
export interface TrainedResult {
  engine: EngineName;
  version: string;
  scores: Scores;
  trials: number;
  importance: { name: string; gain: number }[];
  params: Params;
  rounds: number;
}

export type Response =
  /** `preview` holds the first few rows, one array of cells per row, in header order. */
  | { type: 'csvLoaded'; headers: string[]; rows: number; columns: ColumnInfo[]; warning: string | null; preview: string[][] }
  | { type: 'taskDetected'; detection: TaskDetection }
  | { type: 'progress'; progress: TuneProgress }
  | { type: 'trained'; results: TrainedResult[]; droppedRows: number; models: ModelFile[]; stoppedEarly?: boolean }
  /** Training was stopped before any model existed, or during the refit: nothing to show, nothing went wrong. */
  | { type: 'cancelled' }
  | { type: 'modelLoaded'; engine: EngineName; version: string; target: string; features: string[] }
  | { type: 'predicted'; result: PredictionResult }
  | { type: 'error'; message: string; fatal: boolean };
