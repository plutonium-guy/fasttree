import { EngineError, type Booster, type Dataset, type Engine } from '../../src/engine/types';
import type { EngineName } from '../../src/types';

/** Context handed to scripted curves. `trial` is 1-based per engine; `round` is 1-based. */
export interface CurveCtx { engine: EngineName; fold: number; trial: number; round: number; params: Record<string, string | number>; }
export interface PredictCtx { engine: EngineName; fold: number; trial: number; numIteration: number | undefined; y: Float32Array | null; rows: number; numOutputs: number;
  /** The booster's settings (with its seed), and the rows asked about. */
  params: Record<string, string | number>; x: Float32Array; cols: number; }

export interface FakeOptions {
  /** Validation metric after `round` rounds. Default: 1 / round. */
  curve?: (c: CurveCtx) => number;
  /** Predictions for a dataset. Default: all 0.5. */
  predict?: (c: PredictCtx) => Float64Array;
  /** Clock ms added per update(). Default 1. */
  msPerUpdate?: number | Partial<Record<EngineName, number>>;
  /** Throw EngineError from createBooster when true. */
  failCreate?: (engine: EngineName, trial: number) => boolean;
  /** Clock ms added per createBooster (also when it fails). Default 0. */
  msPerCreate?: number;
  /** Saved texts carry the booster's number, and `loadBooster` opens them again (it throws otherwise). */
  loadable?: boolean;
}

interface FakeDataset extends Dataset {
  id: number;
  engine: EngineName;
  y: Float32Array | null;
  x: Float32Array;
  reference: FakeDataset | undefined;
  /** The max_bin set when it was made (0: default). */
  bins: number;
  freed: boolean;
}

export interface BoosterRecord {
  engine: EngineName;
  fold: number;
  trial: number;
  params: Record<string, string | number>;
  rounds: number;
  freed: boolean;
  predictCalls: { dataset: Dataset; numIteration: number | undefined }[];
}

export class FakeEngine implements Engine {
  time = 0;
  datasetsCreated = 0;
  datasetsFreed = 0;
  boostersCreated = 0;
  boostersFreed = 0;
  boosters: BoosterRecord[] = [];
  datasets: FakeDataset[] = [];
  private trialCount: Record<EngineName, number> = { xgboost: 0, lightgbm: 0 };
  private trainSets: Record<EngineName, FakeDataset[]> = { xgboost: [], lightgbm: [] };

  maxBin = 0;
  setMaxBin(n: number): void { this.maxBin = n; }

  constructor(private opts: FakeOptions = {}) {}

  now = (): number => this.time;

  version(engine: EngineName): string {
    return engine === 'xgboost' ? '3.4.2' : '4.7.0';
  }

  createDataset(engine: EngineName, x: Float32Array, rows: number, cols: number, y: Float32Array | null,
                _catIdx: number[], reference?: Dataset): Dataset {
    const ds: FakeDataset = {
      id: this.datasets.length, engine, rows, cols, x, y: y ? Float32Array.from(y) : null,
      reference: reference as FakeDataset | undefined, bins: this.maxBin, freed: false,
      free: () => {
        if (ds.freed) throw new Error('dataset freed twice');
        ds.freed = true;
        this.datasetsFreed++;
      },
    };
    this.datasets.push(ds);
    this.datasetsCreated++;
    if (!reference) this.trainSets[engine].push(ds);
    return ds;
  }

  createBooster(engine: EngineName, train: Dataset, params: Record<string, string | number>): Booster {
    const t = train as FakeDataset;
    if (t.freed) throw new Error('booster on freed dataset');
    this.time += this.opts.msPerCreate ?? 0;
    const fold = this.trainSets[engine].indexOf(t);
    if (fold === 0) this.trialCount[engine]++;
    const trial = this.trialCount[engine];
    if (this.opts.failCreate?.(engine, trial)) throw new EngineError(`${engine} create failed`);
    const rec: BoosterRecord = { engine, fold, trial, params, rounds: 0, freed: false, predictCalls: [] };
    this.boosters.push(rec);
    this.boostersCreated++;
    const numOutputs = typeof params.num_class === 'number' ? params.num_class : 1;
    const ms = typeof this.opts.msPerUpdate === 'number' ? this.opts.msPerUpdate : (this.opts.msPerUpdate?.[engine] ?? 1);
    let valid: FakeDataset | null = null;
    const check = () => {
      if (rec.freed) throw new Error('booster used after free');
    };
    return {
      setValid: (v) => { check(); valid = v as FakeDataset; },
      update: () => { check(); rec.rounds++; this.time += ms; },
      evalValid: () => {
        check();
        if (!valid) throw new Error('evalValid without setValid');
        const curve = this.opts.curve ?? ((c: CurveCtx) => 1 / c.round);
        return curve({ engine, fold, trial, round: rec.rounds, params });
      },
      numOutputs: () => numOutputs,
      predict: (data, numIteration) => {
        check();
        return this.predictWith(rec, data, numIteration, numOutputs);
      },
      contrib: (data) => new Float64Array((data as FakeDataset).rows * numOutputs * ((data as FakeDataset).cols + 1)),
      importanceGain: (cols) => Float64Array.from({ length: cols }, (_, i) => i + 1),
      save: () => `fake:${engine}:rounds=${rec.rounds}${this.opts.loadable ? `#${this.boosters.indexOf(rec)}` : ''}`,
      free: () => {
        if (rec.freed) throw new Error('booster freed twice');
        rec.freed = true;
        this.boostersFreed++;
      },
    };
  }

  private predictWith(rec: BoosterRecord, data: Dataset, numIteration: number | undefined, numOutputs: number): Float64Array {
    rec.predictCalls.push({ dataset: data, numIteration });
    const d = data as FakeDataset;
    const p = this.opts.predict;
    if (p) return p({ engine: rec.engine, fold: rec.fold, trial: rec.trial, numIteration, y: d.y, rows: d.rows, numOutputs, params: rec.params, x: d.x, cols: d.cols });
    return new Float64Array(d.rows * numOutputs).fill(0.5);
  }

  loadBooster(_engine: EngineName, text: string): Booster {
    const rec = this.opts.loadable ? this.boosters[Number(text.split('#')[1])] : undefined;
    if (!rec) throw new Error('not used');
    const numOutputs = typeof rec.params.num_class === 'number' ? rec.params.num_class : 1;
    let freed = false;
    const check = () => {
      if (freed) throw new Error('loaded booster used after free');
    };
    return {
      setValid: () => { throw new Error('not used'); },
      update: () => { throw new Error('not used'); },
      evalValid: () => { throw new Error('not used'); },
      numOutputs: () => numOutputs,
      predict: (data, numIteration) => { check(); return this.predictWith(rec, data, numIteration, numOutputs); },
      contrib: (data) => new Float64Array((data as FakeDataset).rows * numOutputs * ((data as FakeDataset).cols + 1)),
      importanceGain: (cols) => Float64Array.from({ length: cols }, (_, i) => i + 1),
      save: () => text,
      free: () => {
        check();
        freed = true;
      },
    };
  }
}
