// Times each stage of a training run on made-up data of a few sizes, in Node with the real WASM engine.
// Run: npm run profile   (FASTTREE_PROFILE_ROWS=50000,200000 to choose sizes)
import { describe, it } from 'vitest';
import { appendFileSync, readFileSync, existsSync } from 'node:fs';
import { parseCsv } from '../src/data/csv';
import { buildSchema, encodeTraining } from '../src/data/encode';
import { makeSplits } from '../src/data/split';
import { loadEngine, type EngineHandle } from '../src/engine/engine';
import { computeScores, holdoutCheck } from '../src/tuner/metrics';
import { Rng } from '../src/tuner/rng';
import { DEFAULTS, engineParams } from '../src/tuner/spaces';
import { prepareData } from '../src/tuner/trial';
import type { EngineName } from '../src/types';

const ROUNDS = 100;
const SIZES = (process.env.FASTTREE_PROFILE_ROWS ?? '50000,200000,500000').split(',').map(Number);
const COLS = 20;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeCsv(rows: number): string {
  const rnd = mulberry32(7);
  const cities = ['Lyon', 'Paris', 'Nice', 'Lille', 'Nantes'];
  const head = [...Array.from({ length: COLS }, (_, c) => `x${c}`), 'city', 'y'].join(',');
  const lines = [head];
  for (let r = 0; r < rows; r++) {
    const v = Array.from({ length: COLS }, () => rnd() * 100);
    const city = Math.floor(rnd() * cities.length);
    const y = 3 * v[0]! + v[1]! * v[2]! / 50 + city * 10 + (rnd() - 0.5) * 20;
    lines.push([...v.map((n) => n.toFixed(3)), cities[city], y.toFixed(3)].join(','));
  }
  return lines.join('\n');
}

const t0 = () => performance.now();
const ms = (start: number) => Math.round(performance.now() - start);

async function profile(label: string, text: string, target: string, cat: string[]) {
  const out: Record<string, number | string> = { data: label, threads: process.env.FASTTREE_THREADS ?? '1' };
  let s = t0();
  const t = await parseCsv(text);
  out.parseMs = ms(s);
  const feats = t.headers.filter((h) => h !== target).map((name) => ({ name, kind: cat.includes(name) ? 'categorical' as const : 'numeric' as const }));
  s = t0();
  const schema = buildSchema(t, target, 'regression', feats);
  const e = encodeTraining(t, schema);
  out.encodeMs = ms(s);
  out.rows = e.rows;
  out.cols = e.cols;
  const folds = makeSplits(e.y, 'regression', new Rng(1));
  for (const name of ['xgboost', 'lightgbm'] as EngineName[]) {
    // A fresh engine per library, so the heap it reaches is this library's alone.
    const engine: EngineHandle = await loadEngine({ quiet: true, ...(process.env.FASTTREE_THREADS ? { threads: Number(process.env.FASTTREE_THREADS) } : {}) });
    const heap0 = engine.heapBytes();
    // FASTTREE_PROFILE_COPY=1: the older way, a copy of the rows per fold made here.
    const prep = process.env.FASTTREE_PROFILE_COPY ? { ...engine, uploadMatrix: undefined, createDatasetRows: undefined } : engine;
    s = t0();
    const data = prepareData(prep, name, e, folds, 'regression', 1);
    out[`${name}.prepareMs`] = ms(s);
    out[`${name}.prepHeapMB`] = Math.round((engine.heapBytes() - heap0) / 2 ** 20);
    const p = engineParams(name, 'regression', 1, DEFAULTS[name], 42);
    s = t0();
    const boosters = data.folds.map((f) => {
      const b = engine.createBooster(name, f.train, p);
      b.setValid(f.valid);
      return b;
    });
    out[`${name}.boosterMs`] = ms(s);
    s = t0();
    let evalMs = 0;
    for (let r = 0; r < ROUNDS; r++) {
      for (const b of boosters) {
        b.update();
        const e0 = t0();
        b.evalValid();
        evalMs += performance.now() - e0;
      }
    }
    out[`${name}.roundMs`] = +((performance.now() - s) / ROUNDS).toFixed(2);
    out[`${name}.evalShare%`] = +((100 * evalMs) / (performance.now() - s)).toFixed(1);
    s = t0();
    const sets = data.folds.map((f, i) => ({ y: f.yValid, pred: boosters[i]!.predict(f.valid) }));
    out[`${name}.predictMs`] = ms(s);
    s = t0();
    for (const set of sets) computeScores('regression', set.y, set.pred, 1);
    holdoutCheck('regression', sets, 1);
    out[`${name}.scoreMs`] = ms(s);
    out[`${name}.heapMB`] = Math.round((engine.heapBytes() - heap0) / 2 ** 20);
    for (const b of boosters) b.free();
    data.free();
  }
  process.stdout.write(`${JSON.stringify(out)}\n`);
  if (process.env.FASTTREE_PROFILE_OUT) appendFileSync(process.env.FASTTREE_PROFILE_OUT, `${JSON.stringify(out)}\n`);
}

describe('profile', () => {
  it('times each stage', async () => {
    const btc = '../bitcoin_2010-07-27_2024-04-25.csv';
    if (existsSync(btc)) await profile('bitcoin', readFileSync(btc, 'utf8'), 'Close', []);
    for (const rows of SIZES) await profile(`synthetic ${rows}`, makeCsv(rows), 'y', ['city']);
  });
});
