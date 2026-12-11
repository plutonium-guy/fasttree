// Not part of `npm test`. Run with `npm run export-models`: trains one model per engine and task
// through the app's own engine wrapper and writes models, data and WASM predictions to scripts/out/
// for scripts/python_check.py.
import { it } from 'vitest';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadEngine } from '../src/engine/engine';
import type { EngineName } from '../src/engine/engine';
import { DEFAULTS, engineParams } from '../src/tuner/spaces';
import { Rng } from '../src/tuner/rng';
import type { Task } from '../src/types';

const OUT = join(dirname(fileURLToPath(import.meta.url)), 'out');
const ROWS = 800;
const COLS = 6;
const CAT_IDX = [4, 5];
const ROUNDS = 40;
const TASKS: Task[] = ['regression', 'binary', 'multiclass'];
const ENGINES: EngineName[] = ['xgboost', 'lightgbm'];
const NUM_CLASS: Record<Task, number> = { regression: 1, binary: 2, multiclass: 3 };

function makeData(task: Task): { x: Float32Array; y: Float32Array } {
  const rng = new Rng(42);
  const x = new Float32Array(ROWS * COLS);
  const score = new Float64Array(ROWS);
  for (let r = 0; r < ROWS; r++) {
    const row = r * COLS;
    for (let c = 0; c < 4; c++) x[row + c] = rng.normal();
    if (rng.next() < 0.05) x[row + 3] = NaN;
    x[row + 4] = rng.int(4);
    x[row + 5] = rng.int(3);
    if (rng.next() < 0.02) x[row + 4] = NaN;
    if (rng.next() < 0.02) x[row + 5] = NaN;
    const f = (c: number): number => x[row + c]!;
    const catEffect = [0, 1.5, -1, 0.5][f(4)] ?? 0;
    const cat2 = [0.7, -0.7, 0][f(5)] ?? 0;
    score[r] = 1.2 * f(0) - 0.8 * f(1) * f(2) + (Number.isNaN(f(3)) ? 0.3 : 0.5 * f(3)) + catEffect + cat2 + 0.3 * rng.normal();
  }
  const y = new Float32Array(ROWS);
  const sorted = Array.from(score).sort((a, b) => a - b);
  const q1 = sorted[Math.floor(ROWS / 3)]!;
  const q2 = sorted[Math.floor((2 * ROWS) / 3)]!;
  const med = sorted[Math.floor(ROWS / 2)]!;
  for (let r = 0; r < ROWS; r++) {
    const s = score[r]!;
    y[r] = task === 'regression' ? s : task === 'binary' ? (s > med ? 1 : 0) : s < q1 ? 0 : s < q2 ? 1 : 2;
  }
  return { x, y };
}

const cell = (v: number, digits: number): string => (Number.isNaN(v) ? '' : Number(v).toPrecision(digits));

it('exports models, data and WASM predictions', async () => {
  mkdirSync(OUT, { recursive: true });
  const engine = await loadEngine({ quiet: true });
  const files: Record<string, string> = {};
  const write = (name: string, text: string): void => writeFileSync(join(OUT, name), text);

  for (const task of TASKS) {
    const { x, y } = makeData(task);
    const header = Array.from({ length: COLS }, (_, i) => `f${i}`).join(',');
    const lines = [header];
    for (let r = 0; r < ROWS; r++) {
      lines.push(Array.from({ length: COLS }, (_, c) => cell(x[r * COLS + c]!, 9)).join(','));
    }
    write(`X.${task}.csv`, lines.join('\n') + '\n');
    write(`y.${task}.csv`, ['y', ...Array.from(y, (v) => String(v))].join('\n') + '\n');

    for (const name of ENGINES) {
      const train = engine.createDataset(name, x, ROWS, COLS, y, CAT_IDX);
      const booster = engine.createBooster(name, train, engineParams(name, task, NUM_CLASS[task], DEFAULTS[name], 42));
      try {
        for (let i = 0; i < ROUNDS; i++) booster.update();
        const k = booster.numOutputs();
        const pred = booster.predict(train);
        const rows: string[] = [];
        for (let r = 0; r < ROWS; r++) {
          rows.push(Array.from({ length: k }, (_, j) => pred[r * k + j]!.toPrecision(17)).join(','));
        }
        const modelFile = `${task}.${name}.${name === 'xgboost' ? 'json' : 'txt'}`;
        write(modelFile, booster.save());
        write(`pred.${task}.${name}.csv`, rows.join('\n') + '\n');
        files[`${task}.${name}`] = modelFile;
      } finally {
        booster.free();
        train.free();
      }
    }
  }

  write('meta.json', JSON.stringify({
    tasks: TASKS,
    engines: ENGINES,
    catIdx: CAT_IDX,
    cols: COLS,
    rows: ROWS,
    numClass: NUM_CLASS,
    models: files,
    files: {
      X: 'X.<task>.csv', y: 'y.<task>.csv', pred: 'pred.<task>.<engine>.csv',
    },
  }, null, 2) + '\n');
});
