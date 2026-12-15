import { beforeAll, describe, expect, it } from 'vitest';
import { parseCsv } from '../../src/data/csv';
import { buildSchema, encodeTraining, type Schema } from '../../src/data/encode';
import { loadEngine, type EngineHandle } from '../../src/engine/engine';
import { buildModelFile, type ModelFile } from '../../src/model/modelFile';
import { openModel } from '../../src/model/open';
import { encodeOne } from '../../src/model/predict';
import { modelPage, pageModel, pageProblem, runtimeSource } from '../../src/model/page';
import { likelyAt } from '../../src/tuner/likely';
import { correct } from '../../src/tuner/metrics';
import { DEFAULTS, engineParams } from '../../src/tuner/spaces';
import type { EngineName, Task } from '../../src/types';

const CITIES = ['Oslo', 'Rome', 'Kyiv'];
function csv(task: Task, n = 300): string {
  let a = 7;
  const r = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const lines = ['a,b,city,target'];
  for (let i = 0; i < n; i++) {
    const x = r(), y = r(), c = Math.floor(r() * 3), s = 2 * x + y + c * 0.5;
    const t = task === 'regression' ? String(s) : task === 'binary' ? (s > 1.7 ? 'yes' : 'no') : s < 1.3 ? 'low' : s < 2.1 ? 'mid' : 'high';
    lines.push(`${x},${y === 0.5 ? '' : y},${CITIES[c]},${t}`);
  }
  return lines.join('\n');
}

let engine: EngineHandle;
beforeAll(async () => { engine = await loadEngine({ quiet: true }); }, 60_000);

async function train(name: EngineName, task: Task, blendWith?: EngineName): Promise<ModelFile> {
  const t = await parseCsv(csv(task));
  const schema: Schema = buildSchema(t, 'target', task, [{ name: 'a', kind: 'numeric' }, { name: 'b', kind: 'numeric' }, { name: 'city', kind: 'categorical' }]);
  const e = encodeTraining(t, schema);
  const nc = task === 'multiclass' ? schema.classLabels.length : 1;
  const fit = (n: EngineName) => {
    const ds = engine.createDataset(n, e.x, e.rows, e.cols, e.y, e.catIdx);
    const b = engine.createBooster(n, ds, engineParams(n, task, nc, DEFAULTS[n], 42));
    try { for (let i = 0; i < 25; i++) b.update(); return b.save(); } finally { b.free(); ds.free(); }
  };
  const m = buildModelFile({ engine: name, version: engine.version(name), params: DEFAULTS[name], rounds: 25, scores: { tuning: 0 }, check: { kind: 'points', actual: [], predicted: [] }, trials: 1, modelText: fit(name), importance: [] }, schema, '2026-12-11T00:00:00.000Z');
  if (blendWith) m.blend = { engine: blendWith, engineVersion: engine.version(blendWith), nativeModel: fit(blendWith), params: DEFAULTS[blendWith], rounds: 25, weight: 0.6 };
  return m;
}

const load = new Function(`${runtimeSource}; return { answerRow, rawAnswers, encodeRow };`)() as {
  answerRow(m: unknown, v: Record<string, string>): { prediction: string; likely?: [number, number] | null };
  rawAnswers(m: unknown, x: Float32Array): number[];
};

const ROWS: Record<string, string>[] = [
  { a: '0.9', b: '0.8', city: 'Rome' }, { a: '0.1', b: '0.1', city: 'Oslo' }, { a: '0.5', b: '', city: 'Kyiv' },
  { a: '1.7', b: '0.33', city: 'Paris' }, { a: '', b: '0.2', city: '' }, { a: '0.3333', b: '0.77', city: 'Oslo' },
];

const cases: [EngineName, Task, EngineName?][] = [];
for (const e of ['xgboost', 'lightgbm'] as EngineName[]) for (const t of ['regression', 'binary', 'multiclass'] as Task[]) cases.push([e, t]);
cases.push(['xgboost', 'binary', 'lightgbm'], ['lightgbm', 'multiclass', 'xgboost'], ['xgboost', 'regression', 'lightgbm']);

describe('model page', () => {
  it.each(cases)('%s %s blend=%s: same answers as the engine to 1e-6', async (name, task, blend) => {
    const m = await train(name, task, blend);
    expect(pageProblem(m)).toBeNull();
    const pm = pageModel(m);
    const model = openModel(engine, m);
    const spread = new Set<string>();
    try {
      for (const row of ROWS) {
        const x = encodeOne(m.schema, row);
        const want = correct(model.ask({ x, rows: 1, cols: x.length, catIdx: [2] }).raw, task, model.outputs, task === 'binary' ? m.schema.calibration : m.schema.calibrations);
        const got = load.rawAnswers(pm, x);
        expect(got.length).toBe(want.length);
        got.forEach((v, k) => expect(Math.abs(v - want[k]!)).toBeLessThan(1e-6));
        spread.add(got[0]!.toFixed(6));
        expect(load.answerRow(pm, row).prediction).toBeTypeOf('string');
      }
      expect(spread.size).toBeGreaterThan(2); // the comparison is not between constants
    } finally {
      model.free();
    }
  });

  it('gives the likely range of a number as the page does', async () => {
    const m = await train('xgboost', 'regression');
    m.schema.likely = { cover: 0.8, plus: 0.3, times: 0.1, rows: 60, floor: 0 };
    const pm = pageModel(m);
    for (const row of ROWS) {
      const a = load.answerRow(pm, row);
      expect(a.likely).toEqual(likelyAt(m.schema.likely, Number(a.prediction)).map((v) => expect.closeTo(v, 6)));
    }
    expect(modelPage(m)).toContain('8 in 10 true answers');
    delete m.schema.likely;
    expect(load.answerRow(pageModel(m), ROWS[0]!).likely).toBeNull();
    expect(modelPage(m)).not.toContain('true answers landed');
  });

  it('writes one page with no outside links, and refuses what it cannot do', async () => {
    const m = await train('lightgbm', 'binary');
    const html = modelPage(m);
    expect(html).not.toMatch(/src=|href=|https?:\/\//);
    expect(html).toContain('Get the answer');
    expect(html.length).toBeLessThan(200_000);
    expect(pageProblem({ ...m, schema: { ...m.schema, made: [{ name: 'x' } as never] } })).not.toBeNull();
  });
});
