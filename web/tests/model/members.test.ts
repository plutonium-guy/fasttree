import { beforeAll, describe, expect, it } from 'vitest';
import { parseCsv } from '../../src/data/csv';
import { buildSchema, encodeTraining, type Schema } from '../../src/data/encode';
import { loadEngine, type EngineHandle } from '../../src/engine/engine';
import { buildModelFile, parseModelFile, rawModelDownload, type ModelFile } from '../../src/model/modelFile';
import { openModel } from '../../src/model/open';
import { encodeOne } from '../../src/model/predict';
import { modelPage, pageModel, pageProblem, runtimeSource } from '../../src/model/page';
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

const load = new Function(`${runtimeSource}; return { rawAnswers };`)() as { rawAnswers(m: unknown, x: Float32Array): number[] };

async function train(name: EngineName, task: Task, seeds: number): Promise<{ m: ModelFile; singles: string[] }> {
  const t = await parseCsv(csv(task));
  const schema: Schema = buildSchema(t, 'target', task, [{ name: 'a', kind: 'numeric' }, { name: 'b', kind: 'numeric' }, { name: 'city', kind: 'categorical' }]);
  const e = encodeTraining(t, schema);
  const nc = task === 'multiclass' ? schema.classLabels.length : 1;
  const fit = (seed: number) => {
    const ds = engine.createDataset(name, e.x, e.rows, e.cols, e.y, e.catIdx);
    const b = engine.createBooster(name, ds, engineParams(name, task, nc, { ...DEFAULTS[name], subsample: 0.7 }, seed));
    try { for (let i = 0; i < 20; i++) b.update(); return b.save(); } finally { b.free(); ds.free(); }
  };
  const singles = Array.from({ length: seeds + 1 }, (_, k) => fit(42 + k));
  const m = buildModelFile({ engine: name, version: engine.version(name), params: DEFAULTS[name], rounds: 20, scores: { tuning: 0 }, check: { kind: 'points', actual: [], predicted: [] }, trials: 1, modelText: singles[0]!, importance: [] }, schema, '2026-12-11T00:00:00.000Z', undefined, singles.slice(1));
  return { m, singles };
}

const ROWS = [{ a: '0.9', b: '0.8', city: 'Rome' }, { a: '0.1', b: '0.1', city: 'Oslo' }, { a: '0.5', b: '', city: 'Kyiv' }];
const ask = (m: ModelFile, row: Record<string, string>): { raw: number[]; x: Float32Array } => {
  const x = encodeOne(m.schema, row);
  const o = openModel(engine, m);
  try { return { raw: [...o.ask({ x, rows: 1, cols: x.length, catIdx: [2] }).raw], x }; } finally { o.free(); }
};

describe('model file with members (seed averaging)', () => {
  it.each([['xgboost', 'regression'], ['lightgbm', 'binary'], ['xgboost', 'multiclass'], ['lightgbm', 'regression']] as [EngineName, Task][])('%s %s: averages members everywhere', async (name, task) => {
    const { m, singles } = await train(name, task, 2);
    expect(m.formatVersion).toBe(2);
    expect(m.members).toHaveLength(3);
    const back = parseModelFile(JSON.stringify(m));
    expect(back.members).toEqual(m.members);
    const pm = pageModel(back);
    for (const row of ROWS) {
      const got = ask(back, row);
      const each = singles.map((text) => ask({ ...back, members: undefined, formatVersion: 1, nativeModel: text }, row).raw);
      got.raw.forEach((v, k) => expect(v).toBeCloseTo(each.reduce((n, r) => n + r[k]!, 0) / 3, 6));
      const page = load.rawAnswers(pm, got.x);
      const want = correct(Float64Array.from(got.raw), task, got.raw.length, null);
      page.forEach((v, k) => expect(Math.abs(v - want[k]!)).toBeLessThan(1e-6));
    }
    expect(JSON.parse(rawModelDownload(back).text).models).toHaveLength(3);
  });
  it('rejects broken members and unknown versions', async () => {
    const { m } = await train('xgboost', 'regression', 1);
    const bad = (x: unknown) => expect(() => parseModelFile(JSON.stringify(x))).toThrow();
    bad({ ...m, members: [m.members![0]] });
    bad({ ...m, members: m.members!.map((x) => ({ ...x, weight: 0.4 })) });
    bad({ ...m, formatVersion: 1 });
    bad({ ...m, formatVersion: 3 });
    const { members: _x, ...rest } = m;
    bad(rest);
  });
});
