import { beforeAll, describe, expect, it } from 'vitest';
import Papa from 'papaparse';
import { parseCsv } from '../../src/data/csv';
import { DataError, buildSchema, encodeTraining } from '../../src/data/encode';
import type { Schema } from '../../src/data/encode';
import { loadEngine } from '../../src/engine/engine';
import type { EngineHandle } from '../../src/engine/engine';
import { buildModelFile } from '../../src/model/modelFile';
import type { ModelFile } from '../../src/model/modelFile';
import { formatProbability, formatValue, predictOne, predictTable } from '../../src/model/predict';
import { DEFAULTS, engineParams } from '../../src/tuner/spaces';
import type { EngineName, Task } from '../../src/types';

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const CITIES = ['Oslo', 'Rome', 'Kyiv'];
function trainCsv(task: Task, n = 300): string {
  const r = rng(7);
  const lines = ['a,b,city,target'];
  for (let i = 0; i < n; i++) {
    const a = r(), b = r(), c = Math.floor(r() * 3);
    const s = 2 * a + b + c * 0.5;
    let t: string;
    if (task === 'regression') t = String(s);
    else if (task === 'binary') t = s > 1.7 ? 'yes' : 'no';
    else t = s < 1.3 ? 'low' : s < 2.1 ? 'mid' : 'high';
    lines.push(`${a},${b},${CITIES[c]},${t}`);
  }
  return lines.join('\n');
}

let engine: EngineHandle;
beforeAll(async () => {
  engine = await loadEngine({ quiet: true });
}, 60_000);

async function trainModel(name: EngineName, task: Task): Promise<ModelFile> {
  const t = await parseCsv(trainCsv(task));
  const schema: Schema = buildSchema(t, 'target', task, [
    { name: 'a', kind: 'numeric' }, { name: 'b', kind: 'numeric' }, { name: 'city', kind: 'categorical' },
  ]);
  const e = encodeTraining(t, schema);
  const numClass = task === 'multiclass' ? schema.classLabels.length : 1;
  const ds = engine.createDataset(name, e.x, e.rows, e.cols, e.y, e.catIdx);
  const b = engine.createBooster(name, ds, engineParams(name, task, numClass, DEFAULTS[name], 42));
  try {
    for (let i = 0; i < 20; i++) b.update();
    return buildModelFile(
      { engine: name, version: engine.version(name), params: DEFAULTS[name], rounds: 20, scores: { tuning: 0 }, check: { kind: 'points', actual: [], predicted: [] }, trials: 1, modelText: b.save(), importance: [] },
      schema, '2026-12-11T00:00:00.000Z',
    );
  } finally {
    b.free();
    ds.free();
  }
}

const parse = (csv: string) => Papa.parse<string[]>(csv, { skipEmptyLines: true }).data;
const NEW = 'a,b,city,note\n0.9,0.8,Rome,x\n0.1,0.1,Oslo,y\n0.5,0.5,Kyiv,z';

describe.each(['xgboost', 'lightgbm'] as EngineName[])('predictTable regression/binary: %s', (name) => {
  it('regression appends prediction and keeps columns and order', async () => {
    const m = await trainModel(name, 'regression');
    const res = predictTable(engine, m, await parseCsv(NEW));
    expect(res.rows).toBe(3);
    const rows = parse(res.csv);
    expect(rows[0]).toEqual(['a', 'b', 'city', 'note', 'prediction']);
    expect(rows.slice(1).map((r) => r.slice(0, 4).join(','))).toEqual(['0.9,0.8,Rome,x', '0.1,0.1,Oslo,y', '0.5,0.5,Kyiv,z']);
    const p = rows.slice(1).map((r) => Number(r[4]));
    expect(p.every(Number.isFinite)).toBe(true);
    expect(p[0]!).toBeGreaterThan(p[1]!);
    expect(res.csv.includes('\r')).toBe(false);
  });

  it('regression with a likely range puts it next to the answer, in the file and for one row', async () => {
    const m = await trainModel(name, 'regression');
    m.schema.likely = { cover: 0.8, plus: 0.2, times: 0.1, rows: 60, floor: 0 };
    const res = predictTable(engine, m, await parseCsv(NEW), { reasons: true });
    const rows = parse(res.csv);
    expect(rows[0]).toEqual(['a', 'b', 'city', 'note', 'prediction', 'likely from', 'likely to', 'why']);
    expect(res.added).toEqual(['prediction', 'likely from', 'likely to', 'why']);
    for (const r of rows.slice(1)) {
      const [v, lo, hi] = [Number(r[4]), Number(r[5]), Number(r[6])];
      const half = Math.max(0.2, 0.1 * Math.abs(v));
      expect(lo).toBeCloseTo(Math.max(0, v - half), 6);
      expect(hi).toBeCloseTo(v + half, 6);
    }
    const one = predictOne(engine, m, { a: '0.9', b: '0.8', city: 'Rome' });
    expect(one.likely![0]).toBeLessThan(Number(one.prediction));
    expect(one.likely![1]).toBeGreaterThan(Number(one.prediction));
    delete m.schema.likely;
    expect(predictOne(engine, m, { a: '0.9', b: '0.8', city: 'Rome' })).not.toHaveProperty('likely');
  });

  it('binary appends label prediction and probability of classLabels[1]', async () => {
    const m = await trainModel(name, 'binary');
    expect(m.schema.classLabels).toEqual(['no', 'yes']);
    const res = predictTable(engine, m, await parseCsv(NEW));
    const rows = parse(res.csv);
    expect(rows[0]).toEqual(['a', 'b', 'city', 'note', 'prediction', 'chance of yes']);
    for (const r of rows.slice(1)) {
      const pr = Number(r[5]);
      expect(pr).toBeGreaterThanOrEqual(0);
      expect(pr).toBeLessThanOrEqual(1);
      expect(r[4]).toBe(pr >= 0.5 ? 'yes' : 'no');
    }
    expect(rows[1]![4]).toBe('yes');
    expect(rows[2]![4]).toBe('no');
    expect(res.probabilityOf).toBe('yes');
  });

  it('only binary results name the class of the probability column', async () => {
    expect(predictTable(engine, await trainModel(name, 'regression'), await parseCsv(NEW)).probabilityOf).toBeNull();
    expect(predictTable(engine, await trainModel(name, 'multiclass'), await parseCsv(NEW)).probabilityOf).toBeNull();
  });

  it('reordered and extra columns give the same predictions', async () => {
    const m = await trainModel(name, 'regression');
    const a = parse(predictTable(engine, m, await parseCsv(NEW)).csv).slice(1).map((r) => r[4]);
    const re = 'extra,city,note,b,a\n1,Rome,x,0.8,0.9\n2,Oslo,y,0.1,0.1\n3,Kyiv,z,0.5,0.5';
    const b = parse(predictTable(engine, m, await parseCsv(re)).csv).slice(1).map((r) => r[5]);
    expect(b).toEqual(a);
  });
});

describe('predictTable details', () => {
  it('multiclass appends prediction and probability_<label> per class', async () => {
    const m = await trainModel('lightgbm', 'multiclass');
    const labels = m.schema.classLabels;
    expect(labels.length).toBe(3);
    const rows = parse(predictTable(engine, m, await parseCsv(NEW)).csv);
    expect(rows[0]).toEqual(['a', 'b', 'city', 'note', 'prediction', ...labels.map((l) => `probability_${l}`)]);
    for (const r of rows.slice(1)) {
      const ps = r.slice(5).map(Number);
      expect(ps.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 3);
      expect(r[4]).toBe(labels[ps.indexOf(Math.max(...ps))]);
    }
    expect(rows[1]![4]).toBe('high');
    expect(rows[2]![4]).toBe('low');
  });

  it('missing feature column throws DataError naming it', async () => {
    const m = await trainModel('xgboost', 'regression');
    const t = await parseCsv('a,city\n1,Rome\n2,Oslo');
    expect(() => predictTable(engine, m, t)).toThrowError(DataError);
    expect(() => predictTable(engine, m, t)).toThrowError(/"b"/);
  });

  it('counts unseen categories and unparsed numbers without failing', async () => {
    const m = await trainModel('xgboost', 'regression');
    const t = await parseCsv('a,b,city\nabc,0.5,Paris\n0.5,0.5,Rome\n0.5,oops,Tokyo');
    const res = predictTable(engine, m, t);
    expect(res.unseenCategories).toBe(2);
    expect(res.unparsedNumbers).toBe(2);
    expect(res.rows).toBe(3);
  });

  it('quotes cells containing commas, quotes and newlines', async () => {
    const m = await trainModel('xgboost', 'regression');
    const t = await parseCsv('a,b,city,note\n0.5,0.5,Rome,"hi, ""there"""\n0.4,0.4,Oslo,"two\nlines"');
    const res = predictTable(engine, m, t);
    expect(res.csv).toContain('"hi, ""there"""');
    const rows = Papa.parse<string[]>(res.csv, { skipEmptyLines: true }).data;
    expect(rows[1]![3]).toBe('hi, "there"');
    expect(rows[2]![3]).toBe('two\nlines');
    expect(rows[1]).toHaveLength(5);
  });

  it('renames new columns that collide with existing headers', async () => {
    const m = await trainModel('lightgbm', 'binary');
    const t = await parseCsv('a,b,city,prediction,chance of yes\n0.5,0.5,Rome,p,q\n0.1,0.1,Oslo,p,q');
    const rows = parse(predictTable(engine, m, t).csv);
    expect(rows[0]).toEqual(['a', 'b', 'city', 'prediction', 'chance of yes', 'prediction_2', 'chance of yes_2']);
    expect(rows[1]!.slice(3, 5)).toEqual(['p', 'q']);
    const t2 = await parseCsv('a,b,city,prediction,prediction_2\n0.5,0.5,Rome,p,q');
    const m2 = await trainModel('xgboost', 'regression');
    expect(parse(predictTable(engine, m2, t2).csv)[0]).toEqual(['a', 'b', 'city', 'prediction', 'prediction_2', 'prediction_3']);
  });

  it('rejects a model file whose output count does not match its schema', async () => {
    const m = await trainModel('xgboost', 'regression');
    const bad: ModelFile = { ...m, schema: { ...m.schema, task: 'multiclass', classLabels: ['a', 'b', 'c'] } };
    expect(() => predictTable(engine, bad, { headers: ['a', 'b', 'city'], columns: [['1'], ['1'], ['Rome']], rows: 1 })).toThrowError(DataError);
  });
});

describe('number formatting', () => {
  it('writes regression values with 9 significant digits', () => {
    expect(formatValue(1234567.89)).toBe('1234567.89');
    expect(formatValue(123456789.4)).toBe('123456789');
    expect(formatValue(0.1 + 0.2)).toBe('0.3');
    expect(formatValue(-42)).toBe('-42');
  });
  it('writes probabilities with 6 significant digits', () => {
    expect(formatProbability(0.123456789)).toBe('0.123457');
    expect(formatProbability(1)).toBe('1');
  });
});

describe.each(['xgboost', 'lightgbm'] as EngineName[])('reasons: %s', (name) => {
  it('one row by hand: the same answer as the file, with reasons that add up', async () => {
    const m = await trainModel(name, 'regression');
    const one = predictOne(engine, m, { a: '0.9', b: '0.8', city: 'Rome' });
    const file = parse(predictTable(engine, m, await parseCsv(NEW)).csv);
    expect(one.prediction).toBe(file[1]![4]);
    expect(one.probability).toBeNull();
    expect(one.reasons.map((r) => r.name).sort()).toEqual(['a', 'b', 'city']);
    // Largest effect first; "a" has twice the weight of "b" in the data, and 0.9 is far from the middle.
    expect(Math.abs(one.reasons[0]!.amount)).toBeGreaterThanOrEqual(Math.abs(one.reasons[1]!.amount));
    expect(one.reasons.find((r) => r.name === 'a')!.amount).toBeGreaterThan(0);
    // The amounts and the base value add up to the prediction: check through a second row.
    const low = predictOne(engine, m, { a: '0.1', b: '0.8', city: 'Rome' });
    const diff = Number(one.prediction) - Number(low.prediction);
    const sum = (o: typeof one) => o.reasons.reduce((s, r) => s + r.amount, 0);
    expect(sum(one) - sum(low)).toBeCloseTo(diff, 3);
  });

  it('classes: reasons point to the answer given, and unusable values are named', async () => {
    const m = await trainModel(name, 'binary');
    const yes = predictOne(engine, m, { a: '0.95', b: '0.9', city: 'Kyiv' });
    expect(yes.prediction).toBe('yes');
    expect(yes.probability).toBeGreaterThan(0.5);
    expect(yes.reasons.find((r) => r.name === 'a')!.amount).toBeGreaterThan(0);
    const no = predictOne(engine, m, { a: '0.02', b: '0.05', city: 'Oslo' });
    expect(no.prediction).toBe('no');
    expect(no.probability).toBeGreaterThan(0.5);
    expect(no.reasons.find((r) => r.name === 'a')!.amount).toBeGreaterThan(0); // low "a" points to "no"
    const odd = predictOne(engine, m, { a: 'lots', b: '', city: 'Paris' });
    expect(odd.unusable.sort()).toEqual(['a', 'city']);

    const multi = await trainModel(name, 'multiclass');
    const high = predictOne(engine, multi, { a: '0.95', b: '0.9', city: 'Kyiv' });
    expect(high.prediction).toBe('high');
    expect(high.reasons.find((r) => r.name === 'a')!.amount).toBeGreaterThan(0);
  });

  it('a file can get a "why" column', async () => {
    const reg = parse(predictTable(engine, await trainModel(name, 'regression'), await parseCsv(NEW), { reasons: true }).csv);
    expect(reg[0]).toEqual(['a', 'b', 'city', 'note', 'prediction', 'why']);
    expect(reg[1]![5]).toMatch(/^a \+\d/);
    const bin = parse(predictTable(engine, await trainModel(name, 'binary'), await parseCsv(NEW), { reasons: true }).csv);
    expect(bin[0]).toEqual(['a', 'b', 'city', 'note', 'prediction', 'chance of yes', 'why']);
    expect(bin[1]![6]).toMatch(/\((for|against)\)/);
  });
});

describe('files read through the model', () => {
  it('leaves date parts out of the result and writes decimal-comma cells as they were', async () => {
    const lines = ['when;size;y'];
    for (let i = 0; i < 60; i++) lines.push(`${String((i % 28) + 1).padStart(2, '0')}/0${(i % 9) + 1}/2024;${i},5;${i * 2}`);
    const t = await parseCsv(lines.join('\n'));
    const schema = buildSchema(t, 'y', 'regression', [{ name: 'when (month)', kind: 'numeric' }, { name: 'size', kind: 'numeric' }]);
    const e = encodeTraining(t, schema);
    const ds = engine.createDataset('lightgbm', e.x, e.rows, e.cols, e.y, e.catIdx);
    const b = engine.createBooster('lightgbm', ds, engineParams('lightgbm', 'regression', 1, { ...DEFAULTS.lightgbm, min_data_in_leaf: 2 }, 42));
    for (let i = 0; i < 30; i++) b.update();
    const m = buildModelFile(
      { engine: 'lightgbm', version: 'x', params: DEFAULTS.lightgbm, rounds: 30, scores: { tuning: 0 }, check: { kind: 'points', actual: [], predicted: [] }, trials: 1, modelText: b.save(), importance: [] },
      schema, '2026-12-11T00:00:00.000Z',
    );
    b.free();
    ds.free();
    const res = predictTable(engine, m, await parseCsv('when;size\n05/03/2024;"1,234"\n06/03/2024;50,5\n', m.schema.reading));
    const rows = Papa.parse<string[]>(res.csv, { skipEmptyLines: true }).data;
    expect(rows[0]).toEqual(['when', 'size', 'prediction']);
    expect(rows[1]!.slice(0, 2)).toEqual(['05/03/2024', '1,234']);
    expect(res.unparsedNumbers).toBe(0);
    // "1,234" is one and a bit here (as in training), not one thousand: near the low end of y.
    expect(Number(rows[1]![2])).toBeLessThan(20);
    expect(Number(rows[2]![2])).toBeGreaterThan(80);
  });
});
