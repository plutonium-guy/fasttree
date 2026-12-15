import { describe, expect, it } from 'vitest';
import type { Schema } from '../../src/data/encode';
import { ModelFileError, buildModelFile, modelFileName, parseModelFile, rawModelDownload } from '../../src/model/modelFile';
import type { EngineResult } from '../../src/tuner/tune';

const schema: Schema = {
  target: 'species',
  task: 'multiclass',
  classLabels: ['a', 'b', 'c'],
  features: [
    { name: 'age', kind: 'numeric' },
    { name: 'city', kind: 'categorical', categories: ['Oslo', 'Rome'] },
  ],
};
const result: EngineResult = {
  engine: 'xgboost', version: '2.1.0', params: { eta: 0.1, max_depth: 4 }, rounds: 25,
  scores: { tuning: 0.3, accuracy: 0.9 }, check: { kind: 'points', actual: [], predicted: [] }, trials: 12, modelText: '{"learner":{}}', importance: [1, 2],
};
const make = () => buildModelFile(result, schema, '2026-12-11T10:00:00.000Z');
const edit = (f: (o: any) => void) => { const o = JSON.parse(JSON.stringify(make())); f(o); return JSON.stringify(o); };
const fails = (text: string, re?: RegExp) => {
  try { parseModelFile(text); } catch (e) {
    expect(e).toBeInstanceOf(ModelFileError);
    if (re) expect((e as Error).message).toMatch(re);
    expect((e as Error).message).not.toMatch(/\n\s+at /);
    return;
  }
  throw new Error('did not throw');
};

describe('buildModelFile', () => {
  it('copies engine result fields and omits importance', () => {
    const m = make();
    expect(m).toMatchObject({ format: 'fasttree-model', formatVersion: 1, engine: 'xgboost', engineVersion: '2.1.0', rounds: 25, nativeModel: '{"learner":{}}', createdAt: '2026-12-11T10:00:00.000Z', params: result.params, scores: result.scores });
    expect(m).not.toHaveProperty('importance');
  });
});

describe('parseModelFile', () => {
  it('round trips', () => {
    expect(parseModelFile(JSON.stringify(make()))).toEqual(make());
  });
  it('ignores unknown keys', () => {
    const m = parseModelFile(edit((o) => { o.extra = 1; o.schema.junk = 2; o.schema.features[0].z = 3; }));
    expect(m).toEqual(make());
  });
  it('rejects truncated JSON', () => fails(JSON.stringify(make()).slice(0, 40), /not.*complete|cut off|damaged|valid/i));
  it.each(['[]', 'null', '42', '"x"'])('rejects non-object %s', (t) => fails(t, /fasttree/i));
  it('rejects missing or wrong format', () => {
    fails(edit((o) => delete o.format), /fasttree/i);
    fails(edit((o) => { o.format = 'other'; }), /fasttree/i);
  });
  it('rejects newer version', () => fails(edit((o) => { o.formatVersion = 3; }), /newer version/i));
  it('rejects other versions as not a fasttree model', () => {
    fails(edit((o) => { o.formatVersion = 'x'; }), /not a fasttree/i);
    fails(edit((o) => { o.formatVersion = 0; }), /not a fasttree/i);
  });
  it('rejects unknown engine', () => fails(edit((o) => { o.engine = 'catboost'; }), /engine/i));
  it('rejects missing schema.features', () => fails(edit((o) => delete o.schema.features), /feature/i));
  it('rejects empty features', () => fails(edit((o) => { o.schema.features = []; }), /feature/i));
  it('rejects empty nativeModel', () => {
    fails(edit((o) => { o.nativeModel = ''; }), /model/i);
    fails(edit((o) => delete o.nativeModel), /model/i);
  });
  it('rejects bad schema pieces', () => {
    fails(edit((o) => { o.schema.task = 'ranking'; }), /task/i);
    fails(edit((o) => { o.schema.target = 3; }), /target/i);
    fails(edit((o) => { o.schema.classLabels = []; }), /class/i);
    fails(edit((o) => { o.schema.classLabels = [1]; }), /class/i);
    fails(edit((o) => { o.schema.features[0].kind = 'text'; }), /age/);
    fails(edit((o) => delete o.schema.features[1].categories), /city/);
    fails(edit((o) => { o.schema.features[1].name = 'age'; }), /age.*more than once|twice|duplicate/i);
    fails(edit((o) => { o.schema.features[0] = null; }), /feature/i);
  });
  it('rejects a binary model without exactly two class labels', () => {
    fails(edit((o) => { o.schema.task = 'binary'; o.schema.classLabels = ['yes']; }), /two class labels/i);
    fails(edit((o) => { o.schema.task = 'binary'; o.schema.classLabels = ['a', 'b', 'c']; }), /two class labels/i);
    expect(parseModelFile(edit((o) => { o.schema.task = 'binary'; o.schema.classLabels = ['no', 'yes']; })).schema.classLabels)
      .toEqual(['no', 'yes']);
  });
  it('accepts regression with empty class labels', () => {
    const m = buildModelFile(result, { ...schema, task: 'regression', classLabels: [] }, 't');
    expect(parseModelFile(JSON.stringify(m))).toEqual(m);
  });
  it('rejects bad params, rounds, scores, createdAt, engineVersion', () => {
    fails(edit((o) => { o.params = { eta: 'x' }; }), /setting|param/i);
    fails(edit((o) => { o.params = null; }), /setting|param/i);
    fails(edit((o) => { o.rounds = 0; }), /round/i);
    fails(edit((o) => { o.rounds = 1.5; }), /round/i);
    fails(edit((o) => { o.scores = {}; }), /score/i);
    fails(edit((o) => { o.scores.tuning = 'a'; }), /score/i);
    fails(edit((o) => { o.createdAt = 5; }), /date|created/i);
    fails(edit((o) => { o.engineVersion = 5; }), /version/i);
  });
});

describe('rawModelDownload', () => {
  it('names xgboost and lightgbm files', () => {
    expect(rawModelDownload(make()).filename).toBe('species.xgboost.json');
    const l = { ...make(), engine: 'lightgbm' as const };
    expect(rawModelDownload(l).filename).toBe('species.lightgbm.txt');
  });
  it('sanitizes the target and falls back to model', () => {
    const s = (t: string) => rawModelDownload({ ...make(), schema: { ...schema, target: t } }).filename;
    expect(s('my target/é')).toBe('my_target__.xgboost.json');
    expect(s('')).toBe('model.xgboost.json');
  });
  it('returns the native model text unchanged', () => expect(rawModelDownload(make()).text).toBe('{"learner":{}}'));
  it('note lists features, categories, NaN, and class labels', () => {
    const n = rawModelDownload(make()).note;
    expect(n).toMatch(/0\D.*age/);
    expect(n).toMatch(/1\D.*city/);
    expect(n).toContain('Oslo → 0');
    expect(n).toContain('Rome → 1');
    expect(n).toMatch(/NaN/);
    expect(n.indexOf('age')).toBeLessThan(n.indexOf('city'));
    expect(n).toMatch(/0.*a.*1.*b.*2.*c/s);
  });
  it('note says whose probability a binary model gives', () => {
    const n = rawModelDownload({ ...make(), schema: { ...schema, task: 'binary', classLabels: ['no', 'yes'] } }).note;
    expect(n).toContain(`The "chance of yes" column is the model's probability of "yes".`);
    expect(rawModelDownload(make()).note).not.toContain('column is the model');
  });
  it('note has no class labels for regression', () => {
    const n = rawModelDownload({ ...make(), schema: { ...schema, task: 'regression', classLabels: [] } }).note;
    expect(n).not.toMatch(/class/i);
  });
});

describe('modelFileName', () => {
  it('builds the fasttree file name', () => {
    expect(modelFileName(make())).toBe('species-xgboost.fasttree.json');
    expect(modelFileName({ ...make(), schema: { ...schema, target: 'a b' } })).toBe('a_b-xgboost.fasttree.json');
  });
});

describe('likely range in the model file', () => {
  const likely = { cover: 0.8, plus: 1200, times: 0.08, rows: 412, floor: 0 };
  const number: Schema = { target: 'price', task: 'regression', classLabels: [], features: [{ name: 'age', kind: 'numeric' }], likely };
  const file = () => buildModelFile(result, number, '2026-12-11T10:00:00.000Z');
  it('round trips, and stays at the same format version', () => {
    const m = parseModelFile(JSON.stringify(file()));
    expect(m.schema.likely).toEqual(likely);
    expect(m.formatVersion).toBe(1);
    expect(m).toEqual(file());
  });
  it('a file without one still loads, with none', () => {
    const o = JSON.parse(JSON.stringify(file()));
    delete o.schema.likely;
    expect(parseModelFile(JSON.stringify(o)).schema).not.toHaveProperty('likely');
  });
  it('drops a broken one or one on a model that does not give a number, rather than refuse the file', () => {
    const o = JSON.parse(JSON.stringify(file()));
    o.schema.likely = { cover: 2, plus: 'x' };
    expect(parseModelFile(JSON.stringify(o)).schema).not.toHaveProperty('likely');
    const c = JSON.parse(JSON.stringify(make()));
    c.schema.likely = likely;
    expect(parseModelFile(JSON.stringify(c)).schema).not.toHaveProperty('likely');
  });
  it('is described in the note of the raw model download', () => {
    expect(rawModelDownload(file()).note).toMatch(/likely range.*max\(1200, 0\.08 \* \|v\|\), never below 0.*412 rows/);
  });
});
