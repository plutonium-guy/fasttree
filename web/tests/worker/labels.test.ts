// Several labels, rare answers weighted up, and a cut-off chosen by hand: through the worker's
// handlers with the real engine.
import Papa from 'papaparse';
import { describe, expect, it } from 'vitest';
import { loadEngine } from '../../src/engine/engine';
import type { Engine } from '../../src/engine/engine';
import { parseModelFile, rawModelDownload } from '../../src/model/modelFile';
import { tableAt } from '../../src/tuner/metrics';
import { Handlers } from '../../src/worker/handlers';
import type { Request, Response } from '../../src/worker/protocol';

let sharedEngine: Promise<Engine> | null = null;
const realEngine = (): Promise<Engine> => (sharedEngine ??= loadEngine({ quiet: true }));
const make = () => new Handlers({ loadEngine: realEngine, now: () => performance.now(), yieldToEvents: () => new Promise<void>((r) => setTimeout(r, 0)), budgetMs: 2500 });

async function send<T extends Response['type']>(h: Handlers, req: Request, want: T): Promise<Extract<Response, { type: T }>> {
  const out: Response[] = [];
  await h.handle(req, (r) => out.push(r));
  const r = out[out.length - 1];
  if (!r || r.type !== want) throw new Error(`expected ${want}, got ${JSON.stringify(r).slice(0, 300)}`);
  return r as Extract<Response, { type: T }>;
}

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}
const file = (text: string) => new File([text], 'data.csv', { type: 'text/csv' });
const FEATURES = [{ name: 'a', kind: 'numeric' as const }, { name: 'b', kind: 'numeric' as const }];
const rowsOf = (csv: string) => Papa.parse<Record<string, string>>(csv, { header: true, skipEmptyLines: true }).data;

/** Tags: "big" when a > 0.5, "odd" when b > 0.5, "top" when a > 0.85. */
function tagged(n: number, seed: number): string {
  const rnd = lcg(seed);
  const lines = ['a,b,tags'];
  for (let i = 0; i < n; i++) {
    const a = rnd();
    const b = rnd();
    const tags = [a > 0.5 ? 'big' : '', b > 0.5 ? 'odd' : '', a > 0.85 ? 'top' : ''].filter((t) => t !== '');
    lines.push(`${a.toFixed(4)},${b.toFixed(4)},${tags.join('; ')}`);
  }
  return lines.join('\n');
}

describe('several labels in one column', () => {
  it('is detected, trained as one model per label, checked per label and predicted', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(tagged(400, 1)) }, 'csvLoaded');
    const { detection } = await send(h, { type: 'detectTask', target: 'tags' }, 'taskDetected');
    expect(detection).toMatchObject({ ok: true, task: 'multilabel', multi: { separator: ';', labels: ['big', 'odd', 'top'] } });

    const trained = await send(h, { type: 'train', target: 'tags', task: 'multilabel', features: FEATURES, effort: 'quick' }, 'trained');
    const best = trained.results[0]!;
    expect(best.scores.accuracy).toBeGreaterThan(0.95);
    if (best.check?.kind !== 'labels') throw new Error('kind');
    expect(best.check.tables).toHaveLength(3);
    // Every row is counted once per label.
    // ...of the fifth of the rows that was set aside.
    expect(best.checkedOn).toEqual({ kind: 'test', rows: 80 });
    for (const t of best.check.tables) expect(t.flat().reduce((x, y) => x + y, 0)).toBe(80);

    const model = trained.models[0]!;
    expect(model.schema).toMatchObject({ task: 'multilabel', classLabels: ['big', 'odd', 'top'], labelSource: { kind: 'cell', separator: ';' } });
    expect(JSON.parse(model.nativeModel)).toHaveLength(3);
    // The file survives being saved and read again, and says how to use the raw models.
    expect(parseModelFile(JSON.stringify(model)).schema.labelSource).toEqual({ kind: 'cell', separator: ';' });
    expect(rawModelDownload(model).note).toMatch(/JSON list of 3/);

    const { result } = await send(h, { type: 'predict', modelIndex: 0, file: file('a,b\n0.95,0.9\n0.1,0.1\n0.6,0.2\n'), reasons: true }, 'predicted');
    const rows = rowsOf(result.csv);
    expect(rows.map((r) => r.prediction)).toEqual(['big;odd;top', '', 'big']);
    expect(Number(rows[0]!.probability_top)).toBeGreaterThan(0.5);
    expect(Number(rows[1]!.probability_big)).toBeLessThan(0.5);
    expect(rows[0]!.why).toMatch(/^(big|odd|top): /);

    const { answer } = await send(h, { type: 'predictOne', modelIndex: 0, values: { a: '0.7', b: '0.9' }, id: 1 }, 'predictedOne');
    expect(answer.prediction).toBe('big, odd');
    expect(answer.cut).toBeUndefined();
    expect(answer.chances?.map((c) => c.label).sort()).toEqual(['big', 'odd', 'top']);
    expect(answer.chances?.filter((c) => c.given).map((c) => c.label).sort()).toEqual(['big', 'odd']);
    expect(answer.reasons.length).toBe(2);
  }, 60_000);

  it('a label with too few rows is pointed out beforehand and left out of training', async () => {
    const h = make();
    const text = `${tagged(100, 2)}\n0.5,0.5,big; odd; once\n0.4,0.6,odd; once\n`;
    await send(h, { type: 'loadCsv', file: file(text) }, 'csvLoaded');
    const { warnings } = await send(h, { type: 'detectTask', target: 'tags' }, 'taskDetected');
    expect(warnings.map((w) => w.text).join(' ')).toMatch(/The label “once” appears in too few rows/);
    const trained = await send(h, { type: 'train', target: 'tags', task: 'multilabel', features: FEATURES, effort: 'quick' }, 'trained');
    expect(trained.models[0]!.schema.classLabels).toEqual(['big', 'odd', 'top']);
    // A file whose list of models does not match its labels is refused when it is opened.
    const broken = { ...trained.models[0]!, nativeModel: JSON.stringify(['x']) };
    expect(() => parseModelFile(JSON.stringify(broken))).toThrow(/one trained model per label/);
  }, 60_000);
});

describe('several yes/no columns together', () => {
  it('trains one model per column and answers in each column’s own words', async () => {
    const rnd = lcg(3);
    const lines = ['a,b,late,refund,note'];
    for (let i = 0; i < 400; i++) {
      const a = rnd();
      const b = rnd();
      lines.push(`${a.toFixed(4)},${b.toFixed(4)},${a > 0.6 ? 'yes' : 'no'},${b > 0.3 ? 1 : 0},x`);
    }
    const h = make();
    await send(h, { type: 'loadCsv', file: file(lines.join('\n')) }, 'csvLoaded');
    const trained = await send(h, {
      type: 'train', target: 'late', task: 'multilabel', features: FEATURES, effort: 'quick', labelColumns: ['late', 'refund'],
    }, 'trained');
    expect(trained.models[0]!.schema.labelSource).toEqual({ kind: 'columns', columns: ['late', 'refund'], values: [['no', 'yes'], ['0', '1']] });
    expect(trained.results[0]!.scores.accuracy).toBeGreaterThan(0.95);

    const { result } = await send(h, { type: 'predict', modelIndex: 0, file: file('a,b\n0.9,0.9\n0.1,0.1\n') }, 'predicted');
    const rows = rowsOf(result.csv);
    expect(rows.map((r) => [r.prediction_late, r.prediction_refund])).toEqual([['yes', '1'], ['no', '0']]);
    expect(Number(rows[0]!.probability_late)).toBeGreaterThan(0.5);

    // A column being predicted cannot also be learned from.
    const err = await send(h, {
      type: 'train', target: 'late', task: 'multilabel', features: [...FEATURES, { name: 'refund', kind: 'categorical' }], effort: 'quick', labelColumns: ['late', 'refund'],
    }, 'error');
    expect(err.message).toMatch(/"refund" is being predicted/);
  }, 60_000);
});

/** A rare, noisy "yes": about 6% of rows, likelier when a is high. */
function rare(n: number, seed: number): string {
  const rnd = lcg(seed);
  const lines = ['a,b,fraud'];
  for (let i = 0; i < n; i++) {
    const a = rnd();
    const b = rnd();
    lines.push(`${a.toFixed(4)},${b.toFixed(4)},${rnd() < 0.02 + 0.25 * a ** 4 ? 'yes' : 'no'}`);
  }
  return lines.join('\n');
}

describe('rare answers and the cut-off', () => {
  it('weighting rare answers up finds more of them, and the model file says so', async () => {
    const found = async (balance: boolean) => {
      const h = make();
      await send(h, { type: 'loadCsv', file: file(rare(1500, 4)) }, 'csvLoaded');
      const trained = await send(h, { type: 'train', target: 'fraud', task: 'binary', features: FEATURES, effort: 'quick', ...(balance ? { balance: true } : {}) }, 'trained');
      const check = trained.results[0]!.check;
      if (check?.kind !== 'table' || !check.cut) throw new Error('kind');
      expect(check.cut.pos + check.cut.neg).toBe(300);
      expect(tableAt(check.cut, 0.5)).toEqual(check.counts);
      const model = trained.models[0]!;
      // What it answers at the cut-off it is saved with.
      return { caught: tableAt(check.cut, model.schema.threshold ?? 0.5)[1]![1]!, pos: check.cut.pos, model };
    };
    const plain = await found(false);
    const weighted = await found(true);
    expect(plain.model.schema.balanced).toBeUndefined();
    expect(weighted.model.schema.balanced).toBe(true);
    // Its chances are corrected back to true frequencies, and the cut-off is the one training aimed at.
    expect(weighted.model.schema.calibration).toBeDefined();
    expect(weighted.model.schema.threshold).toBeLessThan(0.4);
    expect(plain.model.schema.threshold).toBeUndefined();
    expect(weighted.caught).toBeGreaterThan(plain.caught);
    expect(weighted.caught).toBeGreaterThan(0.4 * weighted.pos);
    expect(rawModelDownload(weighted.model).note).toMatch(/rare answers weighted up.*the correction above undoes that/);
  }, 90_000);

  it('a cut-off chosen by hand changes the answers, not the chances', async () => {
    const h = make();
    await send(h, { type: 'loadCsv', file: file(rare(1500, 5)) }, 'csvLoaded');
    const trained = await send(h, { type: 'train', target: 'fraud', task: 'binary', features: FEATURES, effort: 'quick' }, 'trained');
    const rnd = lcg(9);
    const rows = Array.from({ length: 300 }, () => `${rnd().toFixed(4)},${rnd().toFixed(4)}`);
    const predictFile = file(`a,b\n${rows.join('\n')}\n`);
    const answers = async (threshold: number | null) => {
      const models = trained.models.map((m) => ({ ...m, schema: threshold === null ? m.schema : { ...m.schema, threshold } }));
      await h.handle({ type: 'restoreModels', models }, () => {});
      const { result } = await send(h, { type: 'predict', modelIndex: 0, file: predictFile }, 'predicted');
      const out = rowsOf(result.csv);
      return { yes: out.filter((r) => r.prediction === 'yes').length, chances: out.map((r) => r.probability) };
    };
    const usual = await answers(null);
    const low = await answers(0.05);
    const high = await answers(0.95);
    expect(low.yes).toBeGreaterThan(usual.yes);
    expect(high.yes).toBeLessThanOrEqual(usual.yes);
    expect(low.chances).toEqual(usual.chances);
    // The cut-off is kept in the saved file, and a wrong one is refused.
    const saved = { ...trained.models[0]!, schema: { ...trained.models[0]!.schema, threshold: 0.05 } };
    expect(parseModelFile(JSON.stringify(saved)).schema.threshold).toBe(0.05);
    expect(() => parseModelFile(JSON.stringify({ ...saved, schema: { ...saved.schema, threshold: 1.5 } }))).toThrow(/cut-off/);
  }, 60_000);
});
