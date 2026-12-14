import { describe, expect, it } from 'vitest';
import { loadEngine } from '../../src/engine/engine';
import type { Engine } from '../../src/engine/engine';
import { Handlers } from '../../src/worker/handlers';
import type { Request, Response } from '../../src/worker/protocol';

let sharedEngine: Promise<Engine> | null = null;
const realEngine = (): Promise<Engine> => (sharedEngine ??= loadEngine({ quiet: true }));

function make(opts: { budgetMs?: number; engine?: () => Promise<Engine> } = {}): Handlers {
  return new Handlers({
    loadEngine: opts.engine ?? realEngine,
    now: () => performance.now(),
    yieldToEvents: () => new Promise<void>((r) => setTimeout(r, 0)),
    budgetMs: opts.budgetMs ?? 3000,
  });
}

/** Sends one request and collects every response it produces. `onPost` sees each response as it is posted. */
async function send(h: Handlers, req: Request, onPost?: (r: Response) => void): Promise<Response[]> {
  const out: Response[] = [];
  await h.handle(req, (r) => {
    out.push(r);
    onPost?.(r);
  });
  return out;
}

function last(rs: Response[]): Response {
  const r = rs[rs.length - 1];
  if (!r) throw new Error('no response');
  return r;
}

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}

const CITIES = ['Oslo', 'Rome', 'Kyiv'];
function binaryCsv(n: number): string {
  const r = lcg(3);
  const lines = ['a,b,city,label'];
  for (let i = 0; i < n; i++) {
    const a = r(), b = r(), c = Math.floor(r() * 3);
    const s = 2 * a + b + c * 0.5 + 0.2 * r();
    lines.push(`${a.toFixed(4)},${b.toFixed(4)},${CITIES[c]},${s > 2 ? 'yes' : 'no'}`);
  }
  return lines.join('\n');
}

const FEATURES = [
  { name: 'a', kind: 'numeric' as const },
  { name: 'b', kind: 'numeric' as const },
  { name: 'city', kind: 'categorical' as const },
];
const TRAIN: Request = { type: 'train', target: 'label', task: 'binary', features: FEATURES, effort: 'quick' };

const csvFile = (text: string, name = 'data.csv') => new File([text], name, { type: 'text/csv' });

async function loaded(h: Handlers, text = binaryCsv(400)): Promise<void> {
  const rs = await send(h, { type: 'loadCsv', file: csvFile(text) });
  expect(last(rs).type).toBe('csvLoaded');
}

function expectError(rs: Response[], fatal: boolean): string {
  const r = last(rs);
  if (r.type !== 'error') throw new Error(`expected error, got ${JSON.stringify(r).slice(0, 200)}`);
  expect(r.fatal).toBe(fatal);
  return r.message;
}

describe('Handlers: the full flow', () => {
  it('loads, detects, trains, predicts, and predicts with a loaded model', async () => {
    const h = make();
    const text = binaryCsv(400);

    const csv = await send(h, { type: 'loadCsv', file: csvFile(text) });
    expect(csv).toHaveLength(1);
    const c = last(csv);
    if (c.type !== 'csvLoaded') throw new Error(c.type);
    expect(c.headers).toEqual(['a', 'b', 'city', 'label']);
    expect(c.rows).toBe(400);
    expect(c.columns.map((x) => x.name)).toEqual(c.headers);
    expect(c.warning).toBeNull();

    const det = last(await send(h, { type: 'detectTask', target: 'label' }));
    if (det.type !== 'taskDetected') throw new Error(det.type);
    expect(det.detection).toMatchObject({ ok: true, task: 'binary', classLabels: ['no', 'yes'] });

    const tr = await send(h, TRAIN);
    const progress = tr.flatMap((r) => (r.type === 'progress' ? [r.progress] : []));
    expect(progress.some((p) => p.phase === 'tuning')).toBe(true);
    expect(progress.some((p) => p.phase === 'finishing')).toBe(true);
    const t = last(tr);
    if (t.type !== 'trained') throw new Error(JSON.stringify(t));
    // Each library's best model, and before them a mix of the two when mixing did better.
    expect(t.models.length).toBe(t.results.length);
    expect(t.results.filter((r) => !r.blend)).toHaveLength(2);
    expect(t.results.slice(1).every((r) => !r.blend)).toBe(true);
    expect(t.droppedRows).toBe(0);
    expect(t.results.filter((r) => !r.blend).map((r) => r.engine).sort()).toEqual(['lightgbm', 'xgboost']);
    t.results.forEach((r, i) => {
      expect(t.models[i]!.engine).toBe(r.engine);
      expect(r.version).toBe(r.engine === 'xgboost' ? '3.4.2' : '4.7.0');
      expect(r.importance.map((x) => x.name)).toEqual(['a', 'b', 'city']);
      expect(r.importance.every((x) => Number.isFinite(x.gain) && x.gain >= 0)).toBe(true);
      expect(r.trials).toBeGreaterThanOrEqual(1);
      expect(r.rounds).toBeGreaterThanOrEqual(1);
    });

    const pr = last(await send(h, { type: 'predict', modelIndex: 0, file: csvFile(text) }));
    if (pr.type !== 'predicted') throw new Error(JSON.stringify(pr));
    expect(pr.result.rows).toBe(400);

    const lm = last(await send(h, { type: 'loadModel', text: JSON.stringify(t.models[1]) }));
    if (lm.type !== 'modelLoaded') throw new Error(JSON.stringify(lm));
    expect(lm).toEqual({
      type: 'modelLoaded', engine: t.models[1]!.engine, version: t.models[1]!.engineVersion, target: 'label', features: ['a', 'b', 'city'], schema: t.models[1]!.schema,
    });

    const pl = last(await send(h, { type: 'predict', modelIndex: 'loaded', file: csvFile(text) }));
    if (pl.type !== 'predicted') throw new Error(JSON.stringify(pl));
    expect(pl.result.rows).toBe(400);
  }, 60_000);
});

describe('Handlers: non-fatal errors keep the handler usable', () => {
  it('train before loadCsv', async () => {
    const h = make();
    expect(expectError(await send(h, TRAIN), false)).toMatch(/CSV/);
    await loaded(h);
  });

  it('detectTask before loadCsv, and for a missing column', async () => {
    const h = make();
    expectError(await send(h, { type: 'detectTask', target: 'label' }), false);
    await loaded(h);
    expect(expectError(await send(h, { type: 'detectTask', target: 'nope' }), false)).toMatch(/nope/);
    expect(last(await send(h, { type: 'detectTask', target: 'label' })).type).toBe('taskDetected');
  });

  it('a CsvError', async () => {
    const h = make();
    expect(expectError(await send(h, { type: 'loadCsv', file: csvFile('onlyone\n1\n2\n') }), false)).toMatch(/two columns/);
    await loaded(h);
  });

  it('a DataError from the splits names the class by its label', async () => {
    const h = make();
    const lines = ['a,b,kind'];
    for (let i = 0; i < 40; i++) lines.push(`${i},${i % 7},${i % 2 ? 'cat' : 'dog'}`);
    lines.push('99,1,platypus');
    await loaded(h, lines.join('\n'));
    const msg = expectError(await send(h, {
      type: 'train', target: 'kind', task: 'multiclass', effort: 'quick',
      features: [{ name: 'a', kind: 'numeric' }, { name: 'b', kind: 'numeric' }],
    }), false);
    expect(msg).toContain('The class "platypus"');
    expect(msg).not.toMatch(/Class \d/);
    expect(last(await send(h, { type: 'detectTask', target: 'kind' })).type).toBe('taskDetected');
  });

  it('a DataError from the schema (no features)', async () => {
    const h = make();
    await loaded(h);
    expectError(await send(h, { ...TRAIN, features: [] }), false);
    expect(last(await send(h, { type: 'detectTask', target: 'label' })).type).toBe('taskDetected');
  });

  it('a ModelFileError', async () => {
    const h = make();
    expect(expectError(await send(h, { type: 'loadModel', text: 'not json' }), false)).toMatch(/could not be read/);
    await loaded(h);
  });

  it('predict without a model', async () => {
    const h = make();
    expectError(await send(h, { type: 'predict', modelIndex: 0, file: csvFile(binaryCsv(10)) }), false);
    expectError(await send(h, { type: 'predict', modelIndex: 'loaded', file: csvFile(binaryCsv(10)) }), false);
    await loaded(h);
  });
});

describe('Handlers: cancel', () => {
  it('cancel during tuning, after a trial succeeded, produces trained', async () => {
    const h = make({ budgetMs: 120_000 }); // only the cancel can end this run in time
    await loaded(h);
    let sent = false;
    const rs = await send(h, TRAIN, (r) => {
      if (!sent && r.type === 'progress' && r.progress.phase === 'tuning' && Object.keys(r.progress.bestByEngine).length > 0) {
        sent = true;
        void h.handle({ type: 'cancel', phase: 'tuning' }, () => {});
      }
    });
    expect(sent).toBe(true);
    const t = last(rs);
    if (t.type !== 'trained') throw new Error(JSON.stringify(t));
    expect(t.models.length).toBeGreaterThanOrEqual(1);
  }, 60_000);

  it('cancel before any trial produces cancelled, and the handler stays usable', async () => {
    const h = make({ budgetMs: 120_000 });
    await loaded(h);
    const pending = send(h, TRAIN);
    const cancelOut = await send(h, { type: 'cancel', phase: 'tuning' });
    expect(cancelOut).toEqual([]);
    const rs = await pending;
    expect(last(rs)).toEqual({ type: 'cancelled' });
    expect(rs.some((r) => r.type === 'error')).toBe(false);
    expect(last(await send(h, { type: 'detectTask', target: 'label' })).type).toBe('taskDetected');
  }, 60_000);

  it('cancel during finishing produces cancelled, and a later train works', async () => {
    const h = make({ budgetMs: 1500 });
    await loaded(h);
    let sent = false;
    const rs = await send(h, TRAIN, (r) => {
      if (!sent && r.type === 'progress' && r.progress.phase === 'finishing') {
        sent = true;
        void h.handle({ type: 'cancel', phase: 'finishing' }, () => {});
      }
    });
    expect(sent).toBe(true);
    expect(last(rs)).toEqual({ type: 'cancelled' });
    expect(last(await send(h, TRAIN)).type).toBe('trained');
  }, 60_000);

  it('a stop meant for tuning that arrives while finishing is ignored, and the run completes', async () => {
    const h = make({ budgetMs: 1500 });
    await loaded(h);
    let sent = false;
    const rs = await send(h, TRAIN, (r) => {
      if (!sent && r.type === 'progress' && r.progress.phase === 'finishing') {
        sent = true;
        void h.handle({ type: 'cancel', phase: 'tuning' }, () => {});
      }
    });
    expect(sent).toBe(true);
    const t = last(rs);
    if (t.type !== 'trained') throw new Error(JSON.stringify(t));
    expect(t.models.filter((m) => !m.blend)).toHaveLength(2);
  }, 60_000);

  it('other requests during training get a non-fatal error', async () => {
    const h = make({ budgetMs: 120_000 });
    await loaded(h);
    const during: Response[] = [];
    let sent = false;
    const rs = await send(h, TRAIN, (r) => {
      if (!sent && r.type === 'progress') {
        sent = true;
        void h.handle({ type: 'detectTask', target: 'label' }, (x) => during.push(x))
          .then(() => h.handle({ type: 'cancel', phase: 'tuning' }, () => {}));
      }
    });
    expect(expectError(during, false)).toBe('training is in progress');
    expect(['trained', 'cancelled']).toContain(last(rs).type);
  }, 60_000);

  it('cancel with nothing running does nothing', async () => {
    const h = make();
    expect(await send(h, { type: 'cancel', phase: 'tuning' })).toEqual([]);
    expect(await send(h, { type: 'cancel', phase: 'finishing' })).toEqual([]);
  });
});

describe('Handlers: fatal errors', () => {
  const MEMORY = /too large for the browser's memory/;

  function throwingEngine(err: () => unknown): () => Promise<Engine> {
    const fail = () => {
      throw err();
    };
    const e: Engine = { version: () => 'x', createDataset: fail, createBooster: fail, loadBooster: fail };
    return () => Promise.resolve(e);
  }

  it.each([
    ['Cannot enlarge memory arrays', () => new Error('Cannot enlarge memory arrays to size 1')],
    ['memory access out of bounds', () => new Error('memory access out of bounds')],
    ['WASM out of memory (EngineError)', async () => new (await import('../../src/engine/engine')).EngineError('WASM out of memory')],
    ['std::bad_alloc (EngineError)', async () => new (await import('../../src/engine/engine')).EngineError('std::bad_alloc')],
  ])('%s is fatal and says the data is too large', async (_name, mk) => {
    const err = await mk();
    const h = make({ engine: throwingEngine(() => err) });
    await loaded(h);
    const msg = expectError(await send(h, TRAIN), true);
    expect(msg).toMatch(MEMORY);
    expect(msg).toBe("This data is too large for the browser's memory. Try fewer rows or columns.");
  });

  it('a WebAssembly.RuntimeError is fatal (memory message)', async () => {
    const h = make({ engine: throwingEngine(() => new WebAssembly.RuntimeError('unreachable')) });
    await loaded(h);
    expect(expectError(await send(h, TRAIN), true)).toMatch(MEMORY);
  });

  it('an unexpected exception is fatal with a generic message that includes the original', async () => {
    const h = make({ engine: throwingEngine(() => new TypeError('boom at line 3')) });
    await loaded(h);
    const msg = expectError(await send(h, TRAIN), true);
    expect(msg).toContain('boom at line 3');
    expect(msg).not.toMatch(MEMORY);
  });

  it('a non-memory EngineError is not fatal', async () => {
    const { EngineError } = await import('../../src/engine/engine');
    const h = make({ engine: () => Promise.reject(new EngineError('Could not load the WASM engine (x).')) });
    await loaded(h);
    expect(expectError(await send(h, TRAIN), false)).toMatch(/Could not load the WASM engine/);
  });
});

describe('engine prefetch', () => {
  it('starts loading the engine when a file is opened, and training reuses that one load', async () => {
    let loads = 0;
    const h = make({ engine: () => { loads++; return realEngine(); } });
    await send(h, { type: 'loadCsv', file: new File([binaryCsv(200)], 'd.csv') });
    expect(loads).toBe(1);
    const rs = await send(h, TRAIN);
    expect(last(rs).type).not.toBe('error');
    expect(loads).toBe(1);
  });
});
