// The `repeatable` option of a train request reaches the plan: at most 4 cores while searching, at most 4 threads to finish.
import { describe, expect, it } from 'vitest';
import { loadEngine } from '../../src/engine/engine';
import type { Engine } from '../../src/engine/engine';
import { Handlers } from '../../src/worker/handlers';
import type { Request, Response } from '../../src/worker/protocol';

function csv(rows: number): string {
  let a = 7;
  const r = () => ((a = (Math.imul(a, 1664525) + 1013904223) >>> 0) / 4294967296);
  const head = Array.from({ length: 19 }, (_, i) => `x${i}`).concat('y').join(',');
  const lines = [head];
  for (let i = 0; i < rows; i++) {
    const x = Array.from({ length: 19 }, () => r());
    lines.push([...x.map((v) => v.toFixed(3)), (x[0]! * 3 + x[1]!).toFixed(3)].join(','));
  }
  return lines.join('\n');
}

/** Thread counts the handlers ask for, on an engine that says it has 12 threads. */
async function threadCalls(repeatable: boolean): Promise<number[]> {
  const calls: number[] = [];
  const real = await loadEngine({ quiet: true });
  const engine: Engine = Object.assign(Object.create(real), { maxThreads: () => 12, setThreads: (n: number) => { calls.push(n); return n; } });
  const h = new Handlers({ loadEngine: async () => engine, now: () => performance.now(), yieldToEvents: () => new Promise<void>((r) => setTimeout(r, 0)), budgetMs: 1500, cores: 12 });
  const out: Response[] = [];
  const post = (r: Response) => { out.push(r); };
  await h.handle({ type: 'loadCsv', file: new File([csv(25_000)], 'd.csv', { type: 'text/csv' }) }, post);
  const features = Array.from({ length: 19 }, (_, i) => ({ name: `x${i}`, kind: 'numeric' as const }));
  const req: Request = { type: 'train', target: 'y', task: 'regression', features, effort: 'quick', ...(repeatable ? { repeatable: true } : {}) };
  await h.handle(req, post);
  expect(out.at(-1)?.type).toBe('trained');
  return calls;
}

describe('repeatable training', () => {
  it('plans 3 threads while searching when asked (4 cores minus one)', async () => {
    const calls = await threadCalls(true);
    expect(calls[0]).toBe(3);
    expect(calls[1]).toBe(4);
  }, 60_000);
  it('uses every core by default', async () => {
    const calls = await threadCalls(false);
    expect(calls[0]).toBe(4);
    expect(calls[1]).toBe(4);
  }, 60_000);
});
