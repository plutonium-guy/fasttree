// Accuracy benchmark: runs the real train path (Handlers 'train': tune + finish) on a few datasets with
// a fixed time budget and seed, and prints the held-out scores as JSON.
//   npm run quality            (QUALITY_BUDGET_MS=30000 by default; QUALITY_OUT=file writes the JSON there)
// The same file runs unchanged on an older checkout to compare.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { loadEngine } from '../src/engine/engine';
import { Handlers } from '../src/worker/handlers';
import type { Request, Response } from '../src/worker/protocol';
import type { Task } from '../src/types';

const HERE = dirname(fileURLToPath(import.meta.url));
// Iris.csv is in the repo. train.csv (house prices) and the bitcoin file are not: they are read from
// QUALITY_DATA_DIR (default: the repo root, one level above web/), and a dataset whose file is missing is skipped.
const DATA_DIR = resolve(process.env.QUALITY_DATA_DIR ?? join(HERE, '..', '..'));
const BUDGET = Number(process.env.QUALITY_BUDGET_MS ?? 30_000);

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}

/** 100,000 rows, 12 numeric columns and one of 5 kinds; a bumpy answer with noise. */
function synthetic(): string {
  const r = lcg(11);
  const lines = [Array.from({ length: 12 }, (_, i) => `x${i}`).concat(['kind', 'y']).join(',')];
  for (let i = 0; i < 100_000; i++) {
    const x = Array.from({ length: 12 }, () => r() * 10 - 5);
    const k = Math.floor(r() * 5);
    const y = 3 * Math.sin(x[0]!) + x[1]! * x[2]! * 0.4 + (x[3]! > 1 ? 4 : 0) + Math.abs(x[4]!) + k * 1.5 + 0.5 * x[5]! + (r() - 0.5) * 3;
    lines.push([...x.map((v) => v.toFixed(3)), `k${k}`, y.toFixed(3)].join(','));
  }
  return lines.join('\n');
}

interface Case { name: string; text: () => string; path?: string; target: string; task: Task; drop?: string[] }
const file = (dir: string, n: string) => ({ path: join(dir, n), text: () => readFileSync(join(dir, n), 'utf8') });
const CASES: Case[] = [
  { name: 'bitcoin', ...file(DATA_DIR, 'bitcoin_2010-07-27_2024-04-25.csv'), target: 'Close', task: 'regression' },
  { name: 'iris', ...file(join(HERE, 'data'), 'Iris.csv'), target: 'Species', task: 'multiclass', drop: ['Id'] },
  { name: 'houses', ...file(DATA_DIR, 'train.csv'), target: 'SalePrice', task: 'regression', drop: ['Id'] },
  { name: 'synthetic100k', text: synthetic, target: 'y', task: 'regression' },
];

async function run(c: Case): Promise<Record<string, unknown>> {
  const h = new Handlers({ loadEngine: () => loadEngine({ quiet: true }), now: () => performance.now(), yieldToEvents: () => new Promise<void>((r) => setTimeout(r, 0)), budgetMs: BUDGET });
  const out: Response[] = [];
  const post = (r: Response) => { out.push(r); };
  await h.handle({ type: 'loadCsv', file: new File([c.text()], `${c.name}.csv`, { type: 'text/csv' }) }, post);
  const loaded = out.find((r) => r.type === 'csvLoaded');
  if (!loaded || loaded.type !== 'csvLoaded') throw new Error(`load failed: ${JSON.stringify(out.at(-1)).slice(0, 200)}`);
  const features = loaded.columns
    .filter((col) => col.name !== c.target && !(c.drop ?? []).includes(col.name) && col.kind !== 'skip')
    .map((col) => ({ name: col.name, kind: col.kind as 'numeric' | 'categorical' }));
  const req: Request = { type: 'train', target: c.target, task: c.task, features, effort: 'quick' };
  out.length = 0;
  const t0 = performance.now();
  await h.handle(req, post);
  const secs = (performance.now() - t0) / 1000;
  const done = out.find((r) => r.type === 'trained');
  if (!done || done.type !== 'trained') throw new Error(`train failed: ${JSON.stringify(out.at(-1)).slice(0, 300)}`);
  const best = done.results[0]!;
  return { rows: loaded.rows, engine: best.engine, trials: best.trials, rounds: best.rounds, secs: Math.round(secs), scores: best.scores };
}

describe('quality benchmark', () => {
  it('prints held-out scores', async () => {
    const result: Record<string, unknown> = { budgetMs: BUDGET };
    const only = process.env.QUALITY_ONLY?.split(',');
    for (const c of CASES) {
      if (only && !only.includes(c.name)) continue;
      if (c.path && !existsSync(c.path)) { console.log(`skipping ${c.name}: ${c.path} not found (set QUALITY_DATA_DIR)`); continue; }
      result[c.name] = await run(c);
    }
    const text = JSON.stringify(result, null, 1);
    if (process.env.QUALITY_OUT) writeFileSync(process.env.QUALITY_OUT, text);
    console.log(text);
    expect(Object.keys(result).length).toBeGreaterThan(0);
  });
});
