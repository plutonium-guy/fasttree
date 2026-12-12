// Not part of `npm test`. Run with `npm run export-models`: trains a few whole models through the
// page's own worker code and writes each as the Python project the page offers, with new rows and
// the page's own answers, for scripts/python_projects.py to compare.
import { unzipSync } from 'fflate';
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { it } from 'vitest';
import { loadEngine } from '../src/engine/engine';
import { pythonProject } from '../src/model/python';
import { NO_RECIPE, type Recipe } from '../src/data/recipe';
import { Rng } from '../src/tuner/rng';
import { Handlers } from '../src/worker/handlers';
import type { Request, Response } from '../src/worker/protocol';

const OUT = join(dirname(fileURLToPath(import.meta.url)), 'out', 'projects');
type Train = Omit<Extract<Request, { type: 'train' }>, 'type' | 'effort'>;

const rng = new Rng(3);
const CITY = ['Oslo', 'Zürich', 'São Paulo', 'Lyon'];
function sales(n: number, withAnswer: boolean): string {
  const out = ['Datum;Preis;m2;Stadt;Text' + (withAnswer ? ';Wert;Klasse;Art;Marken' : '')];
  for (let i = 0; i < n; i++) {
    const [p, m, c] = [rng.next() * 900 + 1, rng.next() * 90 + 10, rng.int(4)];
    const v = p / m + c + rng.normal() * 0.2;
    const marks = [p > 450 && 'rot', m > 50 && 'blau', c === 1 && 'grün'].filter(Boolean).join('|');
    const day = new Date(Date.UTC(2022, 0, 1 + Math.floor(rng.next() * 700)));
    const own = `${day.getUTCDate()}.${day.getUTCMonth() + 1}.${day.getUTCFullYear()};${i % 23 === 4 ? 'n/a' : p.toFixed(2).replace('.', ',')};${m.toFixed(1).replace('.', ',')};${i % 31 === 7 ? 'Neu' : CITY[c]};"gut ${'sehr '.repeat(i % 4)}schön"`;
    out.push(withAnswer ? `${own};${v.toFixed(3).replace('.', ',')};${v > 8 ? 'ja' : 'nein'};${v > 12 ? 'A' : v > 5 ? 'B' : 'C'};${marks}` : own);
  }
  return out.join('\n');
}
function history(n: number, skipWeekends: boolean, from = 0): string {
  const out = ['day,shop,price,sold'];
  for (const shop of ['north', 'south']) {
    let level = shop === 'north' ? 100 : 40;
    for (let i = 0; i < n; i++) {
      const d = new Date(Date.UTC(2021, 0, 1) + i * 86_400_000);
      level *= 1.001 + rng.normal() * 0.01;
      const wd = d.getUTCDay();
      if ((skipWeekends && (wd === 0 || wd === 6)) || (i % 37 === 5 && i < n - 9) || i < from) continue;
      out.push(`${d.toISOString().slice(0, 10)},${shop},${(5 + (i % 6)).toFixed(1)},${(level + (wd === 5 ? 20 : 0)).toFixed(2)}`);
    }
  }
  return out.join('\n');
}
const num = (name: string) => ({ name, kind: 'numeric' as const });
const cat = (name: string) => ({ name, kind: 'categorical' as const });
const made: Recipe['made'] = [{ name: 'Preis / m2', kind: 'ratio', a: 'Preis', b: 'm2' }, { name: 'Text (words)', kind: 'words', a: 'Text' }];
const FEATURES = [num('Preis'), num('m2'), cat('Stadt'), num('Preis / m2'), num('Text (words)'), num('Datum (year)'), num('Datum (month)'), num('Datum (weekday)')];
const DAYS = ['year', 'month', 'day', 'weekday'].map((p) => num(`day (${p})`));

const CASES: { name: string; data: () => string; ask: (() => string) | null; train: Train; made?: boolean }[] = [
  { name: 'number', data: () => sales(900, true), ask: () => sales(120, false), made: true, train: { target: 'Wert', task: 'regression', features: FEATURES } },
  { name: 'two', data: () => sales(900, true), ask: () => sales(120, false), made: true, train: { target: 'Klasse', task: 'binary', features: FEATURES, balance: true } },
  { name: 'several', data: () => sales(900, true), ask: () => sales(120, false), made: true, train: { target: 'Art', task: 'multiclass', features: FEATURES } },
  { name: 'labels', data: () => sales(900, true), ask: () => sales(120, false), made: true, train: { target: 'Marken', task: 'multilabel', features: FEATURES } },
  { name: 'forecast', data: () => history(500, false), ask: () => history(560, false, 100), train: { target: 'sold', task: 'regression', features: [num('price'), ...DAYS], forecast: { date: 'day', series: 'shop', horizon: 9, known: ['price'], holidays: 'US' } } },
  { name: 'workdays', data: () => history(700, true), ask: () => history(760, true), train: { target: 'sold', task: 'regression', features: DAYS, forecast: { date: 'day', series: 'shop', horizon: 4 } } },
  { name: 'zero', data: () => history(500, false), ask: () => history(530, false), train: { target: 'sold', task: 'regression', features: [], forecast: { date: 'day', series: 'shop', horizon: 3, fill: 'zero' } } },
  { name: 'direction', data: () => history(600, false), ask: () => history(640, false), train: { target: 'sold', task: 'binary', features: DAYS, forecast: { date: 'day', series: 'shop', horizon: 5, what: 'direction' } } },
  { name: 'swing', data: () => history(600, false), ask: () => history(640, false), train: { target: 'sold', task: 'regression', features: DAYS, forecast: { date: 'day', series: 'shop', horizon: 5, what: 'swing' } } },
];

it('exports whole models as Python projects', async () => {
  rmSync(OUT, { recursive: true, force: true });
  const engine = loadEngine({ quiet: true });
  for (const c of CASES) {
    const h = new Handlers({ loadEngine: () => engine, now: () => performance.now(), yieldToEvents: () => new Promise((r) => setTimeout(r, 0)), budgetMs: 4000 });
    const send = async (req: Request): Promise<Response> => {
      let last: Response | null = null;
      await h.handle(req, (r) => (last = r));
      if (!last || (last as Response).type === 'error') throw new Error(`${c.name}: ${JSON.stringify(last)}`);
      return last;
    };
    const ask = c.ask!();
    await send({ type: 'loadCsv', file: new File([c.data()], 'data.csv'), recipe: { ...NO_RECIPE, made: c.made ? made : [] } });
    const trained = await send({ type: 'train', effort: 'quick', ...c.train });
    if (trained.type !== 'trained') throw new Error(c.name);
    for (const [i, m] of trained.models.entries()) {
      const dir = join(OUT, `${c.name}-${i}${m.blend ? '-mix' : ''}`);
      mkdirSync(dir, { recursive: true });
      for (const [name, bytes] of Object.entries(unzipSync(pythonProject(m).bytes))) writeFileSync(join(dir, name), bytes);
      const p = await send({ type: c.train.forecast ? 'forecast' : 'predict', modelIndex: i, file: new File([ask], 'new.csv') } as Request);
      if (p.type !== 'predicted') throw new Error(c.name);
      writeFileSync(join(dir, 'new.csv'), ask);
      writeFileSync(join(dir, 'expected.csv'), p.result.csv);
    }
  }
}, 600_000);
