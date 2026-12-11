import type { Rng } from './rng';
import type { ParamSpec, Params } from './spaces';

export interface FinishedTrial {
  params: Params;
  /** lower is better */
  value: number;
  /** metric after each round; curve[i] is the value after round i+1 */
  curve: number[];
}

const MIN_HISTORY = 10;
const N_CANDIDATES = 24;
const MIN_BW = 0.05;

const clip = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

/** Value -> [0,1] in (log-)transformed space. History values are clipped into bounds first. */
function toUnit(s: ParamSpec, v: number): number {
  const x = clip(Number.isFinite(v) ? v : s.low, s.low, s.high);
  if (s.high === s.low) return 0.5;
  if (s.log) return (Math.log(x) - Math.log(s.low)) / (Math.log(s.high) - Math.log(s.low));
  return (x - s.low) / (s.high - s.low);
}

function fromUnit(s: ParamSpec, u: number): number {
  const c = clip(u, 0, 1);
  let x = s.log ? Math.exp(Math.log(s.low) + c * (Math.log(s.high) - Math.log(s.low))) : s.low + c * (s.high - s.low);
  if (s.type === 'int') x = Math.round(x);
  return clip(x, s.low, s.high);
}

/** Parzen estimator on [0,1]: Gaussians at points plus a uniform prior component. */
class Parzen {
  private bw: number;
  constructor(private pts: number[]) {
    this.bw = Math.max(1 / Math.max(pts.length, 1), MIN_BW);
  }
  sample(rng: Rng): number {
    const k = rng.int(this.pts.length + 1);
    if (k === this.pts.length) return rng.next();
    return clip(this.pts[k]! + rng.normal() * this.bw, 0, 1);
  }
  logPdf(u: number): number {
    const n = this.pts.length + 1;
    let sum = 1; // uniform prior density on [0,1]
    const norm = 1 / (this.bw * Math.sqrt(2 * Math.PI));
    for (const p of this.pts) {
      const z = (u - p) / this.bw;
      sum += norm * Math.exp(-0.5 * z * z);
    }
    return Math.log(sum / n);
  }
}

export function suggest(space: ParamSpec[], history: FinishedTrial[], rng: Rng): Params {
  const out: Params = {};
  if (history.length < MIN_HISTORY) {
    for (const s of space) out[s.name] = fromUnit(s, rng.next());
    return out;
  }
  const sorted = history.map((t, i) => ({ t, i })).sort((a, b) => a.t.value - b.t.value || a.i - b.i);
  const nGood = Math.max(1, Math.ceil(0.2 * sorted.length));
  const good = sorted.slice(0, nGood).map((e) => e.t);
  const bad = sorted.slice(nGood).map((e) => e.t);

  const models = space.map((s) => ({
    s,
    l: new Parzen(good.map((t) => toUnit(s, t.params[s.name] ?? s.low))),
    g: new Parzen(bad.map((t) => toUnit(s, t.params[s.name] ?? s.low))),
  }));

  let best: number[] | null = null;
  let bestScore = -Infinity;
  for (let c = 0; c < N_CANDIDATES; c++) {
    const us = models.map((m) => m.l.sample(rng));
    let score = 0;
    models.forEach((m, j) => {
      score += m.l.logPdf(us[j]!) - m.g.logPdf(us[j]!);
    });
    if (best === null || score > bestScore) {
      best = us;
      bestScore = score;
    }
  }
  models.forEach((m, j) => {
    out[m.s.name] = fromUnit(m.s, best![j]!);
  });
  return out;
}
