// Every attempt of the search: the best score falling over time, and one row per attempt.
import type { Attempt } from '../tuner/tune';
import { formatNumber } from './state';
import { useChartWidth } from './chartWidth';

const NAMES = { xgboost: 'XGBoost', lightgbm: 'LightGBM' } as const;
const H = 150;
const PAD = { left: 56, right: 14, top: 12, bottom: 24 };
const ROWS = 12;

/** Dots for attempts that ran to the end, a stepped line for the best so far. */
export function ScoreLine({ attempts, metric }: { attempts: Attempt[]; metric: string }) {
  const W = useChartWidth();
  // Several train at once, so they do not end in the order they began.
  const done = attempts.filter((a) => a.state === 'done' && Number.isFinite(a.value)).sort((a, b) => a.n - b.n);
  if (done.length < 2) return null;
  const values = done.map((a) => a.value);
  const lo = Math.min(...values);
  // One wild attempt would flatten the rest: the scale ends where most of them lie.
  const sorted = [...values].sort((a, b) => a - b);
  const high = sorted[Math.floor((sorted.length - 1) * 0.8)]!;
  const hi = high > lo ? high + (high - lo) * 0.15 : lo + (Math.abs(lo) || 1) * 0.01;
  const first = done[0]!.n;
  const last = Math.max(first + 1, done.at(-1)!.n);
  const x = (n: number) => PAD.left + ((n - first) / (last - first)) * (W - PAD.left - PAD.right);
  const y = (v: number) => PAD.top + (1 - (Math.min(v, hi) - lo) / (hi - lo)) * (H - PAD.top - PAD.bottom);
  let best = Infinity;
  let path = '';
  for (const a of done) {
    const before = best;
    best = Math.min(best, a.value);
    path += path === '' ? `M${x(a.n).toFixed(1)} ${y(best).toFixed(1)}` : `L${x(a.n).toFixed(1)} ${y(before).toFixed(1)}L${x(a.n).toFixed(1)} ${y(best).toFixed(1)}`;
  }
  return (
    <figure class="time-chart" data-testid="score-line">
      <figcaption class="hint">{metric} of each attempt, and the best so far. Lower is better.</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${metric} over ${done.length} attempts; the best is ${formatNumber(lo)}.`}>
        {[lo, (lo + hi) / 2, hi].map((t) => (
          <g key={t}>
            <line class="check-grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
            <text class="check-tick" x={PAD.left - 6} y={y(t)} text-anchor="end" dominant-baseline="middle">{formatNumber(t)}</text>
          </g>
        ))}
        {done.map((a) => (
          <circle key={a.n} class="attempt-dot" cx={x(a.n)} cy={y(a.value)} r={a.value > hi ? 2 : 3}>
            <title>{`attempt ${a.n}, ${NAMES[a.engine]}: ${formatNumber(a.value)}`}</title>
          </circle>
        ))}
        <path class="time-line is-best" d={path} />
        <text class="check-tick" x={PAD.left} y={H - 6}>attempt {first}</text>
        <text class="check-tick" x={W - PAD.right} y={H - 6} text-anchor="end">{last}</text>
      </svg>
    </figure>
  );
}

const SHORT: Record<string, string> = { learning_rate: 'rate', eta: 'rate', max_depth: 'depth', num_leaves: 'leaves', min_child_weight: 'min weight', min_data_in_leaf: 'min rows' };
const settings = (a: Attempt): string =>
  Object.entries(a.params).filter(([k]) => k in SHORT).map(([k, v]) => `${SHORT[k]} ${formatNumber(v)}`).join(', ');
const all = (a: Attempt): string => Object.entries(a.params).map(([k, v]) => `${k} ${formatNumber(v)}`).join('\n');

/** `live`: the newest first, as they come in; else the best first. */
export function AttemptTable({ attempts, metric, live }: { attempts: Attempt[]; metric: string; live: boolean }) {
  if (attempts.length === 0) return null;
  const ok = attempts.filter((a) => a.state === 'done' && Number.isFinite(a.value));
  const best = ok.reduce<Attempt | null>((b, a) => (b === null || a.value < b.value ? a : b), null);
  const newest = [...attempts].reverse().slice(0, ROWS);
  const rows = live ? (best && !newest.includes(best) ? [best, ...newest] : newest) : [...ok].sort((a, b) => a.value - b.value).slice(0, 25);
  return (
    <div class="table-wrap">
      <table class="check-table attempts" data-testid="attempts">
        <thead>
          <tr>
            <th scope="col">Attempt</th>
            <th scope="col" class="is-text">Library</th>
            <th scope="col" class="is-text">Settings</th>
            <th scope="col">Trees</th>
            <th scope="col">{metric}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((a) => (
            <tr key={a.n} class={a === best ? 'is-best' : a.state !== 'done' ? 'is-off' : ''}>
              <th scope="row">{a.n}</th>
              <td class="is-text">{NAMES[a.engine]}</td>
              <td class="is-text" title={all(a)}>{settings(a)}</td>
              <td>{a.rounds}</td>
              <td>
                {a.state !== 'done' ? 'given up early' : formatNumber(a.value)}
                {a === best && <strong> best</strong>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
