// How the answer would change if one column moved and everything else stayed as typed.
import type { WhatIf } from '../model/predict';
import { plainNumber } from './state';
import { useChartWidth } from './chartWidth';

const H = 220;
const PAD = { left: 62, right: 16, top: 14, bottom: 38 };

/** `pick`: the answer followed, where there are several. */
export function WhatIfChart({ curve, chance, pick, target }: { curve: WhatIf; /** The values are chances. */ chance: boolean; pick: string | null; target: string }) {
  const W = useChartWidth();
  const line = curve.lines.find((l) => l.label === pick) ?? curve.lines[0];
  if (!line) return null;
  const show = (v: number): string => (chance ? `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%` : plainNumber(v));
  const what = chance ? `chance of “${line.label}”` : target;
  if (!curve.numeric) {
    const top = Math.max(...line.values.map(Math.abs), 0) || 1;
    return (
      <div data-testid="whatif-chart">
        <p class="hint">{what}, for each “{curve.column}”</p>
        <ul class="chart-bars">
          {curve.at.map((v, i) => (
            <li key={v} class={v === curve.now ? 'is-now' : ''}>
              <span class="chart-bar-name" title={v}>{v === '' ? '(empty)' : v}</span>
              <span class="importance-track" aria-hidden="true"><span class="chart-bar-fill" style={{ width: `${((Math.abs(line.values[i]!) / top) * 100).toFixed(1)}%` }} /></span>
              <span class="chart-bar-value">{show(line.values[i]!)}</span>
            </li>
          ))}
        </ul>
      </div>
    );
  }
  const xs = curve.at.map(Number);
  const [x0, x1] = [xs[0]!, xs.at(-1)!];
  let lo = Math.min(...line.values);
  let hi = Math.max(...line.values);
  if (hi - lo < (Math.abs(hi) || 1) * 1e-6) [lo, hi] = [lo - (Math.abs(lo) || 1) * 0.05, hi + (Math.abs(hi) || 1) * 0.05];
  const x = (v: number) => PAD.left + ((v - x0) / (x1 - x0 || 1)) * (W - PAD.left - PAD.right);
  const y = (v: number) => PAD.top + (1 - (v - lo) / (hi - lo)) * (H - PAD.top - PAD.bottom);
  const now = Number(curve.now.replace(',', '.'));
  const near = curve.now !== '' && Number.isFinite(now) && now >= x0 && now <= x1 ? xs.reduce((b, v, i) => (Math.abs(v - now) < Math.abs(xs[b]! - now) ? i : b), 0) : null;
  return (
    <figure class="time-chart" data-testid="whatif-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${what} as ${curve.column} goes from ${plainNumber(x0)} to ${plainNumber(x1)}: from ${show(line.values[0]!)} to ${show(line.values.at(-1)!)}.`}>
        {[lo, (lo + hi) / 2, hi].map((t) => (
          <g key={t}>
            <line class="check-grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
            <text class="check-tick" x={PAD.left - 6} y={y(t)} text-anchor="end" dominant-baseline="middle">{show(t)}</text>
          </g>
        ))}
        {near !== null && <line class="check-exact" x1={x(now)} x2={x(now)} y1={PAD.top} y2={H - PAD.bottom} />}
        <path class="time-line is-forecast" d={xs.map((v, i) => `${i === 0 ? 'M' : 'L'}${x(v).toFixed(1)} ${y(line.values[i]!).toFixed(1)}`).join('')} />
        {xs.map((v, i) => (
          <circle key={v} class={i === near ? 'now-dot' : 'time-dot'} cx={x(v)} cy={y(line.values[i]!)} r={i === near ? 5 : 8}>
            <title>{`${curve.column} ${plainNumber(v)}: ${show(line.values[i]!)}`}</title>
          </circle>
        ))}
        <text class="check-tick" x={PAD.left} y={H - 22}>{plainNumber(x0)}</text>
        <text class="check-tick" x={W - PAD.right} y={H - 22} text-anchor="end">{plainNumber(x1)}</text>
        <text class="check-axis" x={(W + PAD.left) / 2} y={H - 6} text-anchor="middle">{curve.column}</text>
      </svg>
      <figcaption class="hint">{what}, with every other value as typed above. This is what the model says, not proof that moving it causes the change.</figcaption>
    </figure>
  );
}
