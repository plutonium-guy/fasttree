// The model's answers next to the true ones, on rows it had not seen.
import type { HoldoutCheck } from '../tuner/metrics';
import { plainNumber } from './state';

const SIZE = 300;
const PAD = { left: 68, right: 12, top: 12, bottom: 40 };

/** Number answers: every dot is a row; the closer to the line, the better the guess. */
function Points({ check, target }: { check: Extract<HoldoutCheck, { kind: 'points' }>; target: string }) {
  const n = check.actual.length;
  if (n === 0) return null;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    lo = Math.min(lo, check.actual[i]!, check.predicted[i]!);
    hi = Math.max(hi, check.actual[i]!, check.predicted[i]!);
  }
  if (hi === lo) hi = lo + 1;
  const w = SIZE - PAD.left - PAD.right;
  const h = SIZE - PAD.top - PAD.bottom;
  const x = (v: number) => PAD.left + ((v - lo) / (hi - lo)) * w;
  const y = (v: number) => PAD.top + h - ((v - lo) / (hi - lo)) * h;
  const ticks = [lo, (lo + hi) / 2, hi];
  return (
    <figure class="check" data-testid="check-chart">
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label={`Predicted against actual ${target} for ${n} rows the model had not seen. Dots near the diagonal line were predicted well.`}>
        {ticks.map((t) => (
          <g key={t}>
            <line class="check-grid" x1={PAD.left} x2={PAD.left + w} y1={y(t)} y2={y(t)} />
            <text class="check-tick" x={PAD.left - 6} y={y(t)} text-anchor="end" dominant-baseline="middle">
              {plainNumber(t)}
            </text>
            <text class="check-tick" x={x(t)} y={PAD.top + h + 14} text-anchor={t === lo ? 'start' : t === hi ? 'end' : 'middle'}>
              {plainNumber(t)}
            </text>
          </g>
        ))}
        <line class="check-exact" x1={x(lo)} y1={y(lo)} x2={x(hi)} y2={y(hi)} />
        {check.actual.map((a, i) => (
          <circle key={i} class="check-dot" cx={x(a)} cy={y(check.predicted[i]!)} r={4}>
            <title>{`actual ${plainNumber(a)}, predicted ${plainNumber(check.predicted[i]!)}`}</title>
          </circle>
        ))}
        <text class="check-axis" x={PAD.left + w / 2} y={SIZE - 6} text-anchor="middle">
          actual {target}
        </text>
        <text class="check-axis" transform={`translate(11 ${PAD.top + h / 2}) rotate(-90)`} text-anchor="middle">
          predicted
        </text>
      </svg>
      <figcaption class="hint">
        Each dot is a row the model had not seen{n >= 400 ? ' (a sample of them)' : ''}. A dot on the line was predicted exactly;
        the further from the line, the bigger the miss.
      </figcaption>
      <Misses actual={check.actual} predicted={check.predicted} />
    </figure>
  );
}

const MISS_BINS = 15;

/** How far off the guesses were: too low on the left, too high on the right. */
function Misses({ actual, predicted }: { actual: number[]; predicted: number[] }) {
  const diffs = predicted.map((p, i) => p - actual[i]!);
  const sorted = [...diffs].map(Math.abs).sort((a, b) => a - b);
  const reach = sorted[Math.min(sorted.length - 1, Math.round(0.98 * (sorted.length - 1)))] ?? 0;
  if (!(reach > 0)) return null;
  const counts = new Array<number>(MISS_BINS).fill(0);
  for (const d of diffs) counts[Math.min(MISS_BINS - 1, Math.max(0, Math.floor(((d + reach) / (2 * reach)) * MISS_BINS)))]!++;
  const top = Math.max(...counts);
  const w = SIZE - PAD.left - PAD.right;
  const h = 90;
  const bw = w / MISS_BINS;
  const step = (2 * reach) / MISS_BINS;
  return (
    <div class="misses" data-testid="miss-chart">
      <svg viewBox={`0 0 ${SIZE} ${h + 34}`} role="img" aria-label={`How far off the guesses were, from ${plainNumber(reach)} too low to ${plainNumber(reach)} too high. Most rows should sit near the middle.`}>
        {counts.map((c, i) => (
          <rect key={i} class="chart-bar" x={PAD.left + i * bw + 1} width={bw - 2} y={4 + h - (c / top) * h} height={(c / top) * h} rx={2}>
            <title>{`${plainNumber(-reach + i * step)} to ${plainNumber(-reach + (i + 1) * step)}: ${c} rows`}</title>
          </rect>
        ))}
        <line class="check-exact" x1={PAD.left + w / 2} x2={PAD.left + w / 2} y1={0} y2={h + 4} />
        <text class="check-tick" x={PAD.left} y={h + 18} text-anchor="start">
          {plainNumber(reach)} too low
        </text>
        <text class="check-tick" x={PAD.left + w / 2} y={h + 18} text-anchor="middle">
          exact
        </text>
        <text class="check-tick" x={PAD.left + w} y={h + 18} text-anchor="end">
          {plainNumber(reach)} too high
        </text>
      </svg>
      <p class="hint">How far off the guesses were. A tall middle means most were close.</p>
    </div>
  );
}

/** Class answers: for each true answer, how many of its rows the model got right. */
function Table({ check, labels }: { check: Extract<HoldoutCheck, { kind: 'table' }>; labels: string[] }) {
  const rows = check.counts
    .map((row, k) => {
      const total = row.reduce((a, b) => a + b, 0);
      let wrongAs = -1;
      row.forEach((c, j) => {
        if (j !== k && c > 0 && (wrongAs < 0 || c > row[wrongAs]!)) wrongAs = j;
      });
      return { label: labels[k] ?? String(k), total, right: row[k] ?? 0, wrongAs: wrongAs < 0 ? null : (labels[wrongAs] ?? String(wrongAs)) };
    })
    .filter((r) => r.total > 0)
    .sort((a, b) => b.total - a.total);
  const shown = rows.slice(0, 8);
  return (
    <div class="check" data-testid="check-chart">
      <ul class="check-classes">
        {shown.map((r) => (
          <li key={r.label}>
            <span class="check-class" title={r.label}>
              {r.label}
            </span>
            <span class="importance-track" aria-hidden="true">
              <span class="importance-bar" style={{ width: `${((r.right / r.total) * 100).toFixed(1)}%` }} />
            </span>
            <span class="check-count">
              {r.right.toLocaleString('en-US')} of {r.total.toLocaleString('en-US')} right
              {r.wrongAs !== null && r.right < r.total ? `; most misses were called “${r.wrongAs}”` : ''}
            </span>
          </li>
        ))}
      </ul>
      <p class="hint">
        Rows the model had not seen, grouped by their true answer.
        {rows.length > shown.length ? ` The ${shown.length} most common answers are shown.` : ''}
      </p>
    </div>
  );
}

export function CheckChart({ check, target, labels }: { check: HoldoutCheck; target: string; labels: string[] }) {
  return check.kind === 'points' ? <Points check={check} target={target} /> : <Table check={check} labels={labels} />;
}
