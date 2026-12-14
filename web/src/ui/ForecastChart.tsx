// Lines over time: the held-back end of the history against what was forecast for it, and the
// end of a history with the forecast that follows.
import type { ForecastView } from '../model/predict';
import type { HoldoutCheck } from '../tuner/metrics';
import { plainNumber } from './state';
import { useChartWidth } from './chartWidth';

const H = 260;
const PAD = { left: 64, right: 16, top: 12, bottom: 34 };

interface Line { name: string; cls: string; points: { x: number; y: number; title: string }[] }

/** Shared drawing: lines on one value axis, dates along the bottom. `n` positions across. */
function Lines({ lines, n, labels, band, label, testid }: {
  lines: Line[]; n: number; labels: { at: number; text: string }[]; band?: { x: number; low: number; high: number }[]; label: string; testid: string;
}) {
  const W = useChartWidth();
  let lo = Infinity;
  let hi = -Infinity;
  for (const l of lines) for (const p of l.points) { lo = Math.min(lo, p.y); hi = Math.max(hi, p.y); }
  for (const b of band ?? []) { lo = Math.min(lo, b.low); hi = Math.max(hi, b.high); }
  if (!Number.isFinite(lo)) return null;
  if (hi === lo) hi = lo + 1;
  const w = W - PAD.left - PAD.right;
  const h = H - PAD.top - PAD.bottom;
  const x = (i: number) => PAD.left + (n <= 1 ? w / 2 : (i / (n - 1)) * w);
  const y = (v: number) => PAD.top + h - ((v - lo) / (hi - lo)) * h;
  const path = (pts: { x: number; y: number }[]) => pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${x(p.x).toFixed(1)} ${y(p.y).toFixed(1)}`).join(' ');
  const area = band && band.length > 0
    ? `${band.map((b, i) => `${i === 0 ? 'M' : 'L'}${x(b.x).toFixed(1)} ${y(b.high).toFixed(1)}`).join(' ')} ${[...band].reverse().map((b) => `L${x(b.x).toFixed(1)} ${y(b.low).toFixed(1)}`).join(' ')} Z`
    : null;
  return (
    <figure class="time-chart" data-testid={testid}>
      <ul class="chart-legend">
        {lines.map((l) => (
          <li key={l.name}>
            <span class={`legend-mark ${l.cls}`} aria-hidden="true" />
            {l.name}
          </li>
        ))}
        {area && (
          <li>
            <span class="legend-mark is-band" aria-hidden="true" />
            how far off it was on the held-back history at that distance (middle 8 of 10 misses)
          </li>
        )}
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        {[lo, (lo + hi) / 2, hi].map((t) => (
          <g key={t}>
            <line class="check-grid" x1={PAD.left} x2={PAD.left + w} y1={y(t)} y2={y(t)} />
            <text class="check-tick" x={PAD.left - 6} y={y(t)} text-anchor="end" dominant-baseline="middle">
              {plainNumber(t)}
            </text>
          </g>
        ))}
        {labels.map((l, i) => (
          <text key={l.at} class="check-tick" x={x(l.at)} y={H - 10} text-anchor={i === 0 ? 'start' : i === labels.length - 1 ? 'end' : 'middle'}>
            {l.text}
          </text>
        ))}
        {area && <path class="time-band" d={area} />}
        {lines.map((l) => (
          <g key={l.name}>
            <path class={`time-line ${l.cls}`} d={path(l.points)} />
            {l.points.map((p) => (
              <circle key={p.x} class={`time-dot ${l.cls}`} cx={x(p.x)} cy={y(p.y)} r={l.points.length > 80 ? 5 : 3.5}>
                <title>{p.title}</title>
              </circle>
            ))}
          </g>
        ))}
      </svg>
    </figure>
  );
}

function ends(when: string[]): { at: number; text: string }[] {
  if (when.length === 0) return [];
  const at = [...new Set([0, (when.length - 1) >> 1, when.length - 1])];
  return at.map((i) => ({ at: i, text: when[i]! }));
}

/** The latest part of the history, never trained on, against what was forecast for it. */
export function BacktestChart({ check, target }: { check: Extract<HoldoutCheck, { kind: 'backtest' }>; target: string }) {
  const better = check.naiveMae > 0 ? 1 - check.mae / check.naiveMae : 0;
  return (
    <div class="check backtest" data-testid="check-chart">
      <div class="backtest-picture">
      <Lines
        testid="backtest-chart"
        n={check.when.length}
        labels={ends(check.when)}
        label={`“${target}” over the latest part of the history, and what the model forecast for each date ${check.ahead} earlier.`}
        lines={[
          { name: 'what happened', cls: 'is-actual', points: check.actual.map((v, i) => ({ x: i, y: v, title: `${check.when[i]}: ${plainNumber(v)}` })) },
          { name: `forecast made ${check.ahead} earlier`, cls: 'is-forecast', points: check.predicted.map((v, i) => ({ x: i, y: v, title: `${check.when[i]}: forecast ${plainNumber(v)}, was ${plainNumber(check.actual[i]!)}` })) },
        ]}
      />
      <p class="hint" data-testid="backtest-note">
        {check.series !== null && <>Shown for “{check.series}”, the series with the most rows. </>}
        The latest fifth of the history was held back; each forecast used only what was known {check.ahead} before its
        date. Simply repeating the value from {check.ahead} earlier would be off by about {plainNumber(check.naiveMae)};{' '}
        {better > 0.02
          ? `the model’s misses are ${Math.round(better * 100)}% smaller.`
          : 'the model does no better than that, so its forecasts add little here.'}{' '}
        {check.keep !== undefined && (check.keep === 0
          ? 'On earlier dates nothing the model saw beat the last known value, so the forecast repeats that value; its range is the useful part. '
          : `On earlier dates it did best with ${Math.round(check.keep * 100)}% of the change it expects, so the forecast uses that much. `)}
        {check.periods !== undefined
          ? `These ${(check.rows ?? 0).toLocaleString('en-US')} rows played no part in choosing the settings.`
          : `The settings were chosen on this same part${check.rows !== undefined ? ` (${check.rows.toLocaleString('en-US')} rows)` : ''}, so on truly new dates expect somewhat larger misses.`}
        {(check.filled ?? 0) > 0 && ` ${check.filled!.toLocaleString('en-US')} missing ${check.filled === 1 ? 'date was' : 'dates were'} ${check.zero ? 'counted as 0' : `filled with the value before ${check.filled === 1 ? 'it' : 'them'}`}.`}
        {(check.gaps ?? 0) > 0 && (
          <>
            {' '}
            <strong>{check.gaps!.toLocaleString('en-US')} {check.gaps === 1 ? 'date is' : 'dates are'} missing inside the history.</strong> Steps are counted in rows, so
            around a gap “{check.ahead}” is really longer; fill the gaps for a cleaner forecast.
          </>
        )}
      </p>
      </div>
      <div class="backtest-tables">
      {check.periods && check.periods.length > 1 && (
        <>
          <h4>Period by period</h4>
          <table class="check-table" data-testid="backtest-periods">
            <thead>
              <tr>
                <th scope="col">Dates</th>
                <th scope="col">Rows</th>
                <th scope="col">Off by, on average</th>
                <th scope="col">Repeating the earlier value</th>
              </tr>
            </thead>
            <tbody>
              {check.periods.map((p) => (
                <tr key={p.from}>
                  <th scope="row">{p.from} to {p.to}</th>
                  <td>{p.rows.toLocaleString('en-US')}</td>
                  <td>{plainNumber(p.mae)}</td>
                  <td>{plainNumber(p.naiveMae)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p class="hint">
            The held-back part was walked through in order: for each period the model learned only from the dates
            before it, as it would have at the time. Misses of about the same size in every period mean the forecast
            is steady; one period much worse than the others means it depends on what kind of time it is.
          </p>
        </>
      )}
      {check.steps && check.steps.length > 1 && (
        <>
          <h4>By how far ahead</h4>
          <table class="check-table" data-testid="backtest-steps">
            <thead>
              <tr>
                <th scope="col">Steps ahead</th>
                <th scope="col">Off by, on average</th>
                <th scope="col">Repeating the earlier value</th>
              </tr>
            </thead>
            <tbody>
              {check.steps.map((p) => (
                <tr key={p.ahead}>
                  <th scope="row">{p.ahead}</th>
                  <td>{plainNumber(p.mae)}</td>
                  <td>{plainNumber(p.naiveMae)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p class="hint">
            Each of these look-aheads has a model of its own, so a near step is forecast from the newest values. A step
            in between uses the next one up.
          </p>
        </>
      )}
      </div>
    </div>
  );
}

/** The end of each history and the forecast that follows. */
export function NextChart({ view }: { view: ForecastView }) {
  return (
    <div class="forecasts" data-testid="forecast-charts">
      {view.series.map((s) => {
        const n = s.history.length + s.next.length;
        const when = [...s.history.map((p) => p.when), ...s.next.map((p) => p.when)];
        const last = s.history[s.history.length - 1];
        const joined = [
          ...(last ? [{ x: s.history.length - 1, y: last.value, title: `${last.when}: ${plainNumber(last.value)}` }] : []),
          ...s.next.map((p, i) => ({ x: s.history.length + i, y: p.value, title: `${p.when}: forecast ${plainNumber(p.value)}${p.low !== null && p.high !== null ? ` (usually ${plainNumber(p.low)} to ${plainNumber(p.high)})` : ''}` })),
        ];
        const band = s.next.filter((p) => p.low !== null && p.high !== null).map((p, i) => ({ x: s.history.length + i, low: p.low!, high: p.high! }));
        return (
          <div key={s.name ?? ''}>
            {s.name !== null && <h4>{s.name}</h4>}
            <Lines
              testid="forecast-chart"
              n={n}
              labels={ends(when)}
              band={band}
              label={`The end of the history of “${view.target}”${s.name !== null ? ` for ${s.name}` : ''} and the forecast for the next ${view.ahead}.`}
              lines={[
                { name: 'history', cls: 'is-actual', points: s.history.map((p, i) => ({ x: i, y: p.value, title: `${p.when}: ${plainNumber(p.value)}` })) },
                { name: 'forecast', cls: 'is-forecast', points: joined },
              ]}
            />
          </div>
        );
      })}
      {view.seriesCount > view.series.length && (
        <p class="hint">
          The {view.series.length} longest of {view.seriesCount} series are drawn. The file to download has them all.
        </p>
      )}
    </div>
  );
}
