// Pictures of the data before training: how a column's values are spread, and how they go with
// the column being predicted. One colour throughout; every mark says its numbers on hover.
import { useEffect } from 'preact/hooks';
import type { Relation, Spread } from '../data/describe';
import type { Dispatch } from './App';
import { plainNumber, type AppState } from './state';

const W = 360;
const H = 210;
const PAD = { left: 66, right: 12, top: 10, bottom: 36 };
const innerW = W - PAD.left - PAD.right;
const innerH = H - PAD.top - PAD.bottom;

function niceMax(v: number): number {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

/** Counts in steps along a number line. */
function Histogram({ spread, name }: { spread: Extract<Spread, { kind: 'bins' }>; name: string }) {
  const top = niceMax(Math.max(...spread.counts));
  const bw = innerW / spread.counts.length;
  const step = (spread.hi - spread.lo) / spread.counts.length;
  const y = (n: number) => PAD.top + innerH - (n / top) * innerH;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`How many rows have each value of ${name}, from ${plainNumber(spread.lo)} to ${plainNumber(spread.hi)}.`}>
      {[0, top / 2, top].map((t) => (
        <g key={t}>
          <line class="check-grid" x1={PAD.left} x2={PAD.left + innerW} y1={y(t)} y2={y(t)} />
          <text class="check-tick" x={PAD.left - 6} y={y(t)} text-anchor="end" dominant-baseline="middle">
            {plainNumber(t)}
          </text>
        </g>
      ))}
      {spread.counts.map((n, i) => (
        <rect key={i} class="chart-bar" x={PAD.left + i * bw + 1} width={Math.max(1, bw - 2)} y={y(n)} height={PAD.top + innerH - y(n)} rx={2}>
          <title>{`${plainNumber(spread.lo + i * step)} to ${plainNumber(spread.lo + (i + 1) * step)}: ${n.toLocaleString('en-US')} rows`}</title>
        </rect>
      ))}
      <text class="check-tick" x={PAD.left} y={H - 16} text-anchor="start">
        {plainNumber(spread.lo)}
      </text>
      <text class="check-tick" x={PAD.left + innerW} y={H - 16} text-anchor="end">
        {plainNumber(spread.hi)}
      </text>
      <text class="check-axis" x={PAD.left + innerW / 2} y={H - 4} text-anchor="middle">
        {name}
      </text>
      <text class="check-axis" transform={`translate(11 ${PAD.top + innerH / 2}) rotate(-90)`} text-anchor="middle">
        rows
      </text>
    </svg>
  );
}

/** One labelled bar per item, longest value first as given. */
function Bars({ items, format, label }: { items: { label: string; value: number; note: string }[]; format: (v: number) => string; label: string }) {
  const top = Math.max(...items.map((x) => x.value), 0) || 1;
  return (
    <ul class="chart-bars" aria-label={label}>
      {items.map((x) => (
        <li key={x.label} title={x.note}>
          <span class="chart-bar-name" title={x.label}>
            {x.label}
          </span>
          <span class="importance-track" aria-hidden="true">
            <span class="chart-bar-fill" style={{ width: `${Math.max(0, (x.value / top) * 100).toFixed(1)}%` }} />
          </span>
          <span class="chart-bar-value">{format(x.value)}</span>
        </li>
      ))}
    </ul>
  );
}

/** A dot per row: the column across, the answer up. */
function Scatter({ relation, name, target }: { relation: Extract<Relation, { kind: 'points' }>; name: string; target: string }) {
  const xs = relation.x;
  const ys = relation.y;
  if (xs.length === 0) return null;
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const px = (v: number) => PAD.left + ((v - x0) / (x1 - x0 || 1)) * innerW;
  const py = (v: number) => PAD.top + innerH - ((v - y0) / (y1 - y0 || 1)) * innerH;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${target} against ${name} for ${xs.length} rows.`}>
      {[y0, (y0 + y1) / 2, y1].map((t) => (
        <g key={t}>
          <line class="check-grid" x1={PAD.left} x2={PAD.left + innerW} y1={py(t)} y2={py(t)} />
          <text class="check-tick" x={PAD.left - 6} y={py(t)} text-anchor="end" dominant-baseline="middle">
            {plainNumber(t)}
          </text>
        </g>
      ))}
      {xs.map((x, i) => (
        <circle key={i} class="check-dot" cx={px(x)} cy={py(ys[i]!)} r={4}>
          <title>{`${name} ${plainNumber(x)}, ${target} ${plainNumber(ys[i]!)}`}</title>
        </circle>
      ))}
      <text class="check-tick" x={PAD.left} y={H - 16} text-anchor="start">
        {plainNumber(x0)}
      </text>
      <text class="check-tick" x={PAD.left + innerW} y={H - 16} text-anchor="end">
        {plainNumber(x1)}
      </text>
      <text class="check-axis" x={PAD.left + innerW / 2} y={H - 4} text-anchor="middle">
        {name}
      </text>
      <text class="check-axis" transform={`translate(11 ${PAD.top + innerH / 2}) rotate(-90)`} text-anchor="middle">
        {target}
      </text>
    </svg>
  );
}

const rowsText = (n: number) => `${n.toLocaleString('en-US')} ${n === 1 ? 'row' : 'rows'}`;
const percent = (v: number) => `${(v * 100).toLocaleString('en-US', { maximumFractionDigits: 0 })}%`;

/** The pictures of one column, with a list to pick the column from. */
export function DataCharts({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  const idle = state.busy === null && state.training === null && state.detecting === 0;
  const wanted = state.look.column ?? state.target;
  const column = (wanted !== null && csv?.columns.some((c) => c.name === wanted) ? wanted : (csv?.columns.find((c) => c.kind !== 'skip')?.name ?? csv?.headers[0])) ?? null;
  // Ask again whenever what is shown could have changed: the column, what is predicted, or the rows.
  useEffect(() => {
    if (idle && column !== null && csv) dispatch({ type: 'lookAt', column });
  }, [idle, column, state.target, state.task, csv, dispatch]);
  if (!csv || column === null) return null;
  const s = state.look.summary && state.look.summary.column === column ? state.look.summary : null;
  const target = state.target;

  return (
    <div class="charts" data-testid="charts">
      <div class="field-row">
        <label for="look-select">Look at</label>
        <select id="look-select" data-testid="look-select" value={column} onChange={(e) => dispatch({ type: 'lookAt', column: e.currentTarget.value })}>
          {csv.columns.map((c) => (
            <option key={c.name} value={c.name}>
              {c.name}
              {c.name === target ? ' (to predict)' : ''}
            </option>
          ))}
        </select>
      </div>
      {!s && <p class="status">Drawing…</p>}
      {s && (
        <div class="charts-pair">
          <figure class="chart" data-testid="chart-spread">
            <figcaption>
              <strong>Its values</strong>
              <span class="hint">
                {' '}
                {s.present.toLocaleString('en-US')} filled in
                {s.missing > 0 ? `, ${s.missing.toLocaleString('en-US')} empty` : ''}
              </span>
            </figcaption>
            {s.spread.kind === 'bins' ? (
              <Histogram spread={s.spread} name={column} />
            ) : (
              <>
                <Bars
                  label={`How many rows have each value of ${column}`}
                  items={s.spread.items.map((x) => ({ label: x.label, value: x.n, note: rowsText(x.n) }))}
                  format={(v) => v.toLocaleString('en-US')}
                />
                {s.spread.others > 0 && <p class="hint">{rowsText(s.spread.others)} hold other values.</p>}
              </>
            )}
          </figure>
          {s.relation && target !== null && (
            <figure class="chart" data-testid="chart-relation">
              <figcaption>
                <strong>With “{target}”</strong>
                <span class="hint"> {s.relation.kind === 'points' ? 'each dot is a row' : s.relation.measure}</span>
              </figcaption>
              {s.relation.kind === 'points' ? (
                <Scatter relation={s.relation} name={column} target={target} />
              ) : (
                <Bars
                  label={`${s.relation.measure}, for each group of ${column}`}
                  items={s.relation.items.map((x) => ({ label: x.label, value: x.value, note: rowsText(x.n) }))}
                  format={s.relation.share ? percent : plainNumber}
                />
              )}
            </figure>
          )}
        </div>
      )}
    </div>
  );
}
