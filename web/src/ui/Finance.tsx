// For two-answer models: what a cut-off is worth in money, the numbers a credit team asks for,
// and whether the chances it states come true.
import { useContext } from 'preact/hooks';
import { WhereContext } from './where';
import { useState } from 'preact/hooks';
import { cutIndex, cutPoints, cutText, type CutCurve, type ReliabilityBin, type Scorecard } from '../tuner/metrics';
import { plainNumber } from './state';

const whole = (n: number) => n.toLocaleString('en-US');
const percent = (v: number, digits = 0) => `${(v * 100).toLocaleString('en-US', { maximumFractionDigits: digits })}%`;

/** What each cut-off would have earned on the rows set aside, given what a catch, a false alarm and a miss are worth. */
export function moneyCurve(cut: CutCurve, gain: number, alarm: number, miss: number): number[] {
  return cut.tp.map((tp, i) => tp * gain - (cut.fp[i] ?? 0) * alarm - (cut.pos - tp) * miss);
}

/** The cut-off (0..1) that earns most; the lowest such when several tie. */
export function bestCut(values: number[], cut?: CutCurve): number {
  let best = 0;
  values.forEach((v, i) => {
    if (v > values[best]!) best = i;
  });
  return cutPoints(cut ?? { pos: 0, neg: 0, tp: [], fp: [] })[best] ?? 0.5;
}

const W = 420;
const H = 150;
const PAD = { left: 56, right: 10, top: 10, bottom: 26 };

export function Profit({ cut, yes, threshold, onThreshold }: { cut: CutCurve; yes: string; threshold: number; onThreshold: (v: number) => void }) {
  const [gain, setGain] = useState('');
  const [alarm, setAlarm] = useState('');
  const [miss, setMiss] = useState('');
  const num = (s: string) => (s.trim() === '' ? 0 : Number(s));
  const [g, a, m] = [num(gain), num(alarm), num(miss)];
  const ready = [g, a, m].every((v) => Number.isFinite(v) && v >= 0) && g + a + m > 0;
  const values = ready ? moneyCurve(cut, g, a, m) : [];
  const points = cutPoints(cut);
  const best = ready ? bestCut(values, cut) : threshold;
  const at = (c: number) => values[cutIndex(points, c)] ?? 0;
  const rows = cut.pos + cut.neg;
  const per = (v: number) => plainNumber((v / Math.max(1, rows)) * 1000);
  const lo = Math.min(...values, 0);
  const hi = Math.max(...values, 0);
  const span = hi - lo || 1;
  // Along the axis by the cut-off itself, so the fine steps near the ends take no more room than they are worth.
  const x = (i: number) => PAD.left + (((points[i] ?? 0) - 0.01) / 0.98) * (W - PAD.left - PAD.right);
  const inside = (i: number) => (points[i] ?? 0) >= 0.01 - 1e-9 && (points[i] ?? 0) <= 0.99 + 1e-9;
  const y = (v: number) => PAD.top + (1 - (v - lo) / span) * (H - PAD.top - PAD.bottom);
  const field = (id: string, label: string, value: string, set: (v: string) => void) => (
    <div class="field-row">
      <label for={id}>{label}</label>
      <input id={id} type="number" min={0} step="any" inputMode="decimal" data-testid={id} value={value} placeholder="0" onInput={(e) => set(e.currentTarget.value)} />
    </div>
  );
  return (
    <details class="fold" data-testid="profit">
      <summary data-testid="profit-toggle">Choose the cut-off by money</summary>
      <div class="fold-body">
        <p class="hint">
          Say what each outcome is worth, in any one currency. The page then shows which cut-off would have earned most
          on the rows set aside.
        </p>
        <div class="money-fields">
        {field('profit-gain', `A “${yes}” row that is caught is worth`, gain, setGain)}
        {field('profit-alarm', `A false alarm (it says “${yes}”, wrongly) costs`, alarm, setAlarm)}
        {field('profit-miss', `A “${yes}” row that is missed costs`, miss, setMiss)}
        </div>
        {ready && (
          <>
            <figure class="time-chart">
              <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`What each cut-off would have earned on the ${whole(rows)} rows set aside. The most, ${plainNumber(at(best))}, at ${cutText(best)}.`}>
                {[lo, hi].map((t) => (
                  <g key={t}>
                    <line class="check-grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
                    <text class="check-tick" x={PAD.left - 6} y={y(t)} text-anchor="end" dominant-baseline="middle">{plainNumber(t)}</text>
                  </g>
                ))}
                {[1, 50, 99].map((c) => (
                  <text key={c} class="check-tick" x={x(cutIndex(points, c / 100))} y={H - 8} text-anchor={c === 1 ? 'start' : c === 99 ? 'end' : 'middle'}>{c}%</text>
                ))}
                <path class="time-line is-forecast" d={values.map((v, i) => (inside(i) ? `L${x(i).toFixed(1)} ${y(v).toFixed(1)}` : '')).join(' ').trim().replace(/^L/, 'M')} />
                <line class="check-exact" x1={Math.min(W - PAD.right, Math.max(PAD.left, x(cutIndex(points, best))))} x2={Math.min(W - PAD.right, Math.max(PAD.left, x(cutIndex(points, best))))} y1={PAD.top} y2={H - PAD.bottom} />
              </svg>
            </figure>
            <p data-testid="profit-summary">
              Most at a cut-off of <strong>{cutText(best)}</strong>: {plainNumber(at(best))} on these {whole(rows)} rows,
              about {per(at(best))} per 1,000 rows. At the cut-off now in use ({cutText(threshold)}): {plainNumber(at(threshold))}.
            </p>
            {cutIndex(points, best) !== cutIndex(points, threshold) && (
              <button type="button" data-testid="profit-use" onClick={() => onThreshold(best)}>
                Use {cutText(best)}
              </button>
            )}
            <p class="hint">
              Counted on rows the model had not seen, with the share of “{yes}” found in your file. If that share is
              different where the model will be used, the best cut-off moves with it.
            </p>
          </>
        )}
      </div>
    </details>
  );
}

export function ScorecardTable({ card, yes }: { card: Scorecard; yes: string }) {
  const where = useContext(WhereContext);
  let total = 0;
  let rows = 0;
  for (const d of card.deciles) {
    total += d.hits;
    rows += d.rows;
  }
  const base = rows > 0 ? total / rows : 0;
  let found = 0;
  return (
    <details class="fold" data-testid={`${where.prefix}scorecard`}>
      <summary data-testid={`${where.prefix}scorecard-toggle`}>Scorecard numbers: KS, Gini and tenths by score</summary>
      <div class="fold-body">
        <p data-testid={`${where.prefix}scorecard-summary`}>
          KS <strong>{percent(card.ks, 1)}</strong>, Gini <strong>{percent(card.gini, 1)}</strong>.
        </p>
        <p class="hint">
          KS: the widest gap, over all cut-offs, between the share of “{yes}” rows above it and the share of the other
          rows above it. Gini: 2 × AUC − 1; 0% is guessing, 100% is a perfect order. Below, {where.rows} are sorted
          by the chance the model gave and cut into tenths.
        </p>
        <table class="check-table">
          <thead>
            <tr>
              <th scope="col">Tenth</th>
              <th scope="col">Chance given</th>
              <th scope="col">Rows</th>
              <th scope="col">“{yes}”</th>
              <th scope="col">Share</th>
              <th scope="col">Found so far</th>
              <th scope="col">Lift</th>
            </tr>
          </thead>
          <tbody>
            {card.deciles.map((d, i) => {
              found += d.hits;
              return (
                <tr key={i}>
                  <th scope="row">{i + 1}</th>
                  <td>{percent(d.from, 1)} to {percent(d.to, 1)}</td>
                  <td>{whole(d.rows)}</td>
                  <td>{whole(d.hits)}</td>
                  <td>{percent(d.hits / d.rows, 1)}</td>
                  <td>{total > 0 ? percent(found / total) : '–'}</td>
                  <td>{base > 0 ? `${(d.hits / d.rows / base).toLocaleString('en-US', { maximumFractionDigits: 2 })}×` : '–'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p class="hint">
          “Found so far”: the share of all “{yes}” rows in this tenth and the ones above it. “Lift”: how many times more
          common “{yes}” is in the tenth than overall.
        </p>
      </div>
    </details>
  );
}

const R = 220;
const RP = { left: 44, right: 10, top: 10, bottom: 34 };

export function Reliability({ bins, yes, corrected, balanced }: { bins: ReliabilityBin[]; yes: string; corrected: boolean; balanced: boolean }) {
  const where = useContext(WhereContext);
  const w = R - RP.left - RP.right;
  const h = R - RP.top - RP.bottom;
  const x = (v: number) => RP.left + v * w;
  const y = (v: number) => RP.top + (1 - v) * h;
  let gap = 0;
  let rows = 0;
  for (const b of bins) {
    gap += b.rows * Math.abs(b.stated - b.rate);
    rows += b.rows;
  }
  const off = rows > 0 ? gap / rows : 0;
  return (
    <details class="fold" data-testid={`${where.prefix}reliability`}>
      <summary data-testid={`${where.prefix}reliability-toggle`}>Do its chances come true?</summary>
      <div class="fold-body">
        <p data-testid={`${where.prefix}reliability-summary`}>
          On {where.rows}, the chance it gave was off by {percent(off, 1)} on average from how often “{yes}” was true.
        </p>
        <figure class="check">
          <svg viewBox={`0 0 ${R} ${R}`} role="img" aria-label={`The chance the model gave against how often “${yes}” was true, per tenth of the scale. Dots on the diagonal line are chances that came true exactly.`}>
            {[0, 0.5, 1].map((t) => (
              <g key={t}>
                <line class="check-grid" x1={RP.left} x2={RP.left + w} y1={y(t)} y2={y(t)} />
                <text class="check-tick" x={RP.left - 6} y={y(t)} text-anchor="end" dominant-baseline="middle">{percent(t)}</text>
                <text class="check-tick" x={x(t)} y={RP.top + h + 14} text-anchor={t === 0 ? 'start' : t === 1 ? 'end' : 'middle'}>{percent(t)}</text>
              </g>
            ))}
            <line class="check-exact" x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} />
            {bins.map((b) => (
              <circle key={b.stated} class="check-dot" cx={x(b.stated)} cy={y(b.rate)} r={5}>
                <title>{`said ${percent(b.stated, 1)}, true ${percent(b.rate, 1)} of ${whole(b.rows)} rows`}</title>
              </circle>
            ))}
            <text class="check-axis" x={RP.left + w / 2} y={R - 4} text-anchor="middle">chance it gave</text>
          </svg>
        </figure>
        <table class="check-table">
          <thead>
            <tr>
              <th scope="col">It said about</th>
              <th scope="col">“{yes}” was true</th>
              <th scope="col">Rows</th>
            </tr>
          </thead>
          <tbody>
            {bins.map((b) => (
              <tr key={b.stated}>
                <td>{percent(b.stated, 1)}</td>
                <td>{percent(b.rate, 1)}</td>
                <td>{whole(b.rows)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p class="hint">
          {corrected
            ? `The model’s own chances were corrected to match how often “${yes}” turned out true, using the rows the settings were chosen on${balanced ? '; that also undoes the lean towards rare answers that weighting them up causes' : ''}. This table checks the result on rows used for neither.`
            : 'There were too few rows to correct the chances, so these are the model’s own.'}{' '}
          A tenth with few rows says little.
        </p>
      </div>
    </details>
  );
}
