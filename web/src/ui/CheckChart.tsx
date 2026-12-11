// The model's answers next to the true ones, on rows it had not seen.
import { useContext, useState } from 'preact/hooks';
import { WhereContext } from './where';
import { cutIndex, cutPoints, cutText, tableAt, type CutCurve, type HoldoutCheck } from '../tuner/metrics';
import { Profit, Reliability, ScorecardTable } from './Finance';
import { BacktestChart } from './ForecastChart';
import { plainNumber } from './state';

const SIZE = 300;
const PAD = { left: 68, right: 12, top: 12, bottom: 40 };

/** Number answers: every dot is a row; the closer to the line, the better the guess. */
function Points({ check, target }: { check: Extract<HoldoutCheck, { kind: 'points' }>; target: string }) {
  const where = useContext(WhereContext);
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
    <figure class="check" data-testid={`${where.prefix}check-chart`}>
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

const whole = (n: number) => n.toLocaleString('en-US');
const share = (part: number, total: number) => (total > 0 ? `${Math.round((part / total) * 100)}%` : '–');

interface AnswerRow { label: string; total: number; right: number; said: number }

/** Per answer: how many rows have it, how many of those were found, and how many times it was said. */
function answerRows(counts: number[][], labels: string[]): AnswerRow[] {
  return counts.map((row, k) => ({
    label: labels[k] ?? String(k),
    total: row.reduce((a, b) => a + b, 0),
    right: row[k] ?? 0,
    said: counts.reduce((a, other) => a + (other[k] ?? 0), 0),
  }));
}

/** One line per answer (or label): found, and right when said. */
function Scores({ rows, what, testid }: { rows: AnswerRow[]; what: string; testid: string }) {
  return (
    <table class="check-table" data-testid={testid}>
      <thead>
        <tr>
          <th scope="col">{what}</th>
          <th scope="col">Rows</th>
          <th scope="col">Found</th>
          <th scope="col">Right when it says so</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.label}>
            <th scope="row" title={r.label}>
              {r.label}
            </th>
            <td>{whole(r.total)}</td>
            <td title={`${whole(r.right)} of ${whole(r.total)} rows with this ${what.toLowerCase()} were found`}>
              <span class="importance-track" aria-hidden="true">
                <span class="importance-bar" style={{ width: `${r.total > 0 ? ((r.right / r.total) * 100).toFixed(1) : 0}%` }} />
              </span>
              {share(r.right, r.total)}
            </td>
            <td title={`${whole(r.right)} of the ${whole(r.said)} times it said this, it was right`}>{share(r.right, r.said)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Largest number of answers for which the full grid of true against given answers is drawn. */
const GRID_MAX = 6;

/** Every true answer against every given answer. */
function Grid({ counts, labels }: { counts: number[][]; labels: string[] }) {
  const name = (k: number) => labels[k] ?? String(k);
  return (
    <div class="confusion-wrap">
      <table class="confusion" data-testid="confusion">
        <caption>Rows by true answer (down) and the model’s answer (across)</caption>
        <thead>
          <tr>
            <td />
            {counts.map((_, k) => (
              <th key={k} scope="col" title={name(k)}>
                said {name(k)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {counts.map((row, k) => (
            <tr key={k}>
              <th scope="row" title={name(k)}>
                is {name(k)}
              </th>
              {row.map((c, j) => (
                <td key={j} class={j === k ? 'is-right' : c > 0 ? 'is-wrong' : ''}>
                  {whole(c)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Two answers: where to draw the line between them, and what each choice costs. */
function Cutoff({ cut, labels, threshold, balanced, corrected, onThreshold }: { cut: CutCurve; labels: string[]; threshold: number; balanced: boolean; corrected: boolean; onThreshold: (v: number) => void }) {
  const yes = labels[1] ?? 'the second answer';
  // While dragging only the numbers here follow; the model is told once the slider is let go.
  const [dragged, setDragged] = useState<number | null>(null);
  const saved = threshold;
  const points = cutPoints(cut);
  const snap = (percent: number): number => points[cutIndex(points, percent / 100)]!;
  threshold = dragged ?? saved;
  const t = tableAt(cut, threshold);
  const caught = t[1]![1]!;
  const alarms = t[0]![1]!;
  const said = caught + alarms;
  return (
    <div class="cutoff" data-testid="cutoff">
      <label for="cutoff-slider">
        Answer “{yes}” when its chance is at least <strong>{cutText(threshold)}</strong>
      </label>
      <input
        id="cutoff-slider"
        type="range"
        min={points[0]! * 100}
        max={points[points.length - 1]! * 100}
        step={0.1}
        data-testid="cutoff-slider"
        aria-valuetext={cutText(threshold)}
        value={Number((threshold * 100).toFixed(1))}
        onInput={(e) => setDragged(snap(Number(e.currentTarget.value)))}
        onChange={(e) => {
          setDragged(null);
          onThreshold(snap(Number(e.currentTarget.value)));
        }}
      />
      <p data-testid="cutoff-summary">
        It then finds {whole(caught)} of the {whole(cut.pos)} “{yes}” rows ({share(caught, cut.pos)}), and{' '}
        {said === 0 ? `never says “${yes}”` : `${whole(alarms)} of the ${whole(said)} times it says “${yes}” it is wrong (${share(alarms, said)})`}.
      </p>
      <p class="hint">
        Lower it to miss fewer “{yes}” rows, raise it for fewer false alarms. The choice is saved with the model and
        used for every prediction.{' '}
        {threshold !== 0.5 && (
          <button type="button" class="link-button" data-testid="cutoff-reset" onClick={() => onThreshold(0.5)}>
            Back to 50%
          </button>
        )}
        {balanced && !corrected && ' This model was trained to pay more attention to rare answers, so its chances already lean towards them.'}
        {balanced && corrected && ' This model was trained to pay more attention to rare answers. Its chances have been corrected back to true frequencies, and the cut-off it starts with is the one that training aimed at.'}
      </p>
    </div>
  );
}

/** Class answers: per answer how many rows were found, the grid of true against given, and the cut-off for two answers. */
function Table({ check, labels, threshold, balanced, corrected, onThreshold, parts }: {
  check: Extract<HoldoutCheck, { kind: 'table' }>; labels: string[]; threshold: number; balanced: boolean; corrected: boolean; onThreshold?: (v: number) => void; parts?: Parts;
}) {
  const where = useContext(WhereContext);
  const yes = labels[1] ?? 'the second answer';
  const counts = check.cut ? tableAt(check.cut, threshold) : check.counts;
  const rows = answerRows(counts, labels).filter((r) => r.total > 0).sort((a, b) => b.total - a.total);
  const shown = rows.slice(0, 12);
  const deeper = (
    <>
      {check.cut && onThreshold && <Profit cut={check.cut} yes={yes} threshold={threshold} onThreshold={onThreshold} />}
      {check.card && <ScorecardTable card={check.card} yes={yes} />}
      {check.reliability && <Reliability bins={check.reliability} yes={yes} corrected={corrected} balanced={balanced} />}
    </>
  );
  if (parts === 'deeper') return <div class="check check-deeper">{deeper}</div>;
  return (
    <div class="check" data-testid={`${where.prefix}check-chart`}>
      {check.cut && onThreshold && <Cutoff cut={check.cut} labels={labels} threshold={threshold} balanced={balanced} corrected={corrected} onThreshold={onThreshold} />}
      <Scores rows={shown} what="Answer" testid="class-scores" />
      <p class="hint">
        {where.counted} “Found”: of the rows with this answer, how many it got. “Right when it says so”:
        of the times it gave this answer, how many were true.
        {rows.length > shown.length ? ` The ${shown.length} most common answers are shown.` : ''}
      </p>
      {counts.length <= GRID_MAX && <Grid counts={counts} labels={labels} />}
      {parts !== 'main' && deeper}
    </div>
  );
}

/** Several labels: each label is its own yes/no question. */
function Labels({ check, labels }: { check: Extract<HoldoutCheck, { kind: 'labels' }>; labels: string[] }) {
  const where = useContext(WhereContext);
  const rows = check.tables.map((t, k) => answerRows(t, ['', labels[k] ?? String(k)])[1]!).sort((a, b) => b.total - a.total);
  return (
    <div class="check" data-testid={`${where.prefix}check-chart`}>
      <Scores rows={rows} what="Label" testid="label-scores" />
      <p class="hint">
        {where.counted} “Found”: of the rows that have the label, how many it gave it to. “Right when it
        says so”: of the rows it gave the label to, how many really have it.
      </p>
    </div>
  );
}

/** A dashboard shows the picture in one place and the deeper checks (money, scorecard, chances) in another. */
export type Parts = 'main' | 'deeper';
/** Whether a check has deeper views to show apart. */
export const hasDeeper = (check: HoldoutCheck): boolean => check.kind === 'table' && (check.cut !== undefined || check.card !== undefined || check.reliability !== undefined);

export function CheckChart({ check, target, labels, threshold = 0.5, balanced = false, corrected = false, onThreshold, parts }: {
  check: HoldoutCheck; target: string; labels: string[]; threshold?: number; balanced?: boolean; corrected?: boolean; onThreshold?: (v: number) => void; parts?: Parts;
}) {
  if (parts === 'deeper' && check.kind !== 'table') return null;
  if (check.kind === 'points') return <Points check={check} target={target} />;
  if (check.kind === 'labels') return <Labels check={check} labels={labels} />;
  if (check.kind === 'backtest') return <BacktestChart check={check} target={target} />;
  return <Table check={check} labels={labels} threshold={threshold} balanced={balanced} corrected={corrected} {...(onThreshold ? { onThreshold } : {})} {...(parts ? { parts } : {})} />;
}
