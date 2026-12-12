// The handful of figures at the top of a finished model: what a reader looks for first.
import { stepWords } from '../data/forecast';
import { tableAt } from '../tuner/metrics';
import { formatNumber, plainNumber, type AppState } from './state';

export interface Tile {
  /** A stable name, for tests. */
  key: string;
  label: string;
  value: string;
  /** What the figure means, in a few words. */
  note: string;
}

/** Most figures shown. */
export const MAX_TILES = 6;

const pct = (v: number, digits = 1): string => `${(v * 100).toLocaleString('en-US', { maximumFractionDigits: digits })}%`;
const whole = (n: number): string => n.toLocaleString('en-US');

/** The figures for the model on screen, most telling first. Empty without a result. */
export function tilesOf(s: AppState): Tile[] {
  const r = s.results[0];
  const schema = s.models[0]?.schema;
  if (!r || !schema) return [];
  const out: Tile[] = [];
  const check = r.check;
  const sc = r.scores;
  if (check?.kind === 'backtest') {
    out.push({ key: 'miss', label: 'Off by, on average', value: plainNumber(check.mae), note: `forecasting ${check.ahead} ahead` });
    if (check.naiveMae > 0) {
      const gain = 1 - check.mae / check.naiveMae;
      out.push({
        key: 'gain', label: 'Against repeating the past', value: Math.abs(gain) < 0.005 ? 'the same' : `${pct(Math.abs(gain), 0)} ${gain >= 0 ? 'smaller' : 'larger'}`,
        note: `misses; repeating the earlier value is off by ${plainNumber(check.naiveMae)}`,
      });
    }
    if (schema.forecast) out.push({ key: 'ahead', label: 'Looks ahead', value: stepWords(schema.forecast.step, schema.forecast.horizon), note: `${whole(schema.forecast.horizon)} ${schema.forecast.horizon === 1 ? 'step' : 'steps'}` });
    out.push({ key: 'rows', label: 'Checked on', value: whole(r.checkedOn?.rows ?? check.actual.length), note: 'dates at the end of the history, held back' });
  } else if (schema.task === 'regression') {
    if (sc.mae !== undefined) out.push({ key: 'miss', label: 'Off by, on average', value: plainNumber(sc.mae), note: `in the units of “${schema.target}”` });
    if (sc.r2 !== undefined) out.push({ key: 'r2', label: 'R²', value: formatNumber(sc.r2), note: '1 is exact, 0 no better than the average' });
  } else {
    const cut = check?.kind === 'table' ? check.cut : undefined;
    const threshold = schema.threshold ?? 0.5;
    if (cut && cut.pos + cut.neg > 0) {
      const t = tableAt(cut, threshold);
      const tp = t[1]![1]!;
      const fp = t[0]![1]!;
      const yes = schema.classLabels[1] ?? 'yes';
      out.push({ key: 'right', label: 'Right', value: pct((t[0]![0]! + tp) / (cut.pos + cut.neg)), note: 'of the rows it was checked on' });
      if (cut.pos > 0) out.push({ key: 'found', label: `“${yes}” found`, value: pct(tp / cut.pos, 0), note: `${whole(tp)} of ${whole(cut.pos)}` });
      if (tp + fp > 0) out.push({ key: 'alarms', label: 'False alarms', value: pct(fp / (tp + fp), 0), note: `of the ${whole(tp + fp)} times it says “${yes}”` });
    } else if (sc.accuracy !== undefined) {
      out.push({ key: 'right', label: 'Right', value: pct(sc.accuracy), note: schema.task === 'multilabel' ? 'per label, on average' : 'of the rows it was checked on' });
    }
    if (sc.auc !== undefined) out.push({ key: 'auc', label: 'AUC', value: sc.auc.toFixed(3), note: '1 is a perfect order, 0.5 is guessing' });
    if (check?.kind === 'table' && check.card) out.push({ key: 'ks', label: 'KS', value: pct(check.card.ks, 0), note: 'how far it pulls the two answers apart' });
  }
  if (check?.kind !== 'backtest' && r.checkedOn) {
    out.push({
      key: 'rows', label: 'Checked on', value: whole(r.checkedOn.rows),
      note: r.checkedOn.kind !== 'test' ? 'rows the settings were chosen on' : r.checkedOn.latest ? `latest rows, from ${r.checkedOn.latest.from}` : 'rows set aside before anything was tried',
    });
  }
  const attempts = s.results.filter((x) => !x.blend).reduce((n, x) => n + x.trials, 0);
  if (attempts > 0) out.push({ key: 'attempts', label: 'Settings tried', value: whole(attempts), note: r.blend ? 'the best two mixed' : `best: ${r.engine === 'xgboost' ? 'XGBoost' : 'LightGBM'}` });
  // One line of figures: past six the last ones say least.
  return out.slice(0, MAX_TILES);
}
