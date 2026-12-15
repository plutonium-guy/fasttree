// A one-page account of the model on screen, as a file that opens in any browser and prints:
// what it was trained on, how, how good it is and on which rows that was measured, and what it
// must not be used for. Built from what the page already holds; nothing is computed here.
import { stepWords, stepsOf } from '../data/forecast';
import { HOLIDAY_COUNTRIES } from '../data/holidays';
import { labelNames } from '../model/labels';
import { SPACES } from '../tuner/spaces';
import { tableAt } from '../tuner/metrics';
import { checkedOnSentence, engineLabel, formatNumber, plainNumber, qualitySentence, resultLabel, tooGood, type AppState } from './state';

const esc = (v: unknown): string => String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const whole = (n: number): string => n.toLocaleString('en-US');
const percent = (v: number, digits = 1): string => `${(v * 100).toLocaleString('en-US', { maximumFractionDigits: digits })}%`;

function table(head: string[], rows: (string | number)[][]): string {
  return `<table><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows
    .map((r) => `<tr>${r.map((c, i) => (i === 0 ? `<th>${esc(c)}</th>` : `<td>${esc(c)}</td>`)).join('')}</tr>`)
    .join('')}</tbody></table>`;
}

const TASKS = { regression: 'a number', binary: 'one of two answers', multiclass: 'one of several categories', multilabel: 'several labels at once' } as const;

const STYLE = `
body{font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#16181d;max-width:46rem;margin:2rem auto;padding:0 1rem}
h1{font-size:1.6rem;margin:0 0 .2rem}h2{font-size:1.15rem;margin:2rem 0 .4rem;border-bottom:1px solid #d5d8de;padding-bottom:.2rem}
p{margin:.4rem 0}.lead{font-size:1.15rem}.muted{color:#5a6070}.warn{background:#fff4d6;padding:.5rem .7rem;border-radius:6px}
table{border-collapse:collapse;margin:.5rem 0;font-size:.92rem}th,td{text-align:left;padding:.25rem .8rem .25rem 0;border-bottom:1px solid #e6e8ec;vertical-align:top}
thead th{border-bottom:2px solid #c4c8d0}td{font-variant-numeric:tabular-nums}
.bar{display:inline-block;height:.7rem;background:#3a48d6;border-radius:2px;vertical-align:middle}
ul{margin:.3rem 0;padding-left:1.2rem}@media print{body{margin:0}h2{break-after:avoid}table{break-inside:avoid}}
`;

/** The report as a complete HTML document; empty when there is no result. */
export function buildReport(s: AppState): string {
  const r = s.results[0];
  const m = s.models[0];
  if (!r || !m) return '';
  const schema = m.schema;
  const task = schema.task;
  const labels = labelNames(schema);
  const forecast = schema.forecast;
  const out: string[] = [];
  const h2 = (t: string) => out.push(`<h2>${esc(t)}</h2>`);
  const p = (t: string, cls = '') => out.push(`<p${cls ? ` class="${cls}"` : ''}>${esc(t)}</p>`);

  out.push(`<h1>Model report: ${esc(schema.target)}</h1>`);
  p(`Written ${new Date(m.createdAt).toISOString().slice(0, 10)} by fasttree, in the browser. The data did not leave the computer.`, 'muted');
  const quality = qualitySentence(s);
  if (quality) p(quality, 'lead');
  const checked = checkedOnSentence(s);
  if (checked) p(checked);
  const suspect = tooGood(s);
  if (suspect) p(`Warning: this is almost too good, and nearly all of it comes from “${suspect}”. If that column is only filled in once “${schema.target}” is known, the model will fail on new rows.`, 'warn');

  h2('Data');
  const rows: (string | number)[][] = [];
  if (s.fileName) rows.push(['File', s.fileName]);
  if (s.trainedOn) rows.push(['Rows', `${whole(s.trainedOn.rows)}${s.trainedOn.filter ? ` (where ${s.trainedOn.filter})` : ''}`]);
  if (s.droppedRows > 0) rows.push(['Rows left out', `${whole(s.droppedRows)} (${forecast ? 'no date or value, or too early in a history to look back from' : 'nothing readable in the column to predict'})`]);
  rows.push(['Predicts', `“${schema.target}”: ${forecast ? `a number over time, up to ${stepWords(forecast.step, forecast.horizon)} ahead` : TASKS[task]}`]);
  if (task !== 'regression') rows.push([task === 'multilabel' ? 'Labels' : 'Answers', labels.join(', ')]);
  if (r.checkedOn) rows.push(['Measured on', r.checkedOn.kind === 'test' ? `${whole(r.checkedOn.rows)} rows ${forecast ? 'at the end of the history, held back' : r.checkedOn.latest ? `with the latest dates in “${r.checkedOn.latest.column}” (from ${r.checkedOn.latest.from} on), set aside before the search` : 'set aside before the search'}` : `${whole(r.checkedOn.rows)} validation rows (no part set aside: too few rows)`]);
  out.push(table(['', ''], rows));
  for (const w of s.warnings) p(w.text, 'warn');

  h2('How it was made');
  const made: string[] = [
    `Gradient-boosted trees: ${resultLabel(r)}.`,
    `${whole(s.results.filter((x) => !x.blend).reduce((n, x) => n + x.trials, 0))} settings were tried; each was scored on rows held back from its training, and the number of boosting rounds was chosen by early stopping on them.`,
  ];
  if (forecast) {
    made.push(`The history was turned into rows: earlier values of “${schema.target}”, their averages and last change, other columns as they were when the forecast is made, and the calendar of the date. The model predicts the change since the look-ahead distance.`);
    made.push(`Look-aheads with a model of their own: ${stepsOf(forecast).map((x) => x.horizon).join(', ')} steps. ${forecast.grid ? 'Steps follow the calendar; missing dates take the value before them.' : 'Steps are rows of the file.'}`);
    if (forecast.known && forecast.known.length > 0) made.push(`Taken as known in advance: ${forecast.known.join(', ')}.`);
    made.push('The latest fifth of the dates was held back for the check; of the rest, the latest fifth chose the settings.');
  } else if (r.checkedOn?.kind === 'test') {
    made.push(r.checkedOn.latest ? 'The latest fifth of the rows by date was set aside before the search, the search validated on the latest of the rest, and the rows set aside were used once, to produce the numbers in this report. The model that is kept was then trained on every row, the latest included, with the chosen settings.' : 'A fifth of the rows was set aside before the search and used once, to produce the numbers in this report. The model that is kept was then trained on every row with the chosen settings.');
  }
  if (schema.balanced) made.push('Rare answers were weighted up in training, so that each answer counts the same in total.');
  if (schema.calibration || schema.calibrations) made.push(`Its chances were corrected to match how often the answer turned out true (a logistic correction${schema.calibrations ? ` per ${task === 'multilabel' ? 'label' : 'category'}` : ''} fitted on the validation rows).`);
  if (forecast?.fill === 'zero') made.push('A missing date counts as 0.');
  if (forecast?.holidays) made.push(`It is told of the public holidays of ${HOLIDAY_COUNTRIES[forecast.holidays] ?? forecast.holidays}.`);
  if (schema.threshold !== undefined) made.push(`The second answer is given from a chance of ${percent(schema.threshold, 1)} on.`);
  const rules = Object.entries(schema.monotone ?? {});
  if (rules.length > 0) made.push(`Made to keep to a direction: ${rules.map(([n, d]) => `${n} (higher never ${d === 1 ? 'lowers' : 'raises'} the answer)`).join(', ')}.`);
  out.push(`<ul>${made.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`);

  h2('How good it is');
  const sc = r.scores;
  const scores: (string | number)[][] = [];
  if (sc.mae !== undefined) scores.push(['Off by, on average (MAE)', plainNumber(sc.mae)]);
  if (sc.r2 !== undefined) scores.push(['Share of the spread explained (R²)', formatNumber(sc.r2)]);
  if (sc.accuracy !== undefined) scores.push([`Right${schema.threshold !== undefined ? ' at a cut-off of 50%' : ''}`, percent(sc.accuracy)]);
  if (sc.auc !== undefined) scores.push(['AUC', formatNumber(sc.auc)]);
  const c = r.check;
  if (c?.kind === 'table' && c.card) {
    scores.push(['Gini', percent(c.card.gini)]);
    scores.push(['KS', percent(c.card.ks)]);
  }
  if (c?.kind === 'backtest') scores.push([`Repeating the value from ${c.ahead} earlier would be off by`, plainNumber(c.naiveMae)]);
  out.push(table(['', ''], scores));
  if (c?.kind === 'table') {
    const counts = c.cut ? tableAt(c.cut, schema.threshold ?? 0.5) : c.counts;
    if (counts.length <= 8) {
      out.push(`<p>True answer (rows) against the answer given (columns):</p>`);
      out.push(table(['', ...labels], counts.map((row, i) => [labels[i] ?? String(i), ...row.map(whole)])));
    }
    if (c.card) {
      let found = 0;
      const total = c.card.deciles.reduce((n, d) => n + d.hits, 0);
      out.push(`<p>Rows sorted by the chance given, in tenths:</p>`);
      out.push(table(['Tenth', 'Chance given', 'Rows', `“${labels[1] ?? ''}”`, 'Share', 'Found so far'], c.card.deciles.map((d, i) => {
        found += d.hits;
        return [i + 1, `${percent(d.from)} to ${percent(d.to)}`, whole(d.rows), whole(d.hits), percent(d.hits / d.rows), total > 0 ? percent(found / total, 0) : '–'];
      })));
    }
    if (c.reliability) {
      out.push(`<p>The chance it gave against how often “${esc(labels[1] ?? '')}” was true:</p>`);
      out.push(table(['It said about', 'Was true', 'Rows'], c.reliability.map((b) => [percent(b.stated), percent(b.rate), whole(b.rows)])));
    }
  }
  if (c?.kind === 'labels') {
    out.push(table(['Label', 'Rows with it', 'Found', 'Right when it says so'], c.tables.map((t, k) => {
      const tp = t[1]?.[1] ?? 0;
      const pos = tp + (t[1]?.[0] ?? 0);
      const said = tp + (t[0]?.[1] ?? 0);
      return [labels[k] ?? String(k), whole(pos), pos > 0 ? percent(tp / pos) : '–', said > 0 ? percent(tp / said) : '–'];
    })));
  }
  if (c?.kind === 'backtest') {
    if (c.periods && c.periods.length > 1) {
      out.push(`<p>The held-back dates, period by period; for each the model had learned only from the dates before it:</p>`);
      out.push(table(['Dates', 'Rows', 'Off by, on average', 'Repeating the earlier value'], c.periods.map((x) => [`${x.from} to ${x.to}`, whole(x.rows), plainNumber(x.mae), plainNumber(x.naiveMae)])));
    }
    if (c.steps && c.steps.length > 1) {
      out.push(table(['Steps ahead', 'Off by, on average', 'Repeating the earlier value'], c.steps.map((x) => [x.ahead, plainNumber(x.mae), plainNumber(x.naiveMae)])));
    }
  }

  if (r.examples && r.examples.length > 0) {
    h2('Three rows, and why it answered as it did');
    p(`Taken from the rows it was checked on. The answers are the ones it gave before it had learned from these rows; the reasons come from the finished model, which has. The reasons are the columns that moved the answer most, ${task === 'regression' ? 'in the units of the answer' : 'in the model’s own score, so read them for direction and relative size'}.`, 'muted');
    for (const ex of r.examples) {
      const a = ex.answer;
      const said = a.probability !== null ? `${a.prediction} (${percent(a.probability, 0)} sure)` : a.prediction;
      out.push(`<p><strong>${esc(ex.title)}.</strong> It answered ${esc(said)}; the true answer was ${esc(ex.actual === '' ? 'empty' : ex.actual)}.</p>`);
      const top = a.reasons.filter((x) => x.amount !== 0).slice(0, 5);
      out.push(table(['Column', 'Value in this row', task === 'regression' ? 'Moved the answer by' : 'Spoke'], top.map((x) => [
        x.name, x.value === '' ? '(empty)' : x.value,
        task === 'regression' ? `${x.amount > 0 ? '+' : '−'}${plainNumber(Math.abs(x.amount))}` : `${x.amount > 0 ? 'for' : 'against'} this answer`,
      ])));
    }
  }

  const worst = r.check?.kind === 'backtest' ? undefined : r.surprises;
  if (worst && worst.rows.length > 0) {
    h2('Rows it got most wrong');
    p('From the rows set aside for the check, before the model had learned from them. Worth checking for typing mistakes or unusual cases. Row numbers are as a spreadsheet shows them, with the column names in row 1.', 'muted');
    const cell = (v: string): string => (v === '' ? '(empty)' : v);
    out.push(table(['Row', `True “${schema.target}”`, 'Its answer', ...worst.columns], worst.rows.map((x) => [
      whole(x.row), cell(x.actual), x.sure !== undefined ? `${cell(x.answer)} (${percent(x.sure, 0)} sure)` : cell(x.answer), ...x.cells.map(cell),
    ])));
  }

  h2('What it pays attention to');
  const top = [...r.importance].filter((f) => f.gain > 0).sort((a, b) => b.gain - a.gain).slice(0, 15);
  const max = top[0]?.gain ?? 1;
  out.push(`<table><tbody>${top.map((f) => `<tr><th>${esc(f.name)}</th><td><span class="bar" style="width:${((f.gain / max) * 12).toFixed(2)}rem"></span> ${Math.round((f.gain / max) * 100)}%</td></tr>`).join('')}</tbody></table>`);
  p('Each column compared with the most useful one (by gain). A column that matters here is one the model leans on, not proof that it causes the answer.', 'muted');
  if (s.groups.summary) {
    const g = s.groups.summary;
    h2(`Groups by “${g.column}”`);
    out.push(table(
      ['Group', 'Rows', ...(g.task === 'regression' ? ['Off by', 'Leans'] : g.task === 'binary' ? ['Given the second answer', 'Found', 'False alarms', 'Right'] : ['Right'])],
      g.groups.map((x) => [x.group, whole(x.rows), ...(g.task === 'regression'
        ? [plainNumber(x.mae ?? NaN), plainNumber(x.bias ?? NaN)]
        : g.task === 'binary'
          ? [percent(x.given ?? 0), x.caught == null ? '–' : percent(x.caught), x.falseAlarms == null ? '–' : percent(x.falseAlarms), percent(x.right ?? 0)]
          : [percent(x.right ?? 0)])]),
    ));
    p('Measured on the rows set aside. Small groups differ by chance alone.', 'muted');
  }

  h2('Columns used');
  out.push(table(['Column', 'Read as', 'Usual value'], schema.features.map((f) => [f.name, f.kind === 'numeric' ? 'number' : `category (${(f.categories ?? []).length} values)`, f.typical ?? ''])));

  h2('Settings');
  for (const x of s.results.filter((y) => !y.blend)) {
    out.push(`<p><strong>${esc(engineLabel(x.engine, x.version))}</strong>, ${whole(x.rounds)} boosting rounds${r.blend ? `, ${percent(x.engine === r.engine ? r.blend.weight : 1 - r.blend.weight, 0)} of the mix${r.blend.weights ? ' on average (each category or label has its own share)' : ''}` : ''}</p>`);
    out.push(table(['Parameter', 'Range searched', 'Chosen'], SPACES[x.engine].map((sp) => [sp.name, `${sp.low} – ${sp.high}${sp.log ? ' (log)' : ''}`, x.params[sp.name] === undefined ? '–' : formatNumber(x.params[sp.name]!)])));
  }

  h2('Limits');
  const limits = [
    'The numbers above describe rows like the ones in this file. Where the model is used on rows that differ (another period, market, or kind of customer), expect it to do worse; the page compares each new file with the training rows and says when they differ.',
    'It finds patterns, not causes: changing a column for a person does not change what will happen to them.',
    'It has not been checked for fairness beyond any group comparison shown here, and it is not a substitute for the review a regulated decision needs.',
  ];
  if (forecast) limits.push('A forecast extends past patterns. It knows nothing of events that have not happened before, and for prices on a market it will rarely beat repeating the last value.');
  if (r.checkedOn?.kind === 'validation') limits.push('With this few rows no part could be set aside: the numbers come from the rows the settings were chosen on and are a little optimistic.');
  out.push(`<ul>${limits.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`);

  return `<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Model report: ${esc(schema.target)}</title><style>${STYLE}</style></head><body>\n${out.join('\n')}\n</body></html>\n`;
}
