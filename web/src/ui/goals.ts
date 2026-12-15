// The first suggestions after a file opens, the verdict on a finished model, and the one line that
// says what will happen. All plain functions of the state, so they can be tested without a page.
import { dayNumber, stepOf, stepWords } from '../data/forecast';
import type { ColumnInfo } from '../data/detect';
import { BUDGET_MS, alsoChosen, dateColumns, featureChoices, forecastChoice, plainNumber, rowsLabel, testByChosen, trainingTask, type AppState, type GoalChoice } from './state';

export interface Goal { id: string; label: string; note: string; choice: GoalChoice }

const ANSWER_NAMES = /^(species|class|label|target|outcome|result|status|type|category|grade|quality|churn(ed)?|default(ed)?|approved|survived|diagnosis|segment|response|y)$/i;
const AMOUNT_NAMES = /(price|sales|revenue|close|amount|total|cost|value|demand|income|salary|score|visits|sold|charges|count)/i;

/** Two or three things worth predicting in the file, best first. */
export function goals(s: AppState): Goal[] {
  const csv = s.csv;
  if (!csv) return [];
  const own = csv.columns.filter((c) => c.derivedFrom === undefined && !c.made && csv.headers.includes(c.name));
  const numbers = own.filter((c) => c.kind === 'numeric');
  const answers = own.filter((c) => c.kind === 'categorical' && c.distinct >= 2 && c.distinct <= 20);
  // A name that says so, else the last column: that is where people put the answer.
  const pick = (list: ColumnInfo[], names: RegExp): ColumnInfo | undefined => list.filter((c) => names.test(c.name.trim())).at(-1) ?? list.at(-1);
  const out: Goal[] = [];

  const date = dateColumns(s)[0];
  const over = date === undefined ? undefined : pick(numbers.filter((c) => !/volume|market|cap$/i.test(c.name)), /close|price|sales|revenue|demand|visits|sold|total/i) ?? numbers.at(-1);
  if (date !== undefined && over) {
    const order = csv.reading.dates[date]!;
    const col = csv.headers.indexOf(date);
    const dated = csv.preview.map((r) => dayNumber(r[col] ?? '', order)).filter((d): d is number => d !== null);
    const days = [...new Set(dated)].sort((a, b) => a - b);
    const repeated = days.length < dated.length;
    // Several rows per date: one history per value of some column, when there is one that fits.
    const series = repeated ? answers.find((c) => {
      const i = csv.headers.indexOf(c.name);
      const seen = new Set(csv.preview.map((r, k) => `${dated[k]}|${r[i]}`));
      return seen.size === csv.preview.length;
    }) : undefined;
    if (days.length > 5 && (!repeated || series)) {
      const step = stepOf([{ days }]);
      const horizon = step.unit === 'month' ? 6 : step.unit === 'weekday' ? 5 : 7;
      const ahead = stepWords(step, horizon);
      const forecast = { date, series: series?.name ?? null, horizon };
      const each = series ? `, for each “${series.name}”` : '';
      out.push({ id: 'forecast', label: `Forecast ${over.name} for the next ${ahead.replace(/^1 /, '')}`, note: `A value for every date, with a range${each}`, choice: { target: over.name, task: 'regression', forecast } });
      out.push({ id: 'direction', label: `Will ${over.name} be higher in ${ahead.replace(/^1 /, 'a ')}?`, note: `Up or not, with the chance${each}`, choice: { target: over.name, task: 'regression', forecast: { ...forecast, what: 'direction' } } });
    }
  }
  const named = answers.filter((c) => ANSWER_NAMES.test(c.name.trim())).at(-1);
  const lastName = csv.headers.filter((h) => own.some((c) => c.name === h && c.kind !== 'skip')).at(-1);
  const answer = named ?? (answers.some((c) => c.name === lastName) ? answers.at(-1) : undefined);
  const amount = numbers.filter((c) => AMOUNT_NAMES.test(c.name)).at(-1) ?? numbers.at(-1);
  const classGoal = (c: ColumnInfo): Goal => ({ id: 'class', label: `Predict ${c.name} from the other columns`, note: `One of ${c.distinct} answers for each row`, choice: { target: c.name, task: null, forecast: null } });
  const numberGoal = (c: ColumnInfo): Goal => ({ id: 'number', label: `Predict ${c.name} from the other columns`, note: 'A number for each row', choice: { target: c.name, task: 'regression', forecast: null } });
  if (answer) out.push(classGoal(answer));
  if (amount && (out.length < 2 || !date)) out.push(numberGoal(amount));
  const other = answers.filter((c) => c !== answer).at(-1);
  if (out.length < 2 && other) out.push(classGoal(other));
  return out.slice(0, 3);
}

export interface Verdict {
  level: 'good' | 'useful' | 'weak' | 'none';
  title: string;
  /** Why, in a sentence. */
  why: string;
  /** What to try next. */
  next: string;
}

const percent = (v: number): string => `${(v * 100).toLocaleString('en-US', { maximumFractionDigits: 0 })}%`;
const precise = (v: number): string => `${(v * 100).toLocaleString('en-US', { maximumFractionDigits: 1 })}%`;
const TITLES = { good: 'Good', useful: 'Useful', weak: 'Weak', none: 'No better than guessing' } as const;

/** Is the model any good? In words, judged against the simplest answers on the same rows. */
export function verdict(s: AppState): Verdict | null {
  const r = s.results[0];
  const schema = s.models[0]?.schema;
  if (!r || !schema) return null;
  const target = `“${schema.target}”`;
  const few = (r.checkedOn?.rows ?? 1e9) < 100 ? ' More rows would help most.' : '';
  if (r.check?.kind === 'backtest') {
    const { mae, naiveMae, keep, ahead } = r.check;
    const gain = naiveMae > 0 ? 1 - mae / naiveMae : 1;
    const beat = `Its misses are ${percent(Math.max(0, gain))} smaller than those of simply repeating the last value`;
    if (keep === 0 || gain < 0.02) {
      return {
        level: 'none', title: TITLES.none,
        why: `Nothing in this history says where ${target} goes over the next ${ahead.replace(/^1 /, '')}: repeating the last value is as close.${keep === 0 ? ' So that is what the forecast does.' : ''}`,
        next: `Ask an easier question, such as how far it will move or whether it will be higher, or add columns that are known before ${target} changes.`,
      };
    }
    if (gain < 0.1) return { level: 'weak', title: TITLES.weak, why: `${beat}.`, next: 'Try a shorter look ahead, or add columns that are known in advance, such as planned prices or holidays.' };
    return gain < 0.3
      ? { level: 'useful', title: TITLES.useful, why: `${beat}.`, next: 'Columns known in advance (promotions, holidays) often help further.' }
      : { level: 'good', title: TITLES.good, why: `${beat}.`, next: 'Forecast from the data on screen under Predict.' };
  }
  const base = r.baselines;
  const line = base?.linear;
  if (schema.task === 'regression') {
    const mae = r.scores.mae;
    const guess = base?.simple.mae;
    let gain: number;
    let why: string;
    if (mae !== undefined && guess !== undefined && guess > 0) {
      gain = 1 - mae / guess;
      why = gain < 0.02 ? `Always answering the middle value is off by ${plainNumber(guess)}, and the model by ${plainNumber(mae)}.` : `It is off by ${plainNumber(mae)} on average; always answering the middle value would be off by ${plainNumber(guess)}, so it removes ${percent(gain)} of the error.`;
    } else {
      gain = r.scores.r2 === undefined ? 0.4 : 1 - Math.sqrt(Math.max(0, 1 - r.scores.r2));
      why = `It explains ${percent(Math.max(0, r.scores.r2 ?? 0))} of the differences in ${target}.`;
    }
    const level = gain < 0.05 ? 'none' : gain < 0.2 ? 'weak' : gain < 0.5 ? 'useful' : 'good';
    const plain = mae !== undefined && line?.mae !== undefined && line.mae <= mae * 1.02 && level !== 'none' ? ' A plain straight-line model does about as well here.' : '';
    return { level, title: TITLES[level], why: why + plain, next: nextStep(level, target, few) };
  }
  const right = r.scores.accuracy;
  const common = base?.simple.accuracy ?? commonShare(s);
  if (right === undefined || common === null) return null;
  const gain = common < 1 ? (right - common) / (1 - common) : 0;
  const auc = r.scores.auc;
  // With rare answers the share right says little; how well the rows are put in order says more.
  const order = schema.task === 'binary' && auc !== undefined ? (auc - 0.5) * 2 : null;
  const strength = order === null ? gain : Math.max(gain, order * 0.9);
  // Weeks that overlap say the same thing twice: a score whose range still holds plain guessing is none.
  const noise = schema.forecast?.what === 'direction' && r.range !== undefined && r.range.low <= common && (auc ?? 0.5) < 0.65;
  const level = noise || strength < 0.08 ? 'none' : strength < 0.35 ? 'weak' : strength < 0.7 ? 'useful' : 'good';
  const always = schema.task === 'multilabel' ? 'always giving each label its usual answer' : 'always giving the most common answer';
  let why = `It is right ${precise(right)} of the time; ${always} would be right ${precise(common)}.`;
  if (gain < 0.08 && order !== null && level !== 'none') why += ` It does put the likelier rows first (AUC ${auc!.toFixed(2)}): use its chances, or move the cut-off.`;
  if (level !== 'none' && line?.accuracy !== undefined && line.accuracy >= right - 0.002 && (auc === undefined || (line.auc ?? 0) >= auc - 0.005)) why += ' A plain straight-line model does about as well here.';
  return { level, title: TITLES[level], why, next: nextStep(level, target, few) };
}

function nextStep(level: Verdict['level'], target: string, few: string): string {
  if (level === 'none') return `These columns say next to nothing about ${target}. Add ones that could explain it, or predict another column.${few}`;
  if (level === 'weak') return `Add columns that could explain ${target}, or make one from those you have (a ratio, a difference).${few}`;
  if (level === 'useful') return `Use it where a miss now and then is fine. More rows, or a column that says more, would lift it.${few}`;
  return `Try a row under Predict and see whether its reasons make sense.${few}`;
}

/** For results of an older version: the share of the commonest answer in the check. */
function commonShare(s: AppState): number | null {
  const c = s.results[0]?.check;
  if (c?.kind !== 'table') return null;
  const rows = c.counts.map((r) => r.reduce((a, b) => a + b, 0));
  const all = rows.reduce((a, b) => a + b, 0);
  return all > 0 ? Math.max(...rows) / all : null;
}

/** The band a score would likely fall in, in words; null without one. */
export function rangeWords(s: AppState): string | null {
  const r = s.results[0]?.range;
  if (!r) return null;
  const show = (v: number): string => (r.metric === 'mae' ? plainNumber(v) : `${Math.round(v * 100)}%`);
  const what = r.metric === 'mae' ? 'off by' : 'right';
  const between = show(r.low) === show(r.high) ? `about ${show(r.low)}` : `${show(r.low)} to ${show(r.high)}`;
  const did = r.metric === 'mae' ? 'it was off by' : 'it was right';
  const swing = r.repeats && show(r.repeats.low) !== show(r.repeats.high) ? ` Trained and checked ${r.repeats.times} more times on other splits of the rows, ${did} ${show(r.repeats.low)} to ${show(r.repeats.high)}${r.metric === 'mae' ? '' : ' of the time'}.` : '';
  // The band of a small file comes from every row; the score above from the few set aside. When
  // the two disagree, say which to go by rather than leave the person to wonder.
  const top = s.results[0];
  const headline = r.metric === 'mae' ? top?.scores.mae : top?.scores.accuracy;
  const aside = top?.checkedOn?.rows;
  const outside = r.repeats && headline !== undefined && Number.isFinite(headline) && (headline < r.low || headline > r.high) && show(headline) !== show(r.low) && show(headline) !== show(r.high);
  const which = outside ? ` The score above comes from only ${aside ? `${aside.toLocaleString('en-US')} rows` : 'the rows'} set aside, so it moves more; this range is the steadier guide.` : '';
  return `On other rows like these, expect ${what} ${between}${r.metric === 'mae' ? ' on average' : ' of the time'}.${swing}${which}`;
}

/** How sure the likely range given with each number is, in words; null when the best model has none. */
export function likelyWords(s: AppState): string | null {
  const r = s.models[0]?.schema.likely;
  if (!r) return null;
  const width = r.times > 0 ? `about ${Math.round(r.times * 100) || '<1'}% either side of it` : `about ${plainNumber(r.plus)} either side of it`;
  return `Each predicted number comes with a likely range, ${width}. On ${r.rows.toLocaleString('en-US')} rows the model had not learned from, ${Math.round(r.cover * 10)} in 10 true answers landed inside the range shown.`;
}

export type PipePart = 'rows' | 'columns' | 'goal' | 'engines' | 'check' | 'time';
export interface Pipe { part: PipePart; text: string; title: string; done: boolean }

const TASK_SHORT = { regression: 'a number', binary: 'one of two answers', multiclass: 'one of several', multilabel: 'several labels' } as const;

/** What will happen, part by part, from the choices on screen. */
export function pipeline(s: AppState): Pipe[] {
  if (!s.csv) return [];
  const f = forecastChoice(s);
  const task = trainingTask(s);
  const n = featureChoices(s).length;
  const latest = testByChosen(s);
  const also = alsoChosen(s).length;
  const goal = s.target === null ? 'choose what to predict'
    : f ? `${f.what === 'direction' ? 'up or down' : f.what === 'swing' ? 'size of the move' : 'forecast'} of ${s.target}, ${f.horizon} ${f.horizon === 1 ? 'step' : 'steps'} ahead`
      : `${also > 0 ? `${also + 1} columns` : s.target}${task ? `, ${TASK_SHORT[task]}` : ''}`;
  const seconds = BUDGET_MS[s.effort] / 1000;
  return [
    { part: 'rows', text: rowsLabel(s), title: 'Use only some of the rows', done: true },
    { part: 'columns', text: `${n} ${n === 1 ? 'column' : 'columns'}`, title: 'Choose the columns to learn from', done: n > 0 },
    { part: 'goal', text: goal, title: 'Choose what to predict', done: s.target !== null && s.task !== null },
    { part: 'engines', text: s.engines === 'both' ? 'XGBoost + LightGBM' : s.engines === 'xgboost' ? 'XGBoost' : 'LightGBM', title: 'Choose the libraries', done: true },
    { part: 'time', text: s.hand.on ? 'your settings' : `search ${seconds < 60 ? `${seconds} s` : `${seconds / 60} min`}`, title: 'Choose how long to search, or set it by hand', done: true },
    { part: 'check', text: f || latest !== null ? 'check on latest 20%' : s.csv.rows < 200 ? 'check on held-back rows' : 'check on 20%', title: 'Choose the rows it is checked on', done: true },
  ];
}

