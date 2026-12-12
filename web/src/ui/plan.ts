// What the page has decided about the column to predict, what else it could do with it, and what
// pressing Train will do: all in words, from the choices on screen. Nothing here trains anything.
import { TEST_MIN_ROWS } from '../data/split';
import type { Task } from '../types';
import { HOLIDAY_COUNTRIES } from '../data/holidays';
import { BUDGET_MS, dateColumns, featureChoices, forecastChoice, rulesChosen, taskOptions, testByChosen, trainingTask, type AppState } from './state';

/** A way to predict the column: one of the kinds of model, or a number followed over time. */
export type Kind = Task | 'forecast';

export interface KindChoice {
  kind: Kind;
  label: string;
  /** What a model of this kind gives back. */
  does: string;
  chosen: boolean;
  possible: boolean;
  /** Why it cannot be chosen; null when it can. */
  why: string | null;
  /** The page's own pick for this column. */
  suggested: boolean;
}

const whole = (n: number): string => n.toLocaleString('en-US');

/** What was counted in the column, in a sentence; null before the column has been looked at. */
export function factsSentence(s: AppState): string | null {
  const d = s.detection;
  if (!d || !d.ok || !d.facts || s.target === null) return null;
  const f = d.facts;
  const kind = f.numbers === f.filled ? (f.whole ? 'all whole numbers' : 'all numbers, some with decimals')
    : f.numbers >= 0.95 * f.filled ? `${whole(f.numbers)} of them numbers (the few others are left out)`
      : f.numbers === 0 ? 'all text' : `${whole(f.numbers)} of them numbers, the rest text, so it is read as text`;
  return `“${s.target}” has ${whole(f.filled)} filled ${f.filled === 1 ? 'cell' : 'cells'}${f.empty > 0 ? ` and ${whole(f.empty)} empty` : ''}, ${kind}, with ${whole(f.distinct)} different ${f.distinct === 1 ? 'value' : 'values'}.`;
}

/** Every way the column could be predicted, with why the ones that cannot be chosen cannot. */
export function kindChoices(s: AppState): KindChoice[] {
  const d = s.detection;
  if (!d || !d.ok || s.target === null || s.detecting > 0) return [];
  const options = taskOptions(s);
  const forecasting = forecastChoice(s) !== null;
  const training = trainingTask(s);
  const isNumber = options.includes('regression');
  const n = d.facts?.distinct ?? d.classLabels.length;
  const hasDates = dateColumns(s).length > 0;
  const values = `${whole(n)} different values`;
  const row = (kind: Kind, label: string, does: string, why: string | null): KindChoice => {
    const possible = kind === 'forecast' ? isNumber && hasDates : options.includes(kind);
    const chosen = kind === 'forecast' ? forecasting : !forecasting && (training === kind);
    return { kind, label, does, chosen, possible, why: possible ? null : why, suggested: kind === d.task };
  };
  return [
    row('regression', 'A number', 'An amount for each row: a price, a duration, a score. Each row is taken on its own.',
      'The column holds text, and an amount cannot be made of text.'),
    row('binary', 'One of two answers', 'One of the two values for each row, with its chance: yes or no, paid or not.',
      `The column has ${values}, not two.`),
    row('multiclass', 'One of several categories', 'One of the values for each row, with a chance for every value.',
      n === 2 ? 'The column has only two different values: that is “one of two answers”.'
        : isNumber ? `The column has ${values}: too many to be categories (at most 50).` : `The column has ${values}.`),
    row('multilabel', 'Several labels at once', 'For every label, whether the row has it. A row can have none, one or many.',
      'No cells list several values (separated by “;”, “|” or “,”). For several yes/no columns, choose “one of two answers” and add the other columns below.'),
    row('forecast', 'A number over time', 'The next values after the end of the history, from the dates and the earlier values. Rows are taken in date order, not on their own.',
      !isNumber ? 'Only a number can be forecast.' : 'The file has no column that reads as a date.'),
  ];
}

const TASK_GOAL: Record<Task, string> = {
  regression: 'squared error: being far off counts much more than being a little off',
  binary: 'log loss: a confident wrong chance costs most',
  multiclass: 'log loss over all categories: a confident wrong chance costs most',
  multilabel: 'log loss, averaged over the labels; one two-answer model per label',
};

const libraries = (s: AppState): string => (s.engines === 'both' ? 'XGBoost and LightGBM' : s.engines === 'xgboost' ? 'XGBoost' : 'LightGBM');

/** What pressing Train will do with the choices on screen, step by step. Empty until training is possible. */
export function trainingPlan(s: AppState): { title: string; text: string }[] {
  const task = trainingTask(s);
  if (!s.csv || task === null || s.target === null || !s.detection?.ok) return [];
  const rows = s.csv.rows;
  const forecast = forecastChoice(s);
  const features = featureChoices(s);
  const numbers = features.filter((f) => f.kind === 'numeric').length;
  const categories = features.length - numbers;
  const out: { title: string; text: string }[] = [];
  const latest = testByChosen(s);
  const minutes = Math.round(BUDGET_MS[s.effort] / 60_000 * 10) / 10;
  const time = minutes < 1 ? `${Math.round(BUDGET_MS[s.effort] / 1000)} seconds` : `${minutes} ${minutes === 1 ? 'minute' : 'minutes'}`;

  if (forecast) {
    out.push({
      title: 'Build rows from the history',
      text: `The rows are put in date order${forecast.series !== null ? `, separately for each “${forecast.series}”` : ''}, and a missing date ${forecast.fill === 'zero' ? 'counts as 0' : 'takes the value before it'}. For each date a row is made from what was known ${forecast.horizon} ${forecast.horizon === 1 ? 'step' : 'steps'} earlier: earlier values of “${s.target}” and their averages, the other ticked columns as they were then${(forecast.known ?? []).length > 0 ? `, ${forecast.known!.map((c) => `“${c}”`).join(', ')} as planned for the date itself` : ''}, ${forecast.holidays ? `the public holidays of ${HOLIDAY_COUNTRIES[forecast.holidays] ?? forecast.holidays} (if a step is a day), ` : ''}and the date’s month, weekday and so on. The model learns the change since then, not the level.`,
    });
    out.push({
      title: 'Hold back the latest dates',
      text: 'The latest fifth of the dates is kept for the final check. Of the rest, the latest fifth is used to choose settings. Nothing later than a forecast’s own starting point is ever shown to it.',
    });
  } else {
    out.push({
      title: 'Set rows aside',
      text: rows >= TEST_MIN_ROWS && latest !== null
        ? `Of the ${whole(rows)} rows, the fifth with the latest dates in “${latest}” is set aside and not looked at until the end, so the model is judged on a time after the one it learned from. Settings are chosen on the latest of the remaining rows.`
        : rows >= TEST_MIN_ROWS
        ? `Of the ${whole(rows)} rows, about ${whole(Math.round(rows * 0.2))} (a fifth, picked at random${task === 'regression' ? '' : ' with each answer in its share'}) are set aside and not looked at until the end.`
        : `With ${whole(rows)} rows there are too few to set a part aside (it takes ${TEST_MIN_ROWS}), so the model is judged on the rows the settings are chosen on, which flatters it a little.`,
    });
    const parts: string[] = [];
    if (numbers > 0) parts.push(`${whole(numbers)} number ${numbers === 1 ? 'column is' : 'columns are'} used as ${numbers === 1 ? 'it is' : 'they are'}, without scaling`);
    if (categories > 0) parts.push(`${whole(categories)} category ${categories === 1 ? 'column is' : 'columns are'} turned into codes that the trees split into groups (no one-hot columns)`);
    out.push({
      title: 'Prepare the columns',
      text: `${parts.join('; ')}. Empty cells stay empty: the trees learn which way to send them. Dates are used through their year, month, day and weekday.${task !== 'regression' && s.balance ? ' Rare answers are weighted up so that each answer counts the same in total.' : ''}`,
    });
  }
  const rules = Object.entries(rulesChosen(s));
  out.push({
    title: s.hand.on ? 'Train with your settings' : 'Search for good settings',
    text: s.hand.on ? `No search: ${libraries(s)} with your settings, ${whole(s.hand.rounds)} rounds of trees ${s.hand.depth} deep at a learning rate of ${s.hand.rate}.` : `${s.engines === 'both' ? 'Two libraries of boosted trees, XGBoost and LightGBM, take turns' : `${libraries(s)} is tried`} for ${time}. Each attempt trains with one set of settings and is scored on rows held back from it (${forecast ? 'the later dates' : latest !== null && rows >= TEST_MIN_ROWS ? 'the latest of the remaining dates' : rows * 0.8 < 2000 ? 'each fifth in turn' : 'one fifth'}); it stops adding trees when that score stops improving. The first attempt uses the libraries’ defaults, later ones aim near what worked. They aim at ${forecast ? TASK_GOAL.regression : TASK_GOAL[task]}.${rules.length > 0 ? ` Throughout, ${rules.map(([name, r]) => `a higher “${name}” may never ${r === 1 ? 'lower' : 'raise'} the answer`).join(' and ')}.` : ''}`,
  });
  const after: string[] = [];
  if (forecast) after.push('The held-back dates are walked through in order, the model learning again before each stretch, and its misses are compared with simply repeating the earlier value. Near look-aheads get models of their own.');
  else if (rows >= TEST_MIN_ROWS) after.push('The best model of each library is scored once on the rows set aside: every number and chart you then see comes from those rows.');
  if (!forecast && task !== 'regression' && rows >= TEST_MIN_ROWS && (task === 'binary' || !s.balance)) after.push('Its chances are corrected so that “70%” means right about 7 times in 10.');
  if (s.engines === 'both') after.push('A mix of the two libraries is tried and offered if it does better.');
  after.push(`The models you keep are trained once more on ${forecast ? 'the whole history' : 'every row'}.`);
  out.push({ title: 'Check and finish', text: after.join(' ') });
  return out;
}
