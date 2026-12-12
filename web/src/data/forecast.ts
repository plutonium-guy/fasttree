// Forecasting: a history over time turned into rows a tree model can learn from.
//
// A model answers "what will the value be H steps from now?". Every row describes one moment of
// one series using only what was known H steps earlier: earlier values of the column, their
// averages and changes, the other columns as they were then, and the calendar of the moment
// itself (plus any column the person says is known in advance). What it predicts is the change
// since that earlier value, so a series that keeps climbing can be followed beyond the values
// seen in training. Several such models are kept, one per look-ahead, so that the nearest steps
// are forecast from the newest values.
import { HOLIDAY_COUNTRIES, daysToHoliday, isHoliday } from './holidays';
import type { Table } from './csv';
import { isMissing, parseNumber } from './detect';
import { DataError, type Schema } from './encode';
import { DATE_PARTS, dateParts, datePartName, type DateOrder } from './reading';

/** How far apart the moments of a series are. `weekday`: every day but Saturday and Sunday, as in market or office data. */
/** For months, `dom` is the day of the month the dates fall on (31: the last day, whatever the month). Absent in older files. */
export type Step = { unit: 'day'; n: number } | { unit: 'weekday'; n: 1 } | { unit: 'month'; n: number; dom?: number };

/** What the person chooses. */
export interface ForecastChoice {
  /** The date column. */
  date: string;
  /** The column naming the series (a shop, a product), or null for one series. */
  series: string | null;
  /** Steps to look ahead. */
  horizon: number;
  /** Columns whose future values are known when the forecast is made (a planned price, a holiday). These are also among `carried`. */
  known?: string[];
  /** A missing date means nothing happened: it counts as 0 instead of taking the value before it. */
  fill?: 'zero';
  /**
   * What is forecast. Absent: the value itself, at every step. `direction`: whether the value
   * `horizon` steps later is higher; `swing`: how far it will have moved by then, either way.
   */
  what?: 'direction' | 'swing';
  /** A country whose public holidays the model is told of (a code of `HOLIDAY_COUNTRIES`); daily histories only. */
  holidays?: string;
}

/** One look-ahead that has a model of its own. */
export interface StepModel {
  horizon: number;
  /**
   * How far the true value lay below and above the forecast on the held-back history (10th and
   * 90th percentile of the misses), where there were enough rows to say; per series when there
   * are several.
   */
  band?: [number, number];
  bands?: Record<string, [number, number]>;
  /** A mix of two libraries: the share of the main one at this look-ahead (0..1). Absent: the file's own share. */
  weight?: number;
  /**
   * The part of the change the model expects that is kept (0..1), as suited dates the model had not
   * learned from: 0 repeats the last known value. Absent: all of it.
   */
  keep?: number;
}

/** Kept in the model: everything needed to build the same columns from a later history. */
export interface ForecastSpec extends ForecastChoice {
  order: DateOrder;
  step: Step;
  /** Earlier values used: `H + offset` steps back, per offset. */
  offsets: number[];
  /** Averages over this many steps, ending H steps back. */
  windows: number[];
  /** Other columns, used as they were H steps back. */
  carried: string[];
  /** Calendar parts of the moment itself (column names such as "date (month)"). */
  calendar: string[];
  /**
   * Earlier values and averages are given as their difference from the value H steps back, so a
   * series that has drifted to levels never seen in training still looks familiar. Absent in files
   * of an older version: they are given as they are.
   */
  relative?: boolean;
  /** Those differences are further divided by the value H steps back, so that only proportions count. */
  scaled?: boolean;
  /** Steps follow the calendar: a missing date is filled with the value before it. Absent: steps are rows. */
  grid?: boolean;
  /**
   * The look-aheads with a model of their own, nearest first; the last is `horizon`. A step in
   * between uses the next one up. Absent in files of an older version: one model, for `horizon`.
   */
  steps?: StepModel[];
  /** Older files: the one model's range. */
  band?: [number, number];
  bands?: Record<string, [number, number]>;
}

export const MAX_HORIZON = 366;
const OFFSETS = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 23, 24, 27, 28, 51, 52];
const WINDOWS = [3, 7, 14, 28];
/** Share of the dates, the latest ones, held back to check the forecasts; and of the rest, to choose settings on. */
const CHECK_SHARE = 0.2;
const MIN_TRAIN_ROWS = 20;
const MIN_CHECK_ROWS = 5;

const DAY = 86_400_000;

/**
 * One series in time order. With a grid, positions follow the calendar: `y` and `rows` of a
 * missing date repeat the ones before it and `real` is false there. `rows` are row numbers of
 * the table; `byDay` finds the row of a date, valued or not.
 */
export interface Series { key: string; rows: number[]; days: number[]; y: number[]; real: boolean[]; byDay: Map<number, number> }

function column(t: Table, name: string): string[] {
  const i = t.headers.indexOf(name);
  const col = t.columns[i];
  if (i < 0 || !col) throw new DataError(`The column "${name}" is missing from this table.`);
  return col;
}

/** The day a date cell names, counted from 1970-01-01; null when it is not a date. */
export function dayNumber(cell: string, order: DateOrder): number | null {
  const p = dateParts(cell, order);
  return p ? Math.round(Date.UTC(p.year, p.month - 1, p.day) / DAY) : null;
}

export function isoDate(day: number): string {
  return new Date(day * DAY).toISOString().slice(0, 10);
}

/**
 * The table's rows as series in time order. Rows without a date are left out (`dropped`), and so
 * are rows without a value inside a history; rows without a value after its end are the future
 * (`future`), where columns known in advance are looked up.
 */
export function readSeries(t: Table, target: string, c: { date: string; series: string | null; order: DateOrder }): { series: Series[]; dropped: number; future: number } {
  const dates = column(t, c.date);
  const values = column(t, target);
  const names = c.series === null ? null : column(t, c.series);
  const by = new Map<string, { list: { row: number; day: number; y: number }[]; byDay: Map<number, number>; blank: number[] }>();
  let dropped = 0;
  for (let r = 0; r < t.rows; r++) {
    const day = dayNumber(dates[r] ?? '', c.order);
    const y = parseNumber(values[r] ?? '');
    const key = names ? (names[r] ?? '').trim() : '';
    if (day === null || (names && isMissing(key))) {
      dropped++;
      continue;
    }
    let g = by.get(key);
    if (!g) by.set(key, (g = { list: [], byDay: new Map(), blank: [] }));
    if (Number.isFinite(y)) {
      g.list.push({ row: r, day, y });
      g.byDay.set(day, r);
    } else {
      g.blank.push(day);
      if (!g.byDay.has(day)) g.byDay.set(day, r);
    }
  }
  const series: Series[] = [];
  let future = 0;
  for (const [key, g] of by) {
    const list = g.list;
    if (list.length === 0) {
      dropped += g.blank.length;
      continue;
    }
    list.sort((a, b) => a.day - b.day);
    for (let i = 1; i < list.length; i++) {
      if (list[i]!.day === list[i - 1]!.day) {
        if (/\d[T ]\d{1,2}:\d/.test(dates[list[i]!.row] ?? '')) {
          throw new DataError(`"${c.date}" holds times of day, and there are several rows for ${isoDate(list[i]!.day)}. Times are not used: a forecast needs one row per date. Add the rows of a day up first.`);
        }
        throw new DataError(
          c.series === null
            ? `There is more than one row for ${isoDate(list[i]!.day)}. A forecast needs one row per date. If the file holds several histories (one per shop, product, account…), choose the column that tells them apart.`
            : `"${key}" has more than one row for ${isoDate(list[i]!.day)}. A forecast needs one row per date in each series.`,
        );
      }
    }
    const last = list[list.length - 1]!.day;
    for (const d of g.blank) if (d > last) future++; else dropped++;
    series.push({ key, rows: list.map((x) => x.row), days: list.map((x) => x.day), y: list.map((x) => x.y), real: list.map(() => true), byDay: g.byDay });
  }
  return { series, dropped, future };
}

/** The usual distance between moments: whole months when the gaps look like months, else days. */
export function stepOf(series: { days: number[] }[]): Step {
  const gaps: number[] = [];
  for (const s of series) for (let i = 1; i < s.days.length; i++) gaps.push(s.days[i]! - s.days[i - 1]!);
  if (gaps.length === 0) return { unit: 'day', n: 1 };
  gaps.sort((a, b) => a - b);
  const g = gaps[(gaps.length - 1) >> 1]!;
  // No Saturday or Sunday anywhere in daily data: the steps are working days.
  if (g === 1 && series.every((s) => s.days.every((d) => !isWeekend(d))) && gaps.some((x) => x === 3)) return { unit: 'weekday', n: 1 };
  const n = g >= 29 && g <= 31 ? 1 : g >= 89 && g <= 92 ? 3 : g >= 181 && g <= 184 ? 6 : g >= 365 && g <= 366 ? 12 : 0;
  if (n === 0) return { unit: 'day', n: Math.max(1, g) };
  // The day of the month the history is kept on: the latest one seen (a history dated the 30th
  // has the 28th in February), or the last day when every date is a month's last.
  let dom = 1;
  let ends = true;
  for (const s of series) {
    for (const day of s.days) {
      const d = new Date(day * DAY);
      dom = Math.max(dom, d.getUTCDate());
      if (d.getUTCDate() !== new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 0)).getUTCDate()) ends = false;
    }
  }
  return { unit: 'month', n, dom: ends ? 31 : dom };
}

/** The day `k` steps after `day`. Months keep the day of the month where the month has it. */
export function addSteps(day: number, k: number, step: Step): number {
  if (step.unit === 'day') return day + k * step.n;
  if (step.unit === 'weekday') {
    let d = day;
    for (let i = 0; i < k; i++) {
      d++;
      while (isWeekend(d)) d++;
    }
    return d;
  }
  const d = new Date(day * DAY);
  const months = d.getUTCFullYear() * 12 + d.getUTCMonth() + k * step.n;
  const [year, month] = [Math.floor(months / 12), months % 12];
  const lastOf = (y: number, m: number) => new Date(Date.UTC(y, m + 1, 0)).getUTCDate();
  const last = lastOf(year, month);
  // Older files do not say which day of the month: a date at a month's end is taken to stay there.
  const atEnd = d.getUTCDate() === lastOf(d.getUTCFullYear(), d.getUTCMonth());
  const want = step.dom ?? (atEnd ? 31 : d.getUTCDate());
  return Math.round(Date.UTC(year, month, Math.min(want, last)) / DAY);
}

function isWeekend(day: number): boolean {
  const w = new Date(day * DAY).getUTCDay();
  return w === 0 || w === 6;
}

/** Places where a series skips a date its step expects. */
export function gapsIn(series: { days: number[] }[], step: Step): number {
  let n = 0;
  for (const s of series) for (let i = 1; i < s.days.length; i++) if (s.days[i] !== addSteps(s.days[i - 1]!, 1, step)) n++;
  return n;
}

/** Where a day lies on the calendar of steps, counted from some fixed start; null when it is not on it. */
function slot(day: number, step: Step, first: number): number | null {
  if (step.unit === 'day') {
    const k = (day - first) / step.n;
    return Number.isInteger(k) ? k : null;
  }
  if (step.unit === 'weekday') {
    if (isWeekend(day)) return null;
    // Day 0 (1 January 1970) was a Thursday: shift so that weeks start on Monday.
    const m = day + 3;
    return Math.floor(m / 7) * 5 + (((m % 7) + 7) % 7);
  }
  const d = new Date(day * DAY);
  const f = new Date(first * DAY);
  const k = (d.getUTCFullYear() * 12 + d.getUTCMonth() - (f.getUTCFullYear() * 12 + f.getUTCMonth())) / step.n;
  return Number.isInteger(k) ? k : null;
}

/** Longest history, in steps, that is laid out with zeros for its missing dates. */
const MAX_ZERO_STEPS = 200_000;

/** A history with more missing dates than this, relative to its rows, is not filled: its steps stay rows. */
const MAX_FILL = 2;

/**
 * The series laid on the calendar of steps, missing dates filled with the value (and row) before
 * them. Null when a series does not fit it: a date off the calendar, two rows in one step, or
 * more holes than history.
 */
export function onGrid(series: Series[], step: Step, zero = false): { series: Series[]; filled: number } | null {
  const out: Series[] = [];
  let filled = 0;
  for (const s of series) {
    const first = s.days[0]!;
    const at: number[] = [];
    for (const d of s.days) {
      const k = slot(d, step, first);
      if (k === null) return null;
      at.push(k);
    }
    for (let i = 1; i < at.length; i++) if (at[i]! <= at[i - 1]!) return null;
    const length = at[at.length - 1]! - at[0]! + 1;
    // Days on which nothing happened may well outnumber the others: any number of zeros is a history too.
    if (zero ? length > MAX_ZERO_STEPS : length - at.length > MAX_FILL * at.length + 10) return null;
    const g: Series = { key: s.key, rows: [], days: [], y: [], real: [], byDay: s.byDay };
    for (let i = 0; i < at.length; i++) {
      if (i > 0) {
        for (let k = at[i - 1]! + 1; k < at[i]!; k++) {
          g.rows.push(g.rows[g.rows.length - 1]!);
          g.y.push(zero ? 0 : g.y[g.y.length - 1]!);
          g.days.push(addSteps(g.days[g.days.length - 1]!, 1, step));
          // A zero is something that happened (nothing was sold): the model learns to forecast it. A repeated value is not.
          g.real.push(zero);
          filled++;
        }
      }
      g.rows.push(s.rows[i]!);
      g.y.push(s.y[i]!);
      g.days.push(s.days[i]!);
      g.real.push(true);
    }
    out.push(g);
  }
  return { series: out, filled };
}

export const stepWords = (step: Step, n: number): string => {
  if (step.unit === 'weekday') return `${n} working day${n === 1 ? '' : 's'}`;
  const total = step.n * n;
  const unit = step.unit === 'month' ? (total % 12 === 0 ? 'year' : 'month') : total % 7 === 0 ? 'week' : 'day';
  const count = unit === 'year' ? total / 12 : unit === 'week' ? total / 7 : total;
  return `${count} ${unit}${count === 1 ? '' : 's'}`;
};

const lagName = (target: string, back: number) => `${target}, ${back} back`;
const meanName = (target: string, w: number, h: number) => `${target}, average of ${w} up to ${h} back`;
const changeName = (target: string, over: number, h: number) => `${target}, change over ${over} up to ${h} back`;
const carriedName = (col: string, h: number) => `${col}, ${h} back`;
const knownName = (col: string) => `${col}, known ahead`;
export const HOLIDAY_FEATURES = ['public holiday', 'days to the next public holiday'] as const;
/** Holidays are told of where a step is a day. */
export const holidaysFit = (step: Step): boolean => step.unit === 'weekday' || (step.unit === 'day' && step.n === 1);

/** Which earlier values and averages fit a history of this length. */
function reach(horizon: number, length: number): { offsets: number[]; windows: number[] } {
  const room = Math.max(1, Math.floor(length / 3) - horizon);
  // Offset 0 is the value everything else is measured against, so it is not a column itself.
  return { offsets: OFFSETS.filter((o) => o > 0 && o < room), windows: WINDOWS.filter((w) => w <= room) };
}

const text = (v: number): string => (Number.isFinite(v) ? String(Number(v.toPrecision(12))) : '');

/** The look-aheads that get a model of their own, nearest first, ending with `horizon`; at most `max`. */
export function stepsFor(horizon: number, max: number): number[] {
  const all = [1, 2, 3, 4, 5, 6, 7, 10, 14, 21, 28, 30, 42, 60, 90, 120, 180, 270].filter((k) => k < horizon);
  all.push(horizon);
  if (all.length <= max) return all;
  const out = new Set<number>();
  for (let i = 0; i < max; i++) out.add(all[Math.round((i * (all.length - 1)) / (max - 1))]!);
  return [...out].sort((a, b) => a - b);
}

/** The steps of a model file, including one of an older version. */
export function stepsOf(spec: ForecastSpec): StepModel[] {
  if (spec.steps && spec.steps.length > 0) return spec.steps;
  return [{ horizon: spec.horizon, ...(spec.band ? { band: spec.band } : {}), ...(spec.bands ? { bands: spec.bands } : {}) }];
}

interface Columns { carried: string[][]; known: string[][] }

/**
 * The cells of one moment: position `p` of a series (which may lie past its end, for the future),
 * on the day `day`, for a look-ahead of `h`. Uses no value of the column later than `p - h`.
 */
function cellsFor(s: Series, p: number, day: number, spec: ForecastSpec, h: number, cols: Columns): string[] {
  const at = (i: number): number => (i >= 0 && i < s.y.length ? s.y[i]! : NaN);
  const out: string[] = [];
  const from = spec.relative ? at(p - h) : 0;
  const unit = spec.scaled ? at(p - h) : 1;
  for (const o of spec.offsets) out.push(text((at(p - h - o) - from) / unit));
  for (const w of spec.windows) {
    let sum = 0;
    let n = 0;
    for (let i = p - h - w + 1; i <= p - h; i++) {
      const v = at(i);
      if (Number.isFinite(v)) {
        sum += v;
        n++;
      }
    }
    out.push(n === w ? text((sum / n - from) / unit) : '');
  }
  out.push(text((at(p - h) - at(p - h - 1)) / unit));
  const origin = s.rows[p - h];
  for (const col of cols.carried) out.push(origin === undefined ? '' : (col[origin] ?? ''));
  // Known in advance: the row of the day itself, which for the future is a row without a value yet.
  const own = s.byDay.get(day);
  for (const col of cols.known) out.push(own === undefined ? '' : (col[own] ?? ''));
  if (spec.holidays) {
    out.push(isHoliday(spec.holidays, day) ? '1' : '0');
    out.push(String(daysToHoliday(spec.holidays, day)));
  }
  if (spec.calendar.length > 0) {
    const d = new Date(day * DAY);
    const parts = { year: d.getUTCFullYear(), month: d.getUTCMonth() + 1, day: d.getUTCDate(), weekday: d.getUTCDay() === 0 ? 7 : d.getUTCDay() };
    for (const name of spec.calendar) {
      const part = DATE_PARTS.find((x) => datePartName(spec.date, x) === name);
      out.push(part ? String(parts[part]) : '');
    }
  }
  if (spec.series !== null) out.push(s.key);
  return out;
}

type Kind = 'numeric' | 'categorical';

/** The generated columns, in the order `cellsFor` fills them, with how each is read. Named for the longest look-ahead. */
export function forecastFeatures(spec: ForecastSpec, target: string, kinds: Record<string, Kind>): { name: string; kind: Kind }[] {
  const h = spec.horizon;
  return [
    ...spec.offsets.map((o) => ({ name: lagName(target, h + o), kind: 'numeric' as const })),
    ...spec.windows.map((w) => ({ name: meanName(target, w, h), kind: 'numeric' as const })),
    { name: changeName(target, 1, h), kind: 'numeric' as const },
    ...spec.carried.map((c) => ({ name: carriedName(c, h), kind: kinds[c] ?? ('categorical' as const) })),
    ...(spec.known ?? []).map((c) => ({ name: knownName(c), kind: kinds[c] ?? ('categorical' as const) })),
    ...(spec.holidays ? HOLIDAY_FEATURES.map((name) => ({ name, kind: 'numeric' as const })) : []),
    ...spec.calendar.map((name) => ({ name, kind: 'numeric' as const })),
    ...(spec.series !== null ? [{ name: spec.series, kind: 'categorical' as const }] : []),
  ];
}

/** One row to learn from: which series and position it is, its day, and the value H steps before. */
export interface Moment { series: number; p: number; day: number; base: number; /** The day the forecast is made on: H steps before `day`. */ origin: number }

/** A file read as histories, ready to be turned into rows for any look-ahead. */
export interface History {
  target: string;
  spec: ForecastSpec;
  features: { name: string; kind: Kind }[];
  series: Series[];
  cols: Columns;
  /** Rows of the file that could not be placed: no date, or no value inside a history. */
  dropped: number;
  /** Dates missing inside the histories: filled when `spec.grid`, else left as they are (steps are rows). */
  gaps: number;
  filled: number;
  /** Rows after the end of a history, without a value yet. */
  future: number;
}

/**
 * Reads the file as histories. `features` are the columns the person ticked, with how each is
 * read: the date's own parts become the calendar, columns named in `choice.known` are used as of
 * the day itself, the rest as they were H steps back.
 */
export function readHistory(t: Table, target: string, choice: ForecastChoice, features: { name: string; kind: Kind }[]): History {
  const order = t.reading?.dates[choice.date];
  if (!order) throw new DataError(`The column "${choice.date}" is not read as a date, so it cannot order the rows in time.`);
  if (!Number.isInteger(choice.horizon) || choice.horizon < 1 || choice.horizon > MAX_HORIZON) {
    throw new DataError(`How far ahead to forecast must be a whole number of steps from 1 to ${MAX_HORIZON}.`);
  }
  if (choice.series === target || choice.series === choice.date) throw new DataError('The column that tells the series apart must be another column.');
  const raw = readSeries(t, target, { ...choice, order });
  if (raw.series.length === 0) throw new DataError(`No row has both a date in "${choice.date}" and a number in "${target}".`);
  const step = stepOf(raw.series);
  const zero = choice.fill === 'zero';
  const grid = onGrid(raw.series, step, zero);
  if (zero && !grid) {
    throw new DataError(`Counting a missing date as 0 needs dates that follow one calendar (every day, every working day, every week or every month, one row per date${choice.series !== null ? ' in a series' : ''}). The dates in "${choice.date}" do not, so choose the other way of filling.`);
  }
  const series = grid ? grid.series : raw.series;
  const holidays = choice.holidays !== undefined && HOLIDAY_COUNTRIES[choice.holidays] !== undefined && holidaysFit(step) ? choice.holidays : undefined;
  const lengths = series.map((s) => s.y.length).sort((a, b) => a - b);
  const typical = lengths[(lengths.length - 1) >> 1]!;
  const calendar = features.filter((f) => t.derived?.[f.name] === choice.date).map((f) => f.name);
  const others = features.filter((f) => f.name !== target && f.name !== choice.date && f.name !== choice.series && t.derived?.[f.name] !== choice.date);
  const ahead = new Set(choice.known ?? []);
  // A column known in advance is used twice: as it was when the forecast is made (what the
  // earlier value was under), and as it will be on the day itself.
  const carried = others;
  const known = others.filter((f) => ahead.has(f.name));
  const spec: ForecastSpec = {
    date: choice.date, series: choice.series, horizon: choice.horizon, ...(known.length > 0 ? { known: known.map((f) => f.name) } : {}),
    ...(zero && grid ? { fill: 'zero' as const } : {}), ...(holidays ? { holidays } : {}),
    order, step, ...reach(choice.horizon, typical), relative: true, carried: carried.map((f) => f.name), calendar, ...(grid ? { grid: true } : {}),
    ...(choice.what ? { what: choice.what } : {}), ...(choice.what && series.every((s) => s.y.every((v) => v > 0)) ? { scaled: true } : {}),
  };
  const kinds = Object.fromEntries(others.map((f) => [f.name, f.kind]));
  return {
    target, spec, features: forecastFeatures(spec, target, kinds), series,
    cols: { carried: spec.carried.map((name) => column(t, name)), known: (spec.known ?? []).map((name) => column(t, name)) },
    dropped: raw.dropped, gaps: grid ? 0 : gapsIn(series, step), filled: grid ? grid.filled : 0, future: raw.future,
  };
}

/**
 * The rows to learn a look-ahead of `h` from: one per dated value that has a value `h` steps
 * before it. The table's columns carry the names of `history.features`, and `target` holds the
 * change since `h` steps before.
 */
export function stepRows(history: History, h: number): { table: Table; moments: Moment[] } {
  const { spec, features, series, target } = history;
  const moments: Moment[] = [];
  const cols: string[][] = features.map(() => []);
  const change: string[] = [];
  series.forEach((s, si) => {
    for (let p = h; p < s.y.length; p++) {
      if (!s.real[p]) continue;
      const base = s.y[p - h]!;
      const cells = cellsFor(s, p, s.days[p]!, spec, h, history.cols);
      cells.forEach((c, i) => cols[i]!.push(c));
      change.push(text(s.y[p]! - base));
      moments.push({ series: si, p, day: s.days[p]!, base, origin: s.days[p - h]! });
    }
  });
  return { table: { headers: [...features.map((f) => f.name), target], columns: [...cols, change], rows: moments.length }, moments };
}

/** The two answers of a forecast of the direction. In this order the second one, whose chance is given, is "up". */
export const DIRECTIONS = ['down or the same', 'up'] as const;

/**
 * The same rows with what is asked for in the place of the change: up or not, or how far the
 * value moves (in percent where the history only has positive values, else in its own unit).
 */
export function askedOf(history: History, rows: { table: Table; moments: Moment[] }): Table {
  const { table, moments } = rows;
  const { what, scaled } = history.spec;
  if (!what) return table;
  const answers = table.columns[table.columns.length - 1]!.map((cell, i) => {
    const change = Number(cell);
    if (what === 'direction') return DIRECTIONS[change > 0 ? 1 : 0];
    return text(Math.abs(scaled ? (100 * change) / moments[i]!.base : change));
  });
  return { ...table, columns: [...table.columns.slice(0, -1), answers] };
}

/**
 * A table to describe the columns from: the generated number columns as `rows` has them, and the
 * text columns in full, so that every value a shorter look-ahead meets is known. Its columns
 * differ in length; only `buildSchema` reads it.
 */
export function describingTable(history: History, rows: Table): Table {
  const { spec } = history;
  const before = spec.offsets.length + spec.windows.length + 1;
  const columns = rows.columns.map((col, i) => {
    const c = i - before;
    if (c >= 0 && c < history.cols.carried.length) return history.cols.carried[c]!;
    const k = c - history.cols.carried.length;
    if (k >= 0 && k < history.cols.known.length) return history.cols.known[k]!;
    return col;
  });
  return { ...rows, columns };
}

/**
 * The rows that could be learned from when the rows from `from` on are forecast: those whose own
 * value was known by the day the earliest of them is made. A row dated just before `from` is not
 * among them: its value came after that forecast had to be made.
 */
export function rowsKnownBefore(moments: Moment[], from: number): Int32Array {
  let made = Infinity;
  for (const m of moments) if (m.day >= from && m.origin < made) made = m.origin;
  const out: number[] = [];
  moments.forEach((m, i) => {
    if (m.day < from && m.day <= made) out.push(i);
  });
  return Int32Array.from(out);
}

/** The days from which rows are held back to choose settings on (`validFrom`) and to check the finished forecast (`testFrom`). */
export interface TimeSplit { validFrom: number; testFrom: number }

/** Rows of `moments` before `to` (and from `from` on), by day. */
export function rowsBetween(moments: Moment[], from: number, to: number): Int32Array {
  const out: number[] = [];
  moments.forEach((m, i) => {
    if (m.day >= from && m.day < to) out.push(i);
  });
  return Int32Array.from(out);
}

/** Splits the dates of the rows in time: the latest fifth checks, the fifth before it chooses settings. */
export function timeSplit(moments: Moment[], horizon: number): TimeSplit {
  const days = [...new Set(moments.map((m) => m.day))].sort((a, b) => a - b);
  const testFrom = days[Math.min(days.length - 1, Math.floor(days.length * (1 - CHECK_SHARE)))] ?? 0;
  const earlier = days.filter((d) => d < testFrom);
  const validFrom = earlier[Math.min(earlier.length - 1, Math.floor(earlier.length * (1 - CHECK_SHARE)))] ?? testFrom;
  const train = rowsKnownBefore(moments, validFrom).length;
  const valid = rowsBetween(moments, validFrom, testFrom).length;
  const test = rowsBetween(moments, testFrom, Infinity).length;
  if (train < MIN_TRAIN_ROWS || valid < MIN_CHECK_ROWS || test < MIN_CHECK_ROWS) {
    throw new DataError(
      `There is not enough history to forecast ${horizon} ${horizon === 1 ? 'step' : 'steps'} ahead: after looking back that far, ${moments.length} ${moments.length === 1 ? 'row is' : 'rows are'} left to learn from and check. Use a longer history or a shorter look ahead.`,
    );
  }
  return { validFrom, testFrom };
}

/** The held-back dates cut into up to `parts` consecutive periods: each `[from, to)` in days. */
export function periodsOf(moments: Moment[], testFrom: number, parts: number): { from: number; to: number }[] {
  const days = [...new Set(moments.filter((m) => m.day >= testFrom).map((m) => m.day))].sort((a, b) => a - b);
  const rows = rowsBetween(moments, testFrom, Infinity).length;
  const n = Math.max(1, Math.min(parts, days.length, Math.floor(rows / MIN_CHECK_ROWS)));
  const out: { from: number; to: number }[] = [];
  for (let j = 0; j < n; j++) {
    const from = days[Math.floor((j * days.length) / n)]!;
    const to = j === n - 1 ? Infinity : days[Math.floor(((j + 1) * days.length) / n)]!;
    out.push({ from, to });
  }
  return out;
}

/**
 * The rows a model's longest look-ahead would have learned from in `t`, built as in training:
 * for seeing whether a newer history still looks like the one it learned from. Null when the
 * file does not hold what is needed.
 */
export function historyRows(t: Table, schema: Schema): Table | null {
  const spec = schema.forecast;
  if (!spec) return null;
  try {
    const known = spec.known ?? [];
    const raw = readSeries(t, schema.target, spec);
    if (raw.series.length === 0) return null;
    const grid = spec.grid ? onGrid(raw.series, spec.step, spec.fill === 'zero') : null;
    const history: History = {
      target: schema.target, spec, features: schema.features.map((f) => ({ name: f.name, kind: f.kind })), series: grid ? grid.series : raw.series,
      cols: { carried: spec.carried.map((name) => column(t, name)), known: known.map((name) => column(t, name)) },
      dropped: raw.dropped, gaps: 0, filled: grid ? grid.filled : 0, future: raw.future,
    };
    return stepRows(history, spec.horizon).table;
  } catch {
    return null;
  }
}

/** One forecast: a series, how many steps after its end, the day, the value the model's change is added to, and where its row is. */
export interface Future { series: string; k: number; day: number; base: number; model: number; row: number; /** A column known in advance has no value for this day. */ blind: boolean }

export interface FutureRows {
  /** One table per entry of `stepsOf(spec)`; a look-ahead no step needs has no rows. */
  tables: Table[];
  /** Series by series, each from the first step after its end. */
  futures: Future[];
  series: Series[];
  dropped: number;
  gaps: number;
  filled: number;
  /** Series shorter than what the model looks back over. */
  short: number;
}

/**
 * The rows for the `horizon` moments after the end of each series of `t`, built as the model's
 * training rows were. Each moment is given to the nearest look-ahead that reaches it.
 */
export function futureRows(t: Table, schema: Schema): FutureRows {
  const spec = schema.forecast;
  if (!spec) throw new DataError('This model does not forecast.');
  const target = schema.target;
  const known = spec.known ?? [];
  for (const name of [spec.date, target, ...(spec.series !== null ? [spec.series] : []), ...spec.carried, ...known]) column(t, name);
  const raw = readSeries(t, target, spec);
  if (raw.series.length === 0) throw new DataError(`No row has both a date in "${spec.date}" and a number in "${target}".`);
  const grid = spec.grid ? onGrid(raw.series, spec.step, spec.fill === 'zero') : null;
  const series = grid ? grid.series : raw.series;
  const cols: Columns = { carried: spec.carried.map((name) => column(t, name)), known: known.map((name) => column(t, name)) };
  const steps = stepsOf(spec);
  const filling: string[][][] = steps.map(() => schema.features.map(() => []));
  const counts = steps.map(() => 0);
  // What the longest look-ahead looks back over; a shorter history leaves some of its columns empty.
  const lookBack = spec.horizon + Math.max(0, ...spec.offsets, ...spec.windows.map((w) => w - 1));
  let short = 0;
  const futures: Future[] = [];
  for (const s of series) {
    const n = s.y.length;
    if (n < spec.horizon) continue; // too short to look back from
    if (n < lookBack) short++;
    for (let k = 1; k <= spec.horizon; k++) {
      const model = steps.findIndex((x) => x.horizon >= k);
      if (model < 0) continue;
      const h = steps[model]!.horizon;
      const p = n - 1 + k;
      const day = addSteps(s.days[n - 1]!, k, spec.step);
      const cells = cellsFor(s, p, day, spec, h, cols);
      if (cells.length !== schema.features.length) throw new DataError('This model file does not match its own description of the data, so it cannot be used.');
      cells.forEach((c, i) => filling[model]![i]!.push(c));
      const own = s.byDay.get(day);
      const blind = cols.known.some((col) => own === undefined || isMissing(col[own] ?? ''));
      futures.push({ series: s.key, k, day, base: s.y[p - h]!, model, row: counts[model]!++, blind });
    }
  }
  if (futures.length === 0) {
    throw new DataError(`The history is too short: forecasting ${spec.horizon} steps ahead needs at least ${spec.horizon} dated rows${spec.series !== null ? ' in a series' : ''}.`);
  }
  const headers = schema.features.map((f) => f.name);
  return {
    tables: filling.map((columns, i) => ({ headers, columns, rows: counts[i]! })),
    futures, series, dropped: raw.dropped, gaps: grid ? 0 : gapsIn(series, spec.step), filled: grid ? grid.filled : 0, short,
  };
}

/** The value at share `q` (0..1) of sorted numbers. */
export function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const i = (sorted.length - 1) * q;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (i - lo);
}
