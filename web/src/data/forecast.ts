// Forecasting: a history over time turned into rows a tree model can learn from.
//
// The model answers "what will the value be `horizon` steps from now?". Every row describes
// one moment of one series using only what was known `horizon` steps earlier: earlier values
// of the column, their averages and changes, the other columns as they were then, and the
// calendar of the moment itself. What it predicts is the change since that earlier value, so a
// series that keeps climbing can be followed beyond the values seen in training.
import type { Table } from './csv';
import { isMissing, parseNumber } from './detect';
import { DataError, type Schema } from './encode';
import { DATE_PARTS, dateParts, datePartName, type DateOrder } from './reading';
import type { Fold } from './split';

/** How far apart the moments of a series are. */
/** `weekday`: every day but Saturday and Sunday, as in market or office data. */
export type Step = { unit: 'day'; n: number } | { unit: 'weekday'; n: 1 } | { unit: 'month'; n: number };

/** What the person chooses. */
export interface ForecastChoice {
  /** The date column. */
  date: string;
  /** The column naming the series (a shop, a product), or null for one series. */
  series: string | null;
  /** Steps to look ahead. */
  horizon: number;
}

/** Kept in the model: everything needed to build the same columns from a later history. */
export interface ForecastSpec extends ForecastChoice {
  order: DateOrder;
  step: Step;
  /** Earlier values used: `horizon + offset` steps back, per offset. */
  offsets: number[];
  /** Averages over this many steps, ending `horizon` steps back. */
  windows: number[];
  /** Other columns, used as they were `horizon` steps back. */
  carried: string[];
  /** Calendar parts of the moment itself (column names such as "date (month)"). */
  calendar: string[];
  /**
   * How far the true value lay below and above the forecast on the held-back history (10th and
   * 90th percentile of the misses), once known and where there were enough rows to say.
   */
  band?: [number, number];
  /** The same per series, for series with enough held-back rows of their own. */
  bands?: Record<string, [number, number]>;
}

export const MAX_HORIZON = 366;
const OFFSETS = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 23, 24, 27, 28, 51, 52];
const WINDOWS = [3, 7, 14, 28];
/** Share of the moments, the latest ones, held back to check the forecasts. */
const CHECK_SHARE = 0.2;
const MIN_TRAIN_ROWS = 20;
const MIN_CHECK_ROWS = 5;

const DAY = 86_400_000;

/** One series in time order. `rows` are row numbers of the table. */
export interface Series { key: string; rows: number[]; days: number[]; y: number[] }

function column(t: Table, name: string): string[] {
  const i = t.headers.indexOf(name);
  const col = t.columns[i];
  if (i < 0 || !col) throw new DataError(`The column "${name}" is missing from this table.`);
  return col;
}

function dayNumber(cell: string, order: DateOrder): number | null {
  const p = dateParts(cell, order);
  return p ? Math.round(Date.UTC(p.year, p.month - 1, p.day) / DAY) : null;
}

export function isoDate(day: number): string {
  return new Date(day * DAY).toISOString().slice(0, 10);
}

/** The table's rows as series in time order. Rows without a date or a value are left out (`dropped`). */
export function readSeries(t: Table, target: string, c: { date: string; series: string | null; order: DateOrder }): { series: Series[]; dropped: number } {
  const dates = column(t, c.date);
  const values = column(t, target);
  const names = c.series === null ? null : column(t, c.series);
  const by = new Map<string, { row: number; day: number; y: number }[]>();
  let dropped = 0;
  for (let r = 0; r < t.rows; r++) {
    const day = dayNumber(dates[r] ?? '', c.order);
    const y = parseNumber(values[r] ?? '');
    const key = names ? (names[r] ?? '').trim() : '';
    if (day === null || !Number.isFinite(y) || (names && isMissing(key))) {
      dropped++;
      continue;
    }
    let list = by.get(key);
    if (!list) by.set(key, (list = []));
    list.push({ row: r, day, y });
  }
  const series: Series[] = [];
  for (const [key, list] of by) {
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
    series.push({ key, rows: list.map((x) => x.row), days: list.map((x) => x.day), y: list.map((x) => x.y) });
  }
  return { series, dropped };
}

/** The usual distance between moments: whole months when the gaps look like months, else days. */
export function stepOf(series: Series[]): Step {
  const gaps: number[] = [];
  for (const s of series) for (let i = 1; i < s.days.length; i++) gaps.push(s.days[i]! - s.days[i - 1]!);
  if (gaps.length === 0) return { unit: 'day', n: 1 };
  gaps.sort((a, b) => a - b);
  const g = gaps[(gaps.length - 1) >> 1]!;
  // No Saturday or Sunday anywhere in daily data: the steps are working days.
  if (g === 1 && series.every((s) => s.days.every((d) => !isWeekend(d))) && gaps.some((x) => x === 3)) return { unit: 'weekday', n: 1 };
  if (g >= 29 && g <= 31) return { unit: 'month', n: 1 };
  if (g >= 89 && g <= 92) return { unit: 'month', n: 3 };
  if (g >= 181 && g <= 184) return { unit: 'month', n: 6 };
  if (g >= 365 && g <= 366) return { unit: 'month', n: 12 };
  return { unit: 'day', n: Math.max(1, g) };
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
  // A history kept at month ends stays at month ends.
  const atEnd = d.getUTCDate() === lastOf(d.getUTCFullYear(), d.getUTCMonth());
  return Math.round(Date.UTC(year, month, atEnd ? last : Math.min(d.getUTCDate(), last)) / DAY);
}

function isWeekend(day: number): boolean {
  const w = new Date(day * DAY).getUTCDay();
  return w === 0 || w === 6;
}

/** Places where a series skips a date its step expects. Steps are counted in rows, so each one shifts what "N back" means. */
export function gapsIn(series: Series[], step: Step): number {
  let n = 0;
  for (const s of series) for (let i = 1; i < s.days.length; i++) if (s.days[i] !== addSteps(s.days[i - 1]!, 1, step)) n++;
  return n;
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

/** Which earlier values and averages fit a history of this length. */
function reach(horizon: number, length: number): { offsets: number[]; windows: number[] } {
  const room = Math.max(1, Math.floor(length / 3) - horizon);
  return { offsets: OFFSETS.filter((o) => o === 0 || o < room), windows: WINDOWS.filter((w) => w <= room) };
}

const text = (v: number): string => (Number.isFinite(v) ? String(Number(v.toPrecision(12))) : '');

/**
 * The cells of one moment: position `p` of a series (which may lie past its end, for the future),
 * on the day `day`. Uses nothing later than `p - horizon`.
 */
function cellsFor(s: Series, p: number, day: number, spec: ForecastSpec, carried: string[][]): string[] {
  const h = spec.horizon;
  const at = (i: number): number => (i >= 0 && i < s.y.length ? s.y[i]! : NaN);
  const out: string[] = [];
  for (const o of spec.offsets) out.push(text(at(p - h - o)));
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
    out.push(n === w ? text(sum / n) : '');
  }
  out.push(text(at(p - h) - at(p - h - 1)));
  const origin = s.rows[p - h];
  for (const col of carried) out.push(origin === undefined ? '' : (col[origin] ?? ''));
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

/** The generated columns, in the order `cellsFor` fills them, with how each is read. */
export function forecastFeatures(spec: ForecastSpec, target: string, kinds: Record<string, 'numeric' | 'categorical'>): { name: string; kind: 'numeric' | 'categorical' }[] {
  const h = spec.horizon;
  return [
    ...spec.offsets.map((o) => ({ name: lagName(target, h + o), kind: 'numeric' as const })),
    ...spec.windows.map((w) => ({ name: meanName(target, w, h), kind: 'numeric' as const })),
    { name: changeName(target, 1, h), kind: 'numeric' as const },
    ...spec.carried.map((c) => ({ name: carriedName(c, h), kind: kinds[c] ?? ('categorical' as const) })),
    ...spec.calendar.map((name) => ({ name, kind: 'numeric' as const })),
    ...(spec.series !== null ? [{ name: spec.series, kind: 'categorical' as const }] : []),
  ];
}

/** One row of the training table: which series and position it is, its day, and the value `horizon` steps before. */
export interface Moment { series: number; p: number; day: number; base: number }

export interface TrainingTable {
  /** The generated columns, plus `target` holding the change since `horizon` steps before. */
  table: Table;
  spec: ForecastSpec;
  features: { name: string; kind: 'numeric' | 'categorical' }[];
  moments: Moment[];
  series: Series[];
  /** The latest moments are held back for checking. */
  fold: Fold;
  /** Rows of the file left out: no date, no value, or too early in a series to look back from. */
  dropped: number;
  /** Dates missing inside the histories. */
  gaps: number;
}

/**
 * Builds the rows to learn from. `features` are the columns the person ticked, with how each is
 * read: the date's own parts become the calendar, the rest are used as they were `horizon` steps back.
 */
export function trainingTable(t: Table, target: string, choice: ForecastChoice, features: { name: string; kind: 'numeric' | 'categorical' }[]): TrainingTable {
  const order = t.reading?.dates[choice.date];
  if (!order) throw new DataError(`The column "${choice.date}" is not read as a date, so it cannot order the rows in time.`);
  if (!Number.isInteger(choice.horizon) || choice.horizon < 1 || choice.horizon > MAX_HORIZON) {
    throw new DataError(`How far ahead to forecast must be a whole number of steps from 1 to ${MAX_HORIZON}.`);
  }
  if (choice.series === target || choice.series === choice.date) throw new DataError('The column that tells the series apart must be another column.');
  const { series, dropped } = readSeries(t, target, { ...choice, order });
  if (series.length === 0) throw new DataError(`No row has both a date in "${choice.date}" and a number in "${target}".`);
  const lengths = series.map((s) => s.y.length).sort((a, b) => a - b);
  const typical = lengths[(lengths.length - 1) >> 1]!;
  const calendar = features.filter((f) => t.derived?.[f.name] === choice.date).map((f) => f.name);
  const carriedCols = features.filter((f) => f.name !== target && f.name !== choice.date && f.name !== choice.series && t.derived?.[f.name] !== choice.date);
  const spec: ForecastSpec = {
    ...choice, order, step: stepOf(series), ...reach(choice.horizon, typical), carried: carriedCols.map((f) => f.name), calendar,
  };
  const kinds = Object.fromEntries(carriedCols.map((f) => [f.name, f.kind]));
  const feats = forecastFeatures(spec, target, kinds);
  const carried = spec.carried.map((name) => column(t, name));

  const moments: Moment[] = [];
  const cols: string[][] = feats.map(() => []);
  const change: string[] = [];
  series.forEach((s, si) => {
    for (let p = spec.horizon; p < s.y.length; p++) {
      const base = s.y[p - spec.horizon]!;
      const cells = cellsFor(s, p, s.days[p]!, spec, carried);
      cells.forEach((c, i) => cols[i]!.push(c));
      change.push(text(s.y[p]! - base));
      moments.push({ series: si, p, day: s.days[p]!, base });
    }
  });

  // The latest fifth of the moments is never trained on: that is what the forecasts are checked against.
  const days = [...new Set(moments.map((m) => m.day))].sort((a, b) => a - b);
  const cut = days[Math.min(days.length - 1, Math.floor(days.length * (1 - CHECK_SHARE)))] ?? 0;
  const train: number[] = [];
  const valid: number[] = [];
  moments.forEach((m, i) => (m.day >= cut ? valid : train).push(i));
  if (train.length < MIN_TRAIN_ROWS || valid.length < MIN_CHECK_ROWS) {
    throw new DataError(
      `There is not enough history to forecast ${choice.horizon} ${choice.horizon === 1 ? 'step' : 'steps'} ahead: after looking back that far, ${moments.length} ${moments.length === 1 ? 'row is' : 'rows are'} left to learn from and check. Use a longer history or a shorter look ahead.`,
    );
  }
  const table: Table = { headers: [...feats.map((f) => f.name), target], columns: [...cols, change], rows: moments.length };
  return { table, spec, features: feats, moments, series, fold: { train: Int32Array.from(train), valid: Int32Array.from(valid) }, dropped: t.rows - moments.length, gaps: gapsIn(series, spec.step) };
}

/** One forecast: a series, the moment, and the value `horizon` steps before it (what the model's change is added to). */
export interface Future { series: string; day: number; base: number }

/**
 * The rows for the `horizon` moments after the end of each series of `t`, built as the model's
 * training rows were. `schema.forecast` says how.
 */
export function futureTable(t: Table, schema: Schema): { table: Table; futures: Future[]; series: Series[]; dropped: number; gaps: number; short: number } {
  const spec = schema.forecast;
  if (!spec) throw new DataError('This model does not forecast.');
  const target = schema.target;
  for (const name of [spec.date, target, ...(spec.series !== null ? [spec.series] : []), ...spec.carried]) column(t, name);
  const { series, dropped } = readSeries(t, target, spec);
  if (series.length === 0) throw new DataError(`No row has both a date in "${spec.date}" and a number in "${target}".`);
  const carried = spec.carried.map((name) => column(t, name));
  const cols: string[][] = schema.features.map(() => []);
  // What the model looks back over; a shorter history leaves some of its columns empty.
  const lookBack = spec.horizon + Math.max(0, ...spec.offsets, ...spec.windows.map((w) => w - 1));
  let short = 0;
  const futures: Future[] = [];
  for (const s of series) {
    const n = s.y.length;
    if (n < spec.horizon) continue; // too short to look back from
    if (n < lookBack) short++;
    for (let k = 1; k <= spec.horizon; k++) {
      const p = n - 1 + k;
      const day = addSteps(s.days[n - 1]!, k, spec.step);
      const cells = cellsFor(s, p, day, spec, carried);
      if (cells.length !== cols.length) throw new DataError('This model file does not match its own description of the data, so it cannot be used.');
      cells.forEach((c, i) => cols[i]!.push(c));
      futures.push({ series: s.key, day, base: s.y[p - spec.horizon]! });
    }
  }
  if (futures.length === 0) {
    throw new DataError(`The history is too short: forecasting ${spec.horizon} steps ahead needs at least ${spec.horizon} dated rows${spec.series !== null ? ' in a series' : ''}.`);
  }
  return { table: { headers: schema.features.map((f) => f.name), columns: cols, rows: futures.length }, futures, series, dropped, gaps: gapsIn(series, spec.step), short };
}

/** The value at share `q` (0..1) of sorted numbers. */
export function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const i = (sorted.length - 1) * q;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (i - lo);
}
