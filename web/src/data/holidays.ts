// Public holidays worked out from the calendar, for a handful of countries: no list is fetched.
// Nationwide holidays only, by their standing rules. One-off days (a coronation, a day of
// mourning), regional holidays, and holidays that follow a lunar calendar are not here; a file
// that needs those can carry them as a column of its own.

const DAY = 86_400_000;
const dayOf = (y: number, m: number, d: number): number => Math.round(Date.UTC(y, m - 1, d) / DAY);
/** 0 Sunday … 6 Saturday. */
const weekday = (day: number): number => new Date(day * DAY).getUTCDay();

/** Easter Sunday (Gregorian), as a day number. */
export function easter(year: number): number {
  const a = year % 19;
  const b = Math.floor(year / 100);
  const c = year % 100;
  const d = Math.floor(b / 4);
  const e = b % 4;
  const f = Math.floor((b + 8) / 25);
  const g = Math.floor((b - f + 1) / 3);
  const h = (19 * a + b - d - g + 15) % 30;
  const i = Math.floor(c / 4);
  const k = c % 4;
  const l = (32 + 2 * e + 2 * i - h - k) % 7;
  const m = Math.floor((a + 11 * h + 22 * l) / 451);
  const month = Math.floor((h + l - 7 * m + 114) / 31);
  const day = ((h + l - 7 * m + 114) % 31) + 1;
  return dayOf(year, month, day);
}

/** The `n`-th (1-based) given weekday of a month; n = -1: the last. */
function nth(year: number, month: number, wd: number, n: number): number {
  if (n > 0) {
    const first = dayOf(year, month, 1);
    return first + ((wd - weekday(first) + 7) % 7) + 7 * (n - 1);
  }
  const last = dayOf(year, month + 1, 1) - 1;
  return last - ((weekday(last) - wd + 7) % 7);
}

/** A fixed date, with the working day off in its place when it falls on a weekend. */
function observed(day: number, how: 'nearest' | 'next'): number[] {
  const w = weekday(day);
  if (w === 6) return [day, how === 'nearest' ? day - 1 : day + 2];
  if (w === 0) return [day, day + 1];
  return [day];
}

/** Christmas and Boxing Day; on a weekend they are made up on the next working days. */
function christmas(year: number): number[] {
  const xmas = dayOf(year, 12, 25);
  const w = weekday(xmas);
  const late = w === 5 ? [xmas + 3] : w === 6 ? [xmas + 2, xmas + 3] : w === 0 ? [xmas + 2] : [];
  return [xmas, xmas + 1, ...late];
}

export const HOLIDAY_COUNTRIES: Record<string, string> = {
  US: 'United States (federal)',
  GB: 'United Kingdom (England and Wales)',
  DE: 'Germany (nationwide)',
  FR: 'France',
  CA: 'Canada (nationwide)',
  AU: 'Australia (national)',
  IN: 'India (the three national holidays)',
};

function daysOf(country: string, y: number): number[] {
  const e = easter(y);
  switch (country) {
    case 'US':
      return [
        ...observed(dayOf(y, 1, 1), 'nearest'), nth(y, 1, 1, 3), nth(y, 2, 1, 3), nth(y, 5, 1, -1),
        ...(y >= 2021 ? observed(dayOf(y, 6, 19), 'nearest') : []), ...observed(dayOf(y, 7, 4), 'nearest'),
        nth(y, 9, 1, 1), nth(y, 10, 1, 2), ...observed(dayOf(y, 11, 11), 'nearest'), nth(y, 11, 4, 4), ...observed(dayOf(y, 12, 25), 'nearest'),
      ];
    case 'GB': {
      // Twice a bank holiday in May was moved for an anniversary: VE Day in 2020, the Platinum Jubilee in 2022.
      const early = y === 2020 ? dayOf(y, 5, 8) : nth(y, 5, 1, 1);
      const spring = y === 2022 ? [dayOf(y, 6, 2), dayOf(y, 6, 3)] : [nth(y, 5, 1, -1)];
      return [...observed(dayOf(y, 1, 1), 'next'), e - 2, e + 1, early, ...spring, nth(y, 8, 1, -1), ...christmas(y)];
    }
    case 'DE':
      return [dayOf(y, 1, 1), e - 2, e + 1, dayOf(y, 5, 1), e + 39, e + 50, dayOf(y, 10, 3), dayOf(y, 12, 25), dayOf(y, 12, 26)];
    case 'FR':
      return [dayOf(y, 1, 1), e + 1, dayOf(y, 5, 1), dayOf(y, 5, 8), e + 39, e + 50, dayOf(y, 7, 14), dayOf(y, 8, 15), dayOf(y, 11, 1), dayOf(y, 11, 11), dayOf(y, 12, 25)];
    case 'CA': {
      const may25 = dayOf(y, 5, 25);
      const victoria = may25 - (((weekday(may25) - 1 + 7) % 7) || 7); // the Monday before 25 May
      return [...observed(dayOf(y, 1, 1), 'next'), e - 2, victoria, ...observed(dayOf(y, 7, 1), 'next'), nth(y, 9, 1, 1), nth(y, 10, 1, 2), dayOf(y, 11, 11), ...christmas(y)];
    }
    case 'AU':
      return [...observed(dayOf(y, 1, 1), 'next'), ...observed(dayOf(y, 1, 26), 'next'), e - 2, e + 1, dayOf(y, 4, 25), ...christmas(y)];
    case 'IN':
      return [dayOf(y, 1, 26), dayOf(y, 8, 15), dayOf(y, 10, 2)];
    default:
      return [];
  }
}

const cache = new Map<string, Set<number>>();
function yearSet(country: string, year: number): Set<number> {
  const key = `${country}:${year}`;
  let s = cache.get(key);
  if (!s) cache.set(key, (s = new Set(daysOf(country, year))));
  return s;
}

const yearOf = (day: number): number => new Date(day * DAY).getUTCFullYear();

/** Whether `day` (days since 1970-01-01) is a public holiday there, or the day off given for one. */
export function isHoliday(country: string, day: number): boolean {
  const y = yearOf(day);
  // A day off for 1 January can fall in the old year.
  return yearSet(country, y).has(day) || yearSet(country, y + 1).has(day);
}

/** Days until the next public holiday, 0 on one; at most `cap`. */
export function daysToHoliday(country: string, day: number, cap = 30): number {
  for (let k = 0; k < cap; k++) if (isHoliday(country, day + k)) return k;
  return cap;
}
