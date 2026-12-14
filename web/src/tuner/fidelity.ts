import type { FinishedTrial } from './tpe';

/** Above this many rows, early trials are scored on a sample and only the best go on to all rows. */
export const LADDER_MIN_ROWS = 50_000;
/** The share of each fold's training rows a rough trial uses. */
export const SAMPLE_SHARE = 0.25;
/** The share of rough trials (the best ones) that go on to a full run. */
export const PROMOTE_SHARE = 0.25;
/** Rough trials needed before any is ranked. */
const MIN_RANKED = 4;

/** True when this trial just finished among the best `PROMOTE_SHARE` of the rough trials so far (itself included in `rough`). */
export function worthPromoting(rough: FinishedTrial[], value: number): boolean {
  const n = rough.length;
  if (n < MIN_RANKED) return false;
  const better = rough.filter((t) => t.value < value).length;
  return better < Math.ceil(n * PROMOTE_SHARE);
}

