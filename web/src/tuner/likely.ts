// A likely range around each predicted number, from how far off the model was on rows it had not
// learned from (split conformal prediction).
//
// The model's misses on those rows are sorted and the one at ceil((n + 1) * 0.8) is taken: a new row
// like them then lands inside the answer ± that miss at least 8 times in 10, whatever the model or the
// data, as long as the new rows are like the ones checked on. The + 1 is the small-sample correction.
//
// Misses on a number often grow with its size (a price of 900,000 is off by more than one of 90,000).
// A fixed width then holds nearly every small answer and far fewer than 8 in 10 large ones. So a second
// width is worked out the same way from each miss as a share of its answer. Both hold 8 in 10 of those
// rows by construction; the share is kept only when it is clearly closer to 8 in 10 in both the
// smaller and the larger half of the answers, that is, when the misses do grow with the answer. Only
// two are compared, so the choice costs next to nothing in how often the range holds.
import type { Schema } from '../data/encode';

export type LikelyRange = NonNullable<Schema['likely']>;

/** The columns of a predicted file that hold each number's likely range. */
export const LIKELY_FROM = 'likely from';
export const LIKELY_TO = 'likely to';
/** Share of true answers the range is meant to hold. */
export const LIKELY_COVER = 0.8;
/** Fewer rows than this to measure on: no range. */
export const LIKELY_MIN_ROWS = 20;
/** Fewest rows on which the share-of-the-answer width is tried: each half must be big enough to count in. */
const RELATIVE_MIN_ROWS = 50;
/** How much closer to the wanted share the share-of-the-answer width must come, in the half where it is furthest off. */
const RELATIVE_GAIN = 0.05;
/** Answers near 0 are measured against this share of the typical answer, so their range does not shrink to nothing. */
const SMALL = 0.1;

/** The conformal cut: the ceil((n + 1) * cover)-th smallest score, or null when there are too few. */
export function conformalCut(scores: readonly number[], cover = LIKELY_COVER): number | null {
  const n = scores.length;
  const k = Math.ceil((n + 1) * cover);
  if (n === 0 || k > n) return null;
  const sorted = Float64Array.from(scores).sort();
  return sorted[k - 1]!;
}

function median(v: Float64Array): number {
  const s = Float64Array.from(v).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

/**
 * The range from true answers `y` and the model's answers `pred` on rows it had not learned from.
 * `floor`: no true answer can be below this (0 when none in training was), so the range stops there.
 * Null with fewer than `LIKELY_MIN_ROWS` rows or answers that are not numbers.
 */
export function likelyRange(y: ArrayLike<number>, pred: ArrayLike<number>, floor?: number): LikelyRange | null {
  const n = Math.min(y.length, pred.length);
  if (n < LIKELY_MIN_ROWS) return null;
  const miss = new Float64Array(n);
  const size = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    miss[i] = Math.abs(y[i]! - pred[i]!);
    size[i] = Math.abs(pred[i]!);
  }
  if (!miss.every(Number.isFinite) || !size.every(Number.isFinite)) return null;
  const plus = conformalCut(Array.from(miss));
  if (plus === null) return null;
  const base = { cover: LIKELY_COVER, rows: n, ...(floor !== undefined ? { floor } : {}) };
  const small = SMALL * median(size);
  if (n >= RELATIVE_MIN_ROWS && small > 0 && plus > 0) {
    const share = conformalCut(Array.from(miss, (m, i) => m / Math.max(size[i]!, small)));
    if (share !== null) {
      // The rows in order of the size of their answer, cut in two.
      const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => size[a]! - size[b]!);
      const halves = [order.slice(0, n >> 1), order.slice(n >> 1)];
      const worst = (half: (i: number) => number): number => Math.max(...halves.map((h) => Math.abs(h.filter((i) => miss[i]! <= half(i)).length / h.length - LIKELY_COVER)));
      if (worst((i) => share * Math.max(size[i]!, small)) + RELATIVE_GAIN < worst(() => plus)) return { ...base, plus: share * small, times: share };
    }
  }
  return { ...base, plus, times: 0 };
}

/** The range around one answer: answer ± max(plus, times × |answer|), never under the floor. */
export function likelyAt(r: LikelyRange, v: number): [number, number] {
  const half = Math.max(r.plus, r.times * Math.abs(v));
  const low = v - half;
  return [r.floor !== undefined ? Math.max(r.floor, low) : low, r.floor !== undefined ? Math.max(r.floor, v + half) : v + half];
}

/** Whether a range read from a file is one this code can use. */
export function isLikelyRange(v: unknown): v is LikelyRange {
  if (typeof v !== 'object' || v === null) return false;
  const o = v as Record<string, unknown>;
  const num = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
  return num(o.cover) && o.cover > 0 && o.cover < 1 && num(o.plus) && o.plus >= 0 && num(o.times) && o.times >= 0 && num(o.rows) && o.rows >= 1 && (o.floor === undefined || num(o.floor));
}
