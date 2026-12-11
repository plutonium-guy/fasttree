import type { FinishedTrial } from './tpe';

/** Median pruner. Lower is better. `round` is 1-based; curve[round-1] is the value at `round`. */
export function shouldPrune(history: FinishedTrial[], round: number, value: number): boolean {
  if (history.length < 5 || round % 10 !== 0) return false;
  const at: number[] = [];
  for (const t of history) {
    const v = t.curve[round - 1];
    if (v !== undefined) at.push(v);
  }
  if (at.length < 3) return false;
  at.sort((a, b) => a - b);
  const m = at.length >> 1;
  const median = at.length % 2 ? at[m]! : (at[m - 1]! + at[m]!) / 2;
  return value > median;
}
