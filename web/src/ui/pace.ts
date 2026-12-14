// Honest finish estimate while training. The search has a fixed budget, so its end is known exactly.
// What is not known is the final build, so it is estimated from the speed measured so far:
// time per round of one library on one core, times the rounds the best settings of each library need.
import type { Attempt } from '../tuner/tune';
import { timeLeft } from './state';

/** The final build learns from every row, not just the training part, so it is a little slower per round. */
const REFIT_FACTOR = 1.25;
/** Below this, a speed measured from a few rounds is more noise than information. */
const MIN_ROUNDS = 200;
const MIN_ELAPSED_MS = 5_000;

export interface Pace {
  /** Seconds of one round on one core, or null when too little has run to say. */
  msPerRound: number | null;
  /** Rough length of the final build in ms, or null when unknown. */
  finishMs: number | null;
}

export function measurePace(attempts: Attempt[], elapsedMs: number, workers: number): Pace {
  let rounds = 0;
  const bestRounds = new Map<string, { value: number; rounds: number }>();
  for (const a of attempts) {
    rounds += a.rounds;
    if (a.state !== 'done') continue;
    const b = bestRounds.get(a.engine);
    if (!b || a.value < b.value) bestRounds.set(a.engine, { value: a.value, rounds: a.rounds });
  }
  if (rounds < MIN_ROUNDS || elapsedMs < MIN_ELAPSED_MS) return { msPerRound: null, finishMs: null };
  const msPerRound = (elapsedMs * Math.max(1, workers)) / rounds;
  let finishRounds = 0;
  for (const b of bestRounds.values()) finishRounds += b.rounds;
  const finishMs = finishRounds > 0 ? Math.round(finishRounds * msPerRound * REFIT_FACTOR) : null;
  return { msPerRound, finishMs };
}

function span(ms: number): string {
  const s = Math.max(1, Math.round(ms / 1000));
  if (s < 60) return `${Math.max(5, Math.round(s / 5) * 5)} seconds`;
  const m = Math.round(s / 60);
  return m === 1 ? '1 minute' : `${m} minutes`;
}

/** One plain sentence about when training ends, or null when nothing honest can be said yet. */
export function finishSentence(msLeft: number, pace: Pace): string | null {
  if (pace.finishMs === null) return null;
  const search = timeLeft(msLeft).replace(' left', '');
  const rest = span(pace.finishMs);
  return `The search ends in ${search}. Building the final model should then take roughly ${rest}.`;
}
