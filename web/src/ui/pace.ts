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

// Large file notice. This is a simple model, not a measurement: one attempt costs about
// rows x columns x ROUNDS_PER_ATTEMPT "cell-rounds", and one core does CELL_ROUNDS_PER_MS of them
// (rough figure for the WASM engines; many attempts are cut short, so the typical round count is low).
// Before any training there is nothing to measure, and a real probe would cost the time it is meant to save.
const ROUNDS_PER_ATTEMPT = 100;
const CELL_ROUNDS_PER_MS = 270_000;
/** Fewer settings than this and the search has little room to find good ones. */
const FEW_ATTEMPTS = 40;

const ORDER = ['quick', 'balanced', 'thorough'] as const;
const BUDGET: Record<(typeof ORDER)[number], number> = { quick: 30_000, balanced: 120_000, thorough: 600_000 };

/** Roughly how many settings the effort will try, in total over `cores` running at once. */
export function estimateAttempts(rows: number, cols: number, effort: (typeof ORDER)[number], cores: number): number {
  const perAttemptMs = Math.max(1, (rows * Math.max(1, cols) * ROUNDS_PER_ATTEMPT) / CELL_ROUNDS_PER_MS);
  return Math.max(1, Math.round((BUDGET[effort] * Math.max(1, cores)) / perAttemptMs));
}

function roughly(n: number): string {
  if (n < 20) return String(n);
  const mag = 10 ** Math.floor(Math.log10(n) - 1);
  return (Math.round(n / mag) * mag).toLocaleString('en-US');
}

/** A notice for big files, or null when the chosen effort has room enough. */
export function largeFileNotice(rows: number, cols: number, effort: (typeof ORDER)[number], cores: number): string | null {
  const n = estimateAttempts(rows, cols, effort, cores);
  if (n >= FEW_ATTEMPTS) return null;
  const next = ORDER[ORDER.indexOf(effort) + 1];
  const tail = next ? ` A longer search (${next === 'balanced' ? '2' : '10'} minutes) would try about ${roughly(estimateAttempts(rows, cols, next, cores))}.` : '';
  return `This is a large file. In the time chosen, about ${roughly(n)} settings can be tried, which is few.${tail}`;
}
