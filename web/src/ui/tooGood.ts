// The check after training: a result that looks too good to be true. Pure, so it can be tested alone.
// The check before training (data/warnings.ts) only sees one column that gives the answer away by
// itself. This one reads the finished model: how well it scored and which column it leaned on.

/** The score counts as near-perfect from here: AUC, R squared, or accuracy when there is no AUC. */
export const NEAR_PERFECT = 0.99;
/**
 * With a near-perfect score, one column carrying this share of the model's weight (gain) is a likely give-away.
 * Iris-like data spreads its weight over its petal columns (the top one near half) and stays below. A copy of the
 * answer with a little noise can land near 0.7, because the trees split some of its work with the honest columns.
 */
export const DOMINANT_SHARE = 0.6;
/** A top column that is almost all different values per row (an ID) is flagged even when the score is not perfect, if it holds at least this share of the weight. */
export const ID_MIN_SHARE = 0.3;
/** A column counts as an ID when at least this share of its rows have a value of their own. */
export const ID_UNIQUE_SHARE = 0.9;
/** Fewer rows than this cannot show whether a column is an ID. */
export const ID_MIN_ROWS = 30;
/** A number column is only called an ID when its name says so. */
const ID_NAME = /(^|[^a-z0-9])(id|uuid|guid|index|idx|key|no|number)$|^(id|uuid|guid)([^a-z]|$)|^(row|record|customer|user|order)[ _-]?(id|no|number)$/i;

export interface TooGoodInput {
  scores: { auc?: number; r2?: number; accuracy?: number };
  importance: { name: string; gain: number }[];
  /** Rows in the file. */
  rows: number;
  /** What is known of the columns the model used: how many different values each has, and whether it was read as a number. */
  columns: { name: string; distinct: number; numeric: boolean }[];
  /** Columns the check before training already said give the answer away. */
  flagged?: string[];
}

export interface TooGoodFinding {
  column: string;
  /** `leak`: nearly perfect, resting on this column. `id`: it looks like an ID. */
  why: 'leak' | 'id';
  /** The column's share of the model's weight, 0 to 1. */
  share: number;
}

export function nearPerfect(scores: TooGoodInput['scores']): boolean {
  if (scores.auc !== undefined) return scores.auc >= NEAR_PERFECT;
  if (scores.r2 !== undefined) return scores.r2 >= NEAR_PERFECT;
  return scores.accuracy !== undefined && scores.accuracy >= NEAR_PERFECT;
}

export function looksLikeId(c: TooGoodInput['columns'][number], rows: number): boolean {
  if (rows < ID_MIN_ROWS || c.distinct < ID_UNIQUE_SHARE * rows) return false;
  return !c.numeric || ID_NAME.test(c.name.trim());
}

/** The column the result leans on too much to be trusted, or null. */
export function tooGoodCheck(i: TooGoodInput): TooGoodFinding | null {
  const total = i.importance.reduce((n, f) => n + (f.gain > 0 ? f.gain : 0), 0);
  if (i.importance.length < 2 || total <= 0) return null;
  const top = [...i.importance].sort((a, b) => b.gain - a.gain)[0]!;
  const share = top.gain / total;
  const info = i.columns.find((c) => c.name === top.name);
  if (info && share >= ID_MIN_SHARE && looksLikeId(info, i.rows)) return { column: top.name, why: 'id', share };
  // A column flagged before training that the model then leans on most is the same give-away, seen twice.
  if (nearPerfect(i.scores) && (share >= DOMINANT_SHARE || (i.flagged ?? []).includes(top.name))) return { column: top.name, why: 'leak', share };
  return null;
}
