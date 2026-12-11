import type { Schema } from '../data/encode';

/** The labels as shown to a person: for yes/no columns, the column with the value that counts as having it. */
export function labelNames(s: Schema): string[] {
  const src = s.labelSource;
  if (src?.kind !== 'columns') return s.classLabels;
  return src.columns.map((c, i) => `${c} = ${src.values[i]?.[1] ?? ''}`);
}
