// Rows of a table as a dense grid: numbered rows, headings that stay in view, numbers to the right.
import type { ComponentChildren } from 'preact';
import { Icon } from './icons';
import { tidyCell } from './tidy';

export interface GridColumn {
  name: string;
  /** Under the name: what the column holds. */
  type?: string;
  numeric?: boolean;
  /** The column being predicted, or a prediction. */
  marked?: boolean;
  /** Holds chances from 0 to 1: shown as percentages. */
  share?: boolean;
  /** Numbers that are names (an id, a code): shown as they are. */
  exact?: boolean;
  /** Not used by the model. */
  faint?: boolean;
  /** A two-answer prediction: each answer as a chip, so the two can be told apart down the column. */
  pair?: Pair;
}

/**
 * The two answers of a yes/no-like prediction. `yes` is the answer that means yes when the pair reads
 * as yes and no; otherwise null, and the chips only tell the two apart. `second` is the answer the
 * "chance of ..." column is the chance of.
 */
export interface Pair { second: string; yes: string | null }

function Chip({ cell, pair }: { cell: string; pair: Pair }) {
  const second = cell === pair.second;
  return (
    <span class={`pred-chip ${second ? 'is-second' : 'is-first'}`}>
      {pair.yes !== null ? <Icon name={cell === pair.yes ? 'check' : 'cross'} /> : <span class="pred-dot" aria-hidden="true" />}
      {cell}
    </span>
  );
}

export function Grid({ columns, rows, testId, label, heading }: {
  columns: GridColumn[]; rows: string[][]; testId: string; label: string;
  /** What stands for a column's name; the name itself when absent. */
  heading?: (c: GridColumn) => ComponentChildren;
}) {
  const cls = (c: GridColumn): string => `${c.marked ? 'is-target' : c.faint ? 'is-unused' : ''}${c.numeric ? ' is-number' : ''}`.trim();
  const classes = columns.map(cls);
  return (
    <div class="grid-scroll" tabIndex={0} role="group" aria-label={label}>
      <table class="grid" data-testid={testId}>
        <thead>
          <tr>
            <td class="grid-corner" />
            {columns.map((c, j) => (
              <th key={c.name} scope="col" class={classes[j]}>
                {heading ? heading(c) : <span class="grid-name">{c.name}</span>}
                {c.type !== undefined && <span class="grid-type">{c.type}</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              <th scope="row" class="grid-index">
                {i + 1}
              </th>
              {columns.map((c, j) => {
                const cell = row[j] ?? '';
                const shown = c.numeric && !c.exact ? tidyCell(cell, c.share) : cell;
                return (
                  <td key={c.name} class={classes[j]} title={shown === cell ? undefined : cell}>
                    {c.pair && cell !== '' ? <Chip cell={cell} pair={c.pair} /> : shown}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
