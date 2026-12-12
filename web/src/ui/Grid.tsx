// Rows of a table as a dense grid: numbered rows, headings that stay in view, numbers to the right.
import type { ComponentChildren } from 'preact';

export interface GridColumn {
  name: string;
  /** Under the name: what the column holds. */
  type?: string;
  numeric?: boolean;
  /** The column being predicted, or a prediction. */
  marked?: boolean;
  /** Not used by the model. */
  faint?: boolean;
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
              {columns.map((c, j) => (
                <td key={c.name} class={classes[j]}>
                  {row[j] ?? ''}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
