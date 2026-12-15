// The rows set aside that the best model got most wrong: worth a look in the person's own file.
import type { Surprises as SurpriseList } from '../tuner/surprises';

const sureText = (v: number): string => `${Math.round(v * 100)}% sure`;
const shown = (v: string): string => (v === '' ? '(empty)' : v);

export function Surprises({ list, target }: { list: SurpriseList | undefined; target: string }) {
  if (!list || list.rows.length === 0) return null;
  return (
    <section class="part surprises" data-testid="surprises">
      <h3>Rows it got most wrong</h3>
      <p class="hint">
        From the rows set aside for the check, before the model had learned from them. These are worth checking for typing
        mistakes or unusual cases. Row numbers are as a spreadsheet shows them, with the column names in row 1.
      </p>
      <div class="surprises-wrap">
        <table class="check-table" data-testid="surprises-table">
          <thead>
            <tr>
              <th scope="col">Row</th>
              <th scope="col">True “{target}”</th>
              <th scope="col">Its answer</th>
              {list.columns.map((c) => (
                <th scope="col" key={c} title={c}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {list.rows.map((r) => (
              <tr key={r.row}>
                <th scope="row">{r.row.toLocaleString('en-US')}</th>
                <td>{shown(r.actual)}</td>
                <td>
                  {shown(r.answer)}
                  {r.sure !== undefined && <span class="surprises-sure"> ({sureText(r.sure)})</span>}
                </td>
                {r.cells.map((v, i) => (
                  <td key={list.columns[i]}>{shown(v)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {list.columns.length > 0 && <p class="hint">Beside them, the columns the model paid most attention to.</p>}
    </section>
  );
}
