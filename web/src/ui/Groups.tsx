// The model's answers on the rows set aside, compared between groups of people or things.
import type { GroupSummary } from '../data/groups';
import type { Dispatch } from './App';
import { plainNumber, type AppState } from './state';

const percent = (v: number | null | undefined) => (v === null || v === undefined ? '–' : `${(v * 100).toLocaleString('en-US', { maximumFractionDigits: 1 })}%`);

function GroupTable({ s, id, rows }: { s: GroupSummary; id: string; rows: string }) {
  if (s.groups.length === 0) return <p class="hint" data-testid={`${id}-none`}>No value of “{s.column}” has at least 10 of {rows}, so there is nothing to compare.</p>;
  const yes = s.second ?? 'the second answer';
  return (
    <>
      <table class="check-table" data-testid={id}>
        <thead>
          <tr>
            <th scope="col">{s.column}</th>
            <th scope="col">Rows</th>
            {s.task === 'regression' && <th scope="col">Off by, on average</th>}
            {s.task === 'regression' && <th scope="col">Leans</th>}
            {s.task === 'binary' && <th scope="col">Given “{yes}”</th>}
            {s.task === 'binary' && <th scope="col">“{yes}” found</th>}
            {s.task === 'binary' && <th scope="col">False alarms</th>}
            {s.task !== 'regression' && <th scope="col">Right</th>}
          </tr>
        </thead>
        <tbody>
          {s.groups.map((g) => (
            <tr key={g.group}>
              <th scope="row">{g.group}</th>
              <td>{g.rows.toLocaleString('en-US')}</td>
              {s.task === 'regression' && <td>{plainNumber(g.mae ?? NaN)}</td>}
              {s.task === 'regression' && <td>{g.bias === undefined ? '–' : `${g.bias > 0 ? '+' : ''}${plainNumber(g.bias)}`}</td>}
              {s.task === 'binary' && <td>{percent(g.given)}</td>}
              {s.task === 'binary' && <td>{percent(g.caught)}</td>}
              {s.task === 'binary' && <td>{percent(g.falseAlarms)}</td>}
              {s.task !== 'regression' && <td>{percent(g.right)}</td>}
            </tr>
          ))}
        </tbody>
      </table>
      <p class="hint">
        {s.task === 'binary' && `“Given”: the share of the group’s rows answered “${yes}”. “Found”: of its true “${yes}” rows, the share caught. “False alarms”: of its other rows, the share wrongly answered “${yes}”. `}
        {s.task === 'regression' && '“Leans”: the average of its guess minus the true value; above zero it tends to say too much for the group. '}
        {s.unlisted > 0 && `${s.unlisted.toLocaleString('en-US')} rows are in groups too small (under 10 rows) or too many to list. `}
        Small groups differ by chance alone: look at the row counts before reading much into a gap. A gap is a
        reason to look closer, not proof of unfair treatment, and no gap here does not prove fairness.
      </p>
    </>
  );
}

export function Groups({ state, dispatch, on }: { state: AppState; dispatch: Dispatch; on?: 'file' }) {
  const file = on === 'file';
  const g = file ? state.fileGroups : state.groups;
  const checked = state.prediction?.checked;
  if (file ? !checked : !state.groups.ready || !state.csv) return null;
  const columns = file ? checked!.columns : state.csv!.headers.filter((h) => h !== state.models[0]?.schema.target);
  const busy = state.busy !== null || state.training !== null;
  const id = file ? 'file-groups' : 'groups';
  return (
    <details class="fold" data-testid={id}>
      <summary data-testid={`${id}-toggle`}>Compare groups: is it as good for everyone?</summary>
      <div class="fold-body">
        <p class="hint">
          Pick a column that splits the rows into groups (a region, an age band, a customer type). The page compares the
          model’s answers between them on {file ? 'the rows of this file' : 'the rows set aside'}. The column does not have to be one the model learned from.
        </p>
        <div class="field-row">
          <label for={`${id}-column`}>Groups by</label>
          <select
            id={`${id}-column`}
            data-testid={`${id}-column`}
            disabled={busy}
            value={g.column ?? ''}
            onChange={(e) => e.currentTarget.value !== '' && dispatch({ type: 'groupsAsked', column: e.currentTarget.value, ...(file ? { on: 'file' as const } : {}) })}
          >
            <option value="">Choose a column…</option>
            {columns.map((h) => (
              <option key={h} value={h}>
                {h}
              </option>
            ))}
          </select>
        </div>
        {g.waiting && <p class="status">Comparing…</p>}
        {g.summary && <GroupTable s={g.summary} id={`${id}-table`} rows={file ? 'the rows of this file' : 'the rows set aside'} />}
      </div>
    </details>
  );
}
