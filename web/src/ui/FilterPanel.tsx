// The row filter. DuckDB is fetched the first time this box is opened, never before.
import { useEffect, useRef, useState } from 'preact/hooks';
import {
  OP_LABELS,
  describeConditions,
  needsValue,
  opsFor,
  whereSql,
  type Condition,
  type FilterColumn,
  type Joiner,
  type Op,
} from '../filter/conditions';
import type { ColumnValues, FilterSession } from '../filter/duck';
import type { Dispatch } from './App';
import type { AppState } from './state';

type Load = { status: 'idle' } | { status: 'loading' } | { status: 'ready'; session: FilterSession } | { status: 'failed'; message: string };

type Count = { where: string; kept: number } | { where: string; problem: string } | null;

function firstCondition(columns: FilterColumn[]): Condition {
  return { column: columns[0]?.name ?? '', op: 'eq', value: '' };
}

export function FilterPanel({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const applied = state.filter;
  const [open, setOpen] = useState(false);
  const [load, setLoad] = useState<Load>({ status: 'idle' });
  const [conditions, setConditions] = useState<Condition[]>(applied?.conditions ?? []);
  const [joiner, setJoiner] = useState<Joiner>(applied?.joiner ?? 'all');
  const [custom, setCustom] = useState<string | null>(applied?.custom ?? null);
  const [count, setCount] = useState<Count>(null);
  const [applying, setApplying] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const source = state.source;
  const busy = state.busy !== null || state.training !== null;

  // Fetch DuckDB and read the chosen file into it once the box is open.
  useEffect(() => {
    if (!open || !source || !state.csv) return;
    let stale = false;
    setLoad({ status: 'loading' });
    // Only the file's own columns: the ones made from dates are not in the file.
    const columns: FilterColumn[] = state.csv.columns
      .filter((c) => c.derivedFrom === undefined)
      .map((c) => ({ name: c.name, numeric: c.canBeNumber, ...(c.decimalComma ? { decimalComma: true } : {}) }));
    import('../filter/duck')
      .then((m) => m.openFilter(source, columns))
      .then(
        (session) => {
          if (stale) return;
          setLoad({ status: 'ready', session });
          setConditions((cs) => (cs.length > 0 ? cs : [firstCondition(session.columns)]));
        },
        (e: unknown) => {
          if (!stale) setLoad({ status: 'failed', message: e instanceof Error ? e.message : 'The filter tool could not start.' });
        },
      );
    return () => {
      stale = true;
    };
    // The file decides what is loaded; the columns are read once, when it opens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, source]);

  const session = load.status === 'ready' ? load.session : null;
  const columns = session?.columns ?? [];

  // What each column in use holds, so the value box can offer real values.
  const [values, setValues] = useState<Record<string, ColumnValues>>({});
  const inUse = conditions.map((c) => c.column).join('\n');
  useEffect(() => {
    if (!session) return;
    let stale = false;
    for (const name of new Set(inUse.split('\n'))) {
      if (name === '') continue;
      void session.values(name).then((v) => {
        if (!stale) setValues((all) => (all[name] ? all : { ...all, [name]: v }));
      });
    }
    return () => {
      stale = true;
    };
  }, [session, inUse]);
  const where = custom !== null ? custom.trim() || null : whereSql(conditions, columns, joiner);

  // Count the rows the filter keeps, a moment after the person stops typing.
  const latest = useRef(0);
  useEffect(() => {
    if (!session || where === null) {
      setCount(null);
      return;
    }
    const mine = ++latest.current;
    const timer = setTimeout(() => {
      session.count(where).then(
        (kept) => {
          if (latest.current === mine) setCount({ where, kept });
        },
        (e: unknown) => {
          if (latest.current === mine) setCount({ where, problem: e instanceof Error ? e.message : 'This condition could not be read.' });
        },
      );
    }, 250);
    return () => clearTimeout(timer);
  }, [session, where]);

  const counted = count !== null && count.where === where ? count : null;
  const kept = counted && 'kept' in counted ? counted.kept : null;
  const canApply = session !== null && where !== null && kept !== null && kept > 0 && !busy && !applying;

  const update = (i: number, patch: Partial<Condition>) =>
    setConditions((cs) =>
      cs.map((c, j) => {
        if (j !== i) return c;
        const next = { ...c, ...patch };
        // A column of the other kind may not have the chosen comparison.
        const column = columns.find((x) => x.name === next.column);
        if (column && !opsFor(column).includes(next.op)) next.op = 'eq';
        return next;
      }),
    );

  async function apply() {
    if (!session || where === null || !source) return;
    setApplying(true);
    setProblem(null);
    try {
      const bytes = await session.export(where);
      const file = new File([bytes as BlobPart], source.name, { type: 'text/csv' });
      const summary = custom !== null ? custom.trim() : describeConditions(conditions, columns, joiner);
      dispatch({ type: 'filterApplied', file, filter: { conditions, joiner, custom, summary, total: session.total } });
      setOpen(false);
    } catch (e) {
      setProblem(e instanceof Error ? e.message : 'The rows could not be filtered.');
    } finally {
      setApplying(false);
    }
  }

  function remove() {
    if (!source) return;
    dispatch({ type: 'filterApplied', file: source, filter: null });
    setConditions([]);
    setCustom(null);
    setCount(null);
    setOpen(false);
  }

  return (
    <div class="filter">
      {applied && (
        <p class="filter-applied" data-testid="filter-applied">
          <span>
            Only rows where <strong>{applied.summary}</strong>
          </span>
          <button type="button" class="link-button" data-testid="filter-remove" disabled={busy} onClick={remove}>
            Use all rows again
          </button>
        </p>
      )}
      <details class="fold" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary data-testid="filter-toggle">{applied ? 'Change the filter' : 'Use only some of the rows'}</summary>
        <div class="fold-body">
          {load.status === 'loading' && (
            <p class="status" role="status">
              Getting the filter tool ready. The first time takes a moment…
            </p>
          )}
          {load.status === 'failed' && <p class="warning">{load.message}</p>}
          {session && (
            <>
              {custom === null ? (
                <>
                  <p class="filter-lead">
                    Keep rows where{' '}
                    {conditions.length > 1 && (
                      <>
                        <select aria-label="How the conditions combine" value={joiner} onChange={(e) => setJoiner(e.currentTarget.value as Joiner)}>
                          <option value="all">all</option>
                          <option value="any">any</option>
                        </select>{' '}
                        of these are true
                      </>
                    )}
                  </p>
                  <ul class="conditions">
                    {conditions.map((c, i) => {
                      const column = columns.find((x) => x.name === c.column);
                      const ops = column ? opsFor(column) : [];
                      const kind = column?.numeric ? 'number' : 'text';
                      const holds = values[c.column];
                      const range = holds && holds.min !== null && holds.max !== null ? `${holds.min.toLocaleString('en-US')} to ${holds.max.toLocaleString('en-US')}` : null;
                      const listId = `filter-values-${i}`;
                      return (
                        <li key={i} class="condition" data-testid="condition">
                          <select aria-label="Column" data-testid="condition-column" value={c.column} onChange={(e) => update(i, { column: e.currentTarget.value })}>
                            {columns.map((x) => (
                              <option key={x.name} value={x.name}>
                                {x.name}
                              </option>
                            ))}
                          </select>
                          <select aria-label="Comparison" data-testid="condition-op" value={c.op} onChange={(e) => update(i, { op: e.currentTarget.value as Op })}>
                            {ops.map((op) => (
                              <option key={op} value={op}>
                                {OP_LABELS[op][kind]}
                              </option>
                            ))}
                          </select>
                          {needsValue(c.op) && (
                            <input
                              type="text"
                              aria-label="Value"
                              data-testid="condition-value"
                              inputMode={column?.numeric ? 'decimal' : 'text'}
                              placeholder={column?.numeric ? (range ?? 'a number') : 'some text'}
                              title={column?.numeric && range ? `This column goes from ${range}` : undefined}
                              list={!column?.numeric && holds && holds.common.length > 0 ? listId : undefined}
                              value={c.value}
                              onInput={(e) => update(i, { value: e.currentTarget.value })}
                            />
                          )}
                          {needsValue(c.op) && !column?.numeric && holds && holds.common.length > 0 && (
                            <datalist id={listId} data-testid="condition-values">
                              {holds.common.map((v) => (
                                <option key={v} value={v} />
                              ))}
                            </datalist>
                          )}
                          {needsValue(c.op) && column?.numeric && range && <span class="hint condition-range">goes from {range}</span>}
                          {conditions.length > 1 && (
                            <button
                              type="button"
                              class="link-button"
                              aria-label={`Remove condition ${i + 1}`}
                              onClick={() => setConditions((cs) => cs.filter((_, j) => j !== i))}
                            >
                              Remove
                            </button>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                  <p class="filter-more">
                    <button type="button" class="link-button" data-testid="condition-add" onClick={() => setConditions((cs) => [...cs, firstCondition(columns)])}>
                      Add another condition
                    </button>
                    <button
                      type="button"
                      class="link-button"
                      data-testid="filter-sql-toggle"
                      onClick={() => setCustom(whereSql(conditions, columns, joiner) ?? '')}
                    >
                      Write it in SQL instead
                    </button>
                  </p>
                </>
              ) : (
                <>
                  <label for="filter-sql" class="filter-lead">
                    Keep rows where this SQL condition is true
                  </label>
                  <textarea
                    id="filter-sql"
                    data-testid="filter-sql"
                    rows={3}
                    spellcheck={false}
                    placeholder={`"price" > 100000 AND "city" = 'Lyon'`}
                    value={custom}
                    onInput={(e) => setCustom(e.currentTarget.value)}
                  />
                  <p class="hint">
                    Column names go in double quotes, text in single quotes. Columns that hold numbers compare as
                    numbers; text matches whatever its capitals. This runs in DuckDB, inside this tab.
                  </p>
                  <p class="filter-more">
                    <button type="button" class="link-button" onClick={() => setCustom(null)}>
                      Back to the simple filter
                    </button>
                  </p>
                </>
              )}

              <p class="filter-count" aria-live="polite" data-testid="filter-count">
                {where === null && 'Fill in a condition to see how many rows it keeps.'}
                {where !== null && counted === null && 'Counting…'}
                {kept !== null &&
                  (kept === 0
                    ? 'No rows match, so there would be nothing to learn from.'
                    : `Keeps ${kept.toLocaleString('en-US')} of ${session.total.toLocaleString('en-US')} rows.`)}
                {counted && 'problem' in counted && `That condition could not be read: ${counted.problem}`}
              </p>
              {problem && <p class="warning">{problem}</p>}
              <div class="actions">
                <button type="button" class="primary" data-testid="filter-apply" disabled={!canApply} onClick={() => void apply()}>
                  {applying ? 'Filtering…' : 'Use these rows'}
                </button>
              </div>
            </>
          )}
        </div>
      </details>
    </div>
  );
}
