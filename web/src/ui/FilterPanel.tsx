// The row filter. Its controls are always there; DuckDB is fetched the first time one is touched, never before.
import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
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
  const [load, setLoad] = useState<Load>({ status: 'idle' });
  // Touched once: DuckDB is wanted from then on.
  const [touched, setTouched] = useState(false);
  const [joiner, setJoiner] = useState<Joiner>(applied?.joiner ?? 'all');
  const [custom, setCustom] = useState<string | null>(applied?.custom ?? null);
  const [count, setCount] = useState<Count>(null);
  const [applying, setApplying] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const source = state.source;
  // Only the file's own columns: the ones made from dates or others are not in the file.
  const own = useMemo(
    (): FilterColumn[] =>
      (state.csv?.columns ?? [])
        .filter((c) => c.derivedFrom === undefined && !c.made)
        .map((c) => ({ name: c.name, numeric: c.canBeNumber, ...(c.decimalComma ? { decimalComma: true } : {}) })),
    [state.csv],
  );
  const [conditions, setConditions] = useState<Condition[]>(applied && applied.conditions.length > 0 ? applied.conditions : [firstCondition(own)]);
  const start = () => setTouched(true);
  // Undo, or another file, changes the filter from outside.
  const shown = useRef(applied);
  useEffect(() => {
    if (shown.current === applied) return;
    shown.current = applied;
    setConditions(applied && applied.conditions.length > 0 ? applied.conditions : [firstCondition(own)]);
    setJoiner(applied?.joiner ?? 'all');
    setCustom(applied?.custom ?? null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [applied]);
  const busy = state.busy !== null || state.training !== null;

  // Fetch DuckDB and read the chosen file into it once the filter is touched.
  useEffect(() => {
    if (!touched || !source) return;
    let stale = false;
    setLoad({ status: 'loading' });
    import('../filter/duck')
      .then((m) => m.openFilter(source, own))
      .then(
        (session) => {
          if (!stale) setLoad({ status: 'ready', session });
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
  }, [touched, source]);

  const session = load.status === 'ready' ? load.session : null;
  const columns = session?.columns ?? own;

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

  const update = (i: number, patch: Partial<Condition>) => {
    start();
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
  };

  async function apply() {
    if (!session || where === null || !source) return;
    setApplying(true);
    setProblem(null);
    try {
      const bytes = await session.export(where);
      // Kept so the page can name a row by its place in the whole file. Not needed for the filter itself.
      const rows = await session.rows(where).catch(() => null);
      const file = new File([bytes as BlobPart], source.name, { type: 'text/csv' });
      const summary = custom !== null ? custom.trim() : describeConditions(conditions, columns, joiner);
      const filter = { conditions, joiner, custom, summary, total: session.total, ...(rows && rows.length > 0 ? { rows } : {}) };
      shown.current = filter;
      dispatch({ type: 'filterApplied', file, filter });
    } catch (e) {
      setProblem(e instanceof Error ? e.message : 'The rows could not be filtered.');
    } finally {
      setApplying(false);
    }
  }

  function remove() {
    if (!source) return;
    dispatch({ type: 'filterApplied', file: source, filter: null });
    shown.current = null;
    setConditions([firstCondition(own)]);
    setCustom(null);
    setCount(null);
  }

  const same = applied !== null && where !== null && describe() === applied.summary;
  function describe(): string {
    return custom !== null ? custom.trim() : describeConditions(conditions, columns, joiner);
  }
  return (
    <div class="filter" onFocusCapture={start}>
      {custom === null ? (
        <div class="tool">
          <span class="tool-name">Keep rows where</span>
          {conditions.length > 1 && (
            <select aria-label="How the conditions combine" value={joiner} onChange={(e) => setJoiner(e.currentTarget.value as Joiner)}>
              <option value="all">all of these are true</option>
              <option value="any">any of these is true</option>
            </select>
          )}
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
                  <select id={i === 0 ? 'filter-first' : undefined} aria-label="Column" data-testid="condition-column" disabled={busy} value={c.column} onChange={(e) => update(i, { column: e.currentTarget.value })}>
                    {columns.map((x) => (
                      <option key={x.name} value={x.name}>
                        {x.name}
                      </option>
                    ))}
                  </select>
                  <select aria-label="Comparison" data-testid="condition-op" disabled={busy} value={c.op} onChange={(e) => update(i, { op: e.currentTarget.value as Op })}>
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
                      disabled={busy}
                      inputMode={column?.numeric ? 'decimal' : 'text'}
                      placeholder={column?.numeric ? (range ?? 'a number') : 'some text'}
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
                    <button type="button" class="tag-x" aria-label={`Remove condition ${i + 1}`} onClick={() => setConditions((cs) => cs.filter((_, j) => j !== i))}>
                      ×
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
          <button type="button" class="link-button" data-testid="condition-add" disabled={busy} onClick={() => setConditions((cs) => [...cs, firstCondition(columns)])}>
            Add condition
          </button>
          <button type="button" class="link-button" data-testid="filter-sql-toggle" disabled={busy} onClick={() => { start(); setCustom(whereSql(conditions, columns, joiner) ?? ''); }}>
            Use SQL
          </button>
        </div>
      ) : (
        <div class="tool tool-sql">
          <label for="filter-sql" class="tool-name">
            Keep rows where
          </label>
          <textarea
            id="filter-sql"
            data-testid="filter-sql"
            rows={2}
            spellcheck={false}
            placeholder={`"price" > 100000 AND "city" = 'Lyon'`}
            title="Column names go in double quotes, text in single quotes. Text matches whatever its capitals. This runs in DuckDB, inside this tab."
            value={custom}
            onInput={(e) => setCustom(e.currentTarget.value)}
          />
          <button type="button" class="link-button" onClick={() => setCustom(null)}>
            Back to the simple filter
          </button>
        </div>
      )}
      {(touched || applied) && (
        <div class="tool filter-state">
          {load.status === 'loading' && (
            <span class="hint" role="status">
              Getting the filter tool ready. The first time takes a moment…
            </span>
          )}
          {load.status === 'failed' && <span class="warning">{load.message}</span>}
          {session && (
            <span class="filter-count" aria-live="polite" data-testid="filter-count">
              {where === null && 'Fill in a value to see how many rows it keeps.'}
              {where !== null && counted === null && 'Counting…'}
              {kept !== null &&
                (kept === 0
                  ? 'No rows match, so there would be nothing to learn from.'
                  : `Keeps ${kept.toLocaleString('en-US')} of ${session.total.toLocaleString('en-US')} rows.`)}
              {counted && 'problem' in counted && `That condition could not be read: ${counted.problem}`}
            </span>
          )}
          {problem && <span class="warning">{problem}</span>}
          {session && !same && (
            <button type="button" class="small" data-testid="filter-apply" disabled={!canApply} onClick={() => void apply()}>
              {applying ? 'Filtering…' : 'Use these rows'}
            </button>
          )}
          {applied && (
            <span class="filter-applied" data-testid="filter-applied">
              In use: only rows where <strong>{applied.summary}</strong>{' '}
              <button type="button" class="link-button" data-testid="filter-remove" disabled={busy} onClick={remove}>
                Use all rows again
              </button>
            </span>
          )}
        </div>
      )}
    </div>
  );
}
