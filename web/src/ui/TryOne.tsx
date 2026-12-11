// One row typed in by hand: the answer appears as the person types, with what moved it.
import { cutText } from '../tuner/metrics';
import { useEffect, useState } from 'preact/hooks';
import type { Schema } from '../data/encode';
import type { OneAnswer, Reason } from '../model/predict';
import type { Dispatch } from './App';
import { activeSchema, canPredict, plainNumber, type AppState } from './state';

const REASONS_SHOWN = 6;
/** Boxes shown at first when the model has many columns: the ones that matter most. */
const FIELDS_SHOWN = 8;

function startValues(schema: Schema): Record<string, string> {
  const out: Record<string, string> = {};
  for (const f of schema.features) out[f.name] = f.typical ?? '';
  return out;
}

function reasonText(r: Reason, a: OneAnswer): string {
  const what = r.value === '' ? `${r.name} left empty` : `${r.name} = ${r.value}`;
  if (a.task === 'regression') return `${what} moved it ${r.amount > 0 ? 'up' : 'down'} by ${plainNumber(Math.abs(r.amount))}`;
  return `${what} ${r.amount > 0 ? 'points to' : 'points away from'} “${a.reasonsFor ?? a.prediction}”`;
}

function Answer({ answer, target }: { answer: OneAnswer; target: string }) {
  const shown = answer.reasons.filter((r) => r.amount !== 0).slice(0, REASONS_SHOWN);
  const max = Math.max(...shown.map((r) => Math.abs(r.amount)), 0);
  return (
    <>
      <p class="one-answer" data-testid="one-answer">
        {answer.task === 'regression' ? (
          <>
            “{target}” would be about <strong>{plainNumber(Number(answer.prediction))}</strong>
          </>
        ) : answer.chances ? (
          <>This row would get {answer.prediction === '' ? <strong>none of the labels</strong> : <strong>{answer.prediction}</strong>}</>
        ) : (
          <>
            “{target}” would be <strong>{answer.prediction}</strong>
            {answer.cut ? (
              <span class="one-sure">
                {' '}
                (chance of “{answer.cut.label}”: {chanceText(answer.cut.chance, answer.cut.from)}, given from {cutText(answer.cut.from)} on)
              </span>
            ) : (
              answer.probability !== null && <span class="one-sure"> ({Math.round(answer.probability * 100)}% sure)</span>
            )}
          </>
        )}
      </p>
      {answer.unusable.length > 0 && (
        <p class="warning">
          The model cannot use what is typed for {answer.unusable.join(', ')} (a value it never saw in training, or not
          a number), so it treated {answer.unusable.length === 1 ? 'it' : 'them'} as empty.
        </p>
      )}
      {answer.chances && (
        <ul class="chances" data-testid="one-chances">
          {answer.chances.slice(0, 8).map((c) => (
            <li key={c.label} class={c.given ? 'is-given' : ''}>
              <span class="chance-label" title={c.label}>
                {c.label}
              </span>
              <span class="importance-track" aria-hidden="true">
                <span class="importance-bar" style={{ width: `${(c.chance * 100).toFixed(1)}%` }} />
              </span>
              <span class="chance-value">{Math.round(c.chance * 100)}%</span>
            </li>
          ))}
        </ul>
      )}
      {shown.length > 0 && (
        <>
          <h4>{answer.reasonsFor !== undefined ? `Why “${answer.reasonsFor}”, the likeliest label` : 'Why this answer'}</h4>
          <ul class="reasons" data-testid="one-reasons">
            {shown.map((r) => (
              <li key={r.name} class={r.amount > 0 ? 'is-up' : 'is-down'}>
                <span class="reason-text">{reasonText(r, answer)}</span>
                <span class="reason-track" aria-hidden="true">
                  <span class="reason-bar" style={{ width: `${max > 0 ? ((Math.abs(r.amount) / max) * 100).toFixed(1) : 0}%` }} />
                </span>
              </li>
            ))}
          </ul>
          <p class="hint">
            {answer.task === 'regression'
              ? 'Starting from the model’s usual answer, each column moved the number by this much. Biggest first.'
              : 'Longer bars mattered more for this row. Biggest first.'}
          </p>
        </>
      )}
    </>
  );
}

function Form({ state, dispatch, schema, order }: { state: AppState; dispatch: Dispatch; schema: Schema; order: string[] }) {
  const [all, setAll] = useState(false);
  const [values, setValues] = useState<Record<string, string>>(() => startValues(schema));
  const ready = canPredict(state);

  // Ask again a moment after the last change, and once the page is free.
  useEffect(() => {
    if (!ready) return;
    const timer = setTimeout(() => dispatch({ type: 'rowTyped', values }), 200);
    return () => clearTimeout(timer);
  }, [values, ready, dispatch, schema.threshold]);

  const set = (name: string, value: string) => setValues((v) => ({ ...v, [name]: value }));
  const answer = state.one.answer;
  // Most useful columns first; the rest keep their usual values until asked for.
  const ranked = [...schema.features].sort((a, b) => {
    const [ia, ib] = [order.indexOf(a.name), order.indexOf(b.name)];
    return (ia < 0 ? order.length : ia) - (ib < 0 ? order.length : ib);
  });
  const many = ranked.length > FIELDS_SHOWN + 2;
  const fields = many && !all ? ranked.slice(0, FIELDS_SHOWN) : ranked;

  return (
    <div class="try-one" data-testid="try-one">
      <h3>Try one by hand</h3>
      <p class="hint">Change any value and the answer follows. The boxes start at usual values from the training data.</p>
      <div class="one-fields">
        {fields.map((f) => {
          const i = schema.features.indexOf(f);
          const id = `one-${i}`;
          return (
            <div class="one-field" key={f.name}>
              <label for={id}>{f.name}</label>
              {f.kind === 'categorical' ? (
                <select id={id} data-testid={`one-field-${f.name}`} value={values[f.name] ?? ''} onChange={(e) => set(f.name, e.currentTarget.value)}>
                  <option value="">(empty)</option>
                  {(f.categories ?? []).map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id={id}
                  type="text"
                  inputMode="decimal"
                  data-testid={`one-field-${f.name}`}
                  value={values[f.name] ?? ''}
                  onInput={(e) => set(f.name, e.currentTarget.value)}
                />
              )}
            </div>
          );
        })}
      </div>
      {many && (
        <p class="hint">
          {all
            ? `All ${ranked.length} columns are shown. `
            : `The ${FIELDS_SHOWN} columns that matter most are shown; the other ${ranked.length - FIELDS_SHOWN} stay at their usual values. `}
          <button type="button" class="link-button" data-testid="one-all" onClick={() => setAll(!all)}>
            {all ? 'Show fewer' : `Show all ${ranked.length}`}
          </button>
        </p>
      )}
      <div class="one-result" aria-live="polite">
        {answer ? <Answer answer={answer} target={schema.target} /> : <p class="status">{state.one.waiting ? 'Working it out…' : ''}</p>}
      </div>
    </div>
  );
}

/** A chance next to its cut-off: in tenths of a percent where the cut-off is, so the two can be compared. */
const chanceText = (chance: number, from: number): string =>
  from < 0.01 || from > 0.99 ? `${Number((chance * 100).toFixed(1))}%` : `${Math.round(chance * 100)}%`;

export function TryOne({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const schema = activeSchema(state);
  if (!schema) return null;
  // A different model starts the form afresh.
  const key = state.useLoaded ? `loaded:${state.loadedModel?.fileName ?? ''}` : `trained:${state.models[0]?.createdAt ?? ''}`;
  const best = state.useLoaded ? undefined : state.results[0];
  const order = best ? [...best.importance].sort((a, b) => b.gain - a.gain).map((f) => f.name) : [];
  return <Form key={key} state={state} dispatch={dispatch} schema={schema} order={order} />;
}
