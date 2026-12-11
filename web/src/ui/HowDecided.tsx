// How the page read the column to predict, every other way it could be predicted, and what
// pressing Train will do. The person can overrule the page here.
import type { Dispatch } from './App';
import { factsSentence, kindChoices, trainingPlan } from './plan';
import type { AppState } from './state';

export function HowDecided({ state, dispatch, locked }: { state: AppState; dispatch: Dispatch; locked: boolean }) {
  const kinds = kindChoices(state);
  if (kinds.length === 0 || !state.detection?.ok) return null;
  const facts = factsSentence(state);
  const rule = state.detection.facts?.rule;
  const plan = trainingPlan(state);
  const overruled = kinds.some((k) => k.chosen && !k.suggested && k.kind !== 'forecast');
  return (
    <details class="fold" data-testid="how">
      <summary data-testid="how-toggle">How this was decided, and what happens when you train</summary>
      <div class="fold-body">
        <h4>What the page saw</h4>
        {facts && <p data-testid="how-facts">{facts}</p>}
        {rule && (
          <p class="hint" data-testid="how-rule">
            {rule}
            {overruled && ' You chose otherwise below.'}
          </p>
        )}

        <h4>Predict it as</h4>
        <fieldset class="kinds" disabled={locked}>
          <legend class="visually-hidden">How to predict “{state.target}”</legend>
          {kinds.map((k) => (
            <div class={`kind${k.possible ? '' : ' is-off'}`} key={k.kind}>
              <input
                type="radio"
                name="kind"
                id={`kind-${k.kind}`}
                data-testid={`kind-${k.kind}`}
                checked={k.chosen}
                disabled={!k.possible}
                onChange={() => dispatch({ type: 'wayChosen', way: k.kind })}
              />
              <label for={`kind-${k.kind}`}>
                <span class="kind-name">
                  {k.label}
                  {k.suggested && <span class="kind-tag"> (the page’s pick)</span>}
                </span>
                <span class="kind-does">{k.does}</span>
                {k.why && <span class="kind-why" data-testid={`kind-why-${k.kind}`}>Not possible here: {k.why}</span>}
              </label>
            </div>
          ))}
        </fieldset>

        {plan.length > 0 && (
          <>
            <h4>What training will do</h4>
            <ol class="plan" data-testid="plan">
              {plan.map((p) => (
                <li key={p.title}>
                  <strong>{p.title}.</strong> {p.text}
                </li>
              ))}
            </ol>
            <p class="hint">
              This follows your choices: change the columns, the search time or the options below and it changes with
              them. Everything runs in this browser tab.
            </p>
          </>
        )}
      </div>
    </details>
  );
}
