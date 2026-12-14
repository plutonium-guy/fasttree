// The answer of a model that forecasts a direction or the size of a move, in words.
import type { ForecastView } from '../model/predict';
import { plainNumber } from './state';

const MOST = 12;

export function Outlook({ view }: { view: ForecastView }) {
  const o = view.outlook;
  if (!o) return null;
  return (
    <div data-testid="outlook">
      <ul class="outlook">
        {o.answers.slice(0, MOST).map((a) => (
          <li key={a.name ?? ''}>
            {a.name !== null && <strong class="outlook-name">{a.name}</strong>}
            {o.what === 'direction' && a.chance !== null ? (
              <>
                <p class="one-answer">
                  On <span class="nowrap">{a.when}</span>, “{view.target}” will more likely be{' '}
                  <strong class={`direction ${a.chance >= 0.5 ? 'is-up' : 'is-down'}`}>
                    <span aria-hidden="true">{a.chance >= 0.5 ? '▲' : '▼'} </span>
                    {a.chance >= 0.5 ? 'higher' : 'not higher'}
                  </strong>{' '}
                  than on <span class="nowrap">{a.now}</span>, when it was {plainNumber(a.level)}.
                </p>
                <div class="chance-bar" role="img" aria-label={`Chance of higher: ${Math.round(a.chance * 100)}%, of the same or lower: ${100 - Math.round(a.chance * 100)}%`}>
                  <span class="chance-up" style={{ width: `${(a.chance * 100).toFixed(1)}%` }} />
                  <span class="chance-down" />
                </div>
                <p class="chance-ends" aria-hidden="true">
                  <span class="is-up">▲ higher {Math.round(a.chance * 100)}%</span>
                  <span class="is-down">the same or lower {100 - Math.round(a.chance * 100)}% ▼</span>
                </p>
                {Math.abs(a.chance - 0.5) < 0.05 && <p class="hint">That is close to a coin toss.</p>}
              </>
            ) : (
              <p class="one-answer">
                Between <span class="nowrap">{a.now}</span> and <span class="nowrap">{a.when}</span>, “{view.target}” will likely move by about{' '}
                <strong>{plainNumber(a.size ?? 0)}{o.percent ? '%' : ''}</strong>, up or down, from its last value of {plainNumber(a.level)}
                {o.percent && a.size !== null ? ` (that is about ${plainNumber(Math.abs(a.level * a.size) / 100)})` : ''}.
              </p>
            )}
          </li>
        ))}
      </ul>
      {o.answers.length > MOST && <p class="hint">The first {MOST} of {o.answers.length} histories. The file to download has them all.</p>}
    </div>
  );
}
