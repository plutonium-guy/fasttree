// What can be done to the data before training: what was found odd in it, columns made from others,
// and columns brought in from a second file.
import { useState } from 'preact/hooks';
import { MADE_WORDS, madeName, takesTwo, type Made, type MadeKind } from '../data/recipe';
import type { JoinSession } from '../filter/duck';
import { needsConversion, toCsvFile } from '../import/toCsv';
import type { Dispatch } from './App';
import { DATA_ACCEPT } from './open';
import type { AppState } from './state';
import { FilePicker } from './UploadStep';

const busyNow = (s: AppState): boolean => s.busy !== null || s.training !== null;

export function DataChecks({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  if (state.checks.length === 0) return null;
  const locked = busyNow(state);
  return (
    <section class="area" aria-labelledby="checks-title" data-testid="data-checks">
      <h3 id="checks-title">What is in this file</h3>
      <ul class="checks">
        {state.checks.map((c) => {
          const fix = c.fix;
          // Leaving a column out happens on the page: the check itself does not change.
          const out = fix?.action.do === 'leaveOut' && state.checked[fix.action.column] !== true;
          return (
            <li key={`${c.kind}:${c.text}`} data-kind={c.kind}>
              {c.text}{' '}
              {c.done || out ? (
                <em>{c.done ?? 'Left out'}.</em>
              ) : (
                fix && (
                  <button type="button" class="link-button" data-testid={`fix-${c.kind}`} disabled={locked} onClick={() => dispatch({ type: 'fixPressed', fix: fix.action })}>
                    {fix.label}
                  </button>
                )
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

const SIGNS: Record<'ratio' | 'difference' | 'sum' | 'product', string> = { ratio: 'divided by', difference: 'minus', sum: 'plus', product: 'times' };
const TEXTS: Record<'length' | 'words' | 'contains', string> = { length: 'its length', words: 'its number of words', contains: 'whether it mentions' };

/** One line: a column, what to do with it, and what with. */
export function MakeColumn({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const csv = state.csv;
  const own = csv ? csv.columns.filter((c) => c.derivedFrom === undefined && !c.made && csv.headers.includes(c.name)) : [];
  const numbers = own.filter((c) => c.canBeNumber);
  const texts = own.filter((c) => !c.canBeNumber && csv?.reading.dates[c.name] === undefined);
  const [a, setA] = useState('');
  const [kind, setKind] = useState<MadeKind>('ratio');
  const [b, setB] = useState('');
  const [word, setWord] = useState('');
  if (!csv || (numbers.length < 2 && texts.length === 0)) return null;
  const usable = [...(numbers.length >= 2 ? numbers : []), ...texts];
  const first = usable.find((c) => c.name === a) ?? usable[0]!;
  const isNumber = first.canBeNumber;
  const kinds: MadeKind[] = isNumber ? ['ratio', 'difference', 'sum', 'product'] : ['length', 'words', 'contains'];
  const how = kinds.includes(kind) ? kind : kinds[0]!;
  const seconds = numbers.filter((c) => c.name !== first.name);
  const second = seconds.find((c) => c.name === b) ?? seconds[0];
  const name = madeName({ kind: how, a: first.name, ...(second ? { b: second.name } : {}), text: word.trim() });
  const taken = csv.headers.includes(name);
  const ready = !busyNow(state) && !taken && (how !== 'contains' || word.trim() !== '');
  const made: Made = takesTwo(how) ? { name, kind: how, a: first.name, b: second?.name ?? '' } : how === 'contains' ? { name, kind: how, a: first.name, text: word.trim() } : { name, kind: how, a: first.name };
  const mine = state.recipe.made;
  return (
    <div class="tool" data-testid="make">
      <span class="tool-name">New column</span>
      <select aria-label="Column to start from" data-testid="make-a" value={first.name} onChange={(e) => setA(e.currentTarget.value)}>
        {usable.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
      </select>
      <select aria-label="What to do with it" title={MADE_WORDS[how]} data-testid="make-kind" value={how} onChange={(e) => setKind(e.currentTarget.value as MadeKind)}>
        {kinds.map((k) => <option key={k} value={k}>{takesTwo(k) ? SIGNS[k] : TEXTS[k as keyof typeof TEXTS]}</option>)}
      </select>
      {takesTwo(how) && (
        <select aria-label="Second column" data-testid="make-b" value={second?.name ?? ''} onChange={(e) => setB(e.currentTarget.value)}>
          {seconds.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
        </select>
      )}
      {how === 'contains' && <input type="text" aria-label="The word to look for" placeholder="a word" data-testid="make-word" value={word} onInput={(e) => setWord(e.currentTarget.value)} />}
      <button type="button" class="small" data-testid="make-add" disabled={!ready} title={taken ? 'This column is there already' : `Adds “${name}”`} onClick={() => dispatch({ type: 'recipeChanged', recipe: { ...state.recipe, made: [...mine, made] } })}>
        Add it
      </button>
      {mine.map((m) => (
        <span class="tag" key={m.name}>
          {m.name}
          <button type="button" class="tag-x" aria-label={`Take “${m.name}” away`} disabled={busyNow(state)} onClick={() => dispatch({ type: 'recipeChanged', recipe: { ...state.recipe, made: mine.filter((x) => x.name !== m.name) } })}>
            ×
          </button>
        </span>
      ))}
    </div>
  );
}

type Second = { status: 'idle' } | { status: 'loading' } | { status: 'failed'; message: string } | { status: 'ready'; name: string; session: JoinSession };

/** Adds the columns of a second file to the rows of this one, matched by a column both have. */
export function JoinFile({ state, dispatch }: { state: AppState; dispatch: Dispatch }) {
  const [second, setSecond] = useState<Second>({ status: 'idle' });
  const [pair, setPair] = useState<{ base: string; other: string } | null>(null);
  const [look, setLook] = useState<{ matched: number; total: number; several: boolean } | null>(null);
  const source = state.source;
  if (!source) return null;
  const fail = (e: unknown) => setSecond({ status: 'failed', message: e instanceof Error ? e.message : 'The files could not be joined.' });

  async function match(session: JoinSession, p: { base: string; other: string }) {
    setPair(p);
    setLook(null);
    try {
      setLook(await session.look(p.base, p.other));
    } catch (e) {
      fail(e);
    }
  }
  async function choose(file: File) {
    setSecond({ status: 'loading' });
    setLook(null);
    try {
      const csv = needsConversion(file) ? await toCsvFile(file) : file;
      const session = await (await import('../filter/duck')).openJoin(source!, csv);
      setSecond({ status: 'ready', name: file.name, session });
      await match(session, session.suggested ?? { base: session.base[0]!, other: session.other[0]! });
    } catch (e) {
      fail(e);
    }
  }
  async function join(session: JoinSession, p: { base: string; other: string }) {
    try {
      const bytes = await session.join(p.base, p.other);
      setSecond({ status: 'idle' });
      dispatch({ type: 'csvChosen', file: new File([bytes as BlobPart], source!.name, { type: 'text/csv' }) });
    } catch (e) {
      fail(e);
    }
  }

  return (
    <div class="tool" data-testid="join">
      <span class="tool-name">Second file</span>
      <FilePicker id="join-input" testId="join-input" accept={DATA_ACCEPT} disabled={busyNow(state) || second.status === 'loading'} class="button small" onFile={(f) => void choose(f)}>
        {second.status === 'ready' ? second.name : 'Add columns from another file'}
      </FilePicker>
      {second.status === 'loading' && <span class="hint" role="status">Reading it…</span>}
      {second.status === 'failed' && <span class="warning">{second.message}</span>}
      {second.status === 'ready' && pair && (
        <>
          <span>where</span>
          <select aria-label="Column of this file" data-testid="join-base" value={pair.base} onChange={(e) => void match(second.session, { ...pair, base: e.currentTarget.value })}>
            {second.session.base.map((h) => <option key={h} value={h}>{h}</option>)}
          </select>
          <span>is the same as its</span>
          <select aria-label="Column of the second file" data-testid="join-other" value={pair.other} onChange={(e) => void match(second.session, { ...pair, other: e.currentTarget.value })}>
            {second.session.other.map((h) => <option key={h} value={h}>{h}</option>)}
          </select>
          <button type="button" class="small" data-testid="join-apply" disabled={busyNow(state) || !look || look.matched === 0} onClick={() => void join(second.session, pair)}>
            Add its columns
          </button>
          <span class="hint" data-testid="join-look" aria-live="polite">
            {!look ? 'Matching…' : `${look.matched.toLocaleString('en-US')} of ${look.total.toLocaleString('en-US')} rows find a match${look.several ? ', some several: numbers are then averaged and counted' : ''}.`}
          </span>
        </>
      )}
    </div>
  );
}
