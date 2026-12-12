// The model opened up: its real trees, drawn from the model's own text, with the way one row takes
// from the top to its answer.
import { useLayoutEffect, useMemo, useRef, useState } from 'preact/hooks';
import { labelNames } from '../model/labels';
import { encodeOne } from '../model/predict';
import { depthOf, goesLeft, isLeaf, treesOf, type Split, type Tree, type TreeNode } from '../model/trees';
import type { Schema } from '../data/encode';
import { formatNumber, plainNumber, type AppState } from './state';

/** Splits drawn below each other at once; further ones open with a click. */
const LEVELS = 4;
const BOX = { w: 148, h: 42, gap: 12, down: 84 };

interface Drawn { node: TreeNode; path: string; x: number; y: number; on: boolean; more: boolean; kids: [Drawn, Drawn] | null }

/** Places the nodes: leaves side by side, every split above the middle of its two. */
function lay(node: TreeNode, path: string, row: Float32Array | null, level: number, next: { x: number }, on: boolean): Drawn {
  const y = level * BOX.down;
  if (isLeaf(node) || level === LEVELS) {
    const x = next.x;
    next.x += BOX.w + BOX.gap;
    return { node, path, x, y, on, more: !isLeaf(node), kids: null };
  }
  const left = row ? goesLeft(node, row[node.feature] ?? NaN) : false;
  const a = lay(node.left, `${path}L`, row, level + 1, next, on && left);
  const b = lay(node.right, `${path}R`, row, level + 1, next, on && !left);
  return { node, path, x: (a.x + b.x) / 2, y, on, more: false, kids: [a, b] };
}
const flat = (d: Drawn): Drawn[] => (d.kids ? [d, ...flat(d.kids[0]), ...flat(d.kids[1])] : [d]);

const short = (s: string, n: number): string => (s.length > n ? `${s.slice(0, n - 1)}…` : s);

/** The question a split asks, in full. "Yes" goes left. */
function question(s: Split, schema: Schema): string {
  const f = schema.features[s.feature];
  const name = f?.name ?? `column ${s.feature + 1}`;
  if (s.codes) {
    const names = s.codes.map((c) => f?.categories?.[c] ?? `#${c}`);
    return `${name} is ${names.join(' or ') || 'none of them'}`;
  }
  return `${name} ${s.op === '<' ? 'below' : 'at most'} ${formatNumber(s.at!)}`;
}

function nodeAt(root: TreeNode, path: string): TreeNode {
  let n = root;
  for (const c of path) if (!isLeaf(n)) n = c === 'L' ? n.left : n.right;
  return n;
}

export function TreeView({ state }: { state: AppState }) {
  const m = state.models[0];
  const schema = m?.schema;
  const [second, setSecond] = useState(false);
  const [part, setPart] = useState(0);
  const [at, setAt] = useState(0);
  const [from, setFrom] = useState('');
  const other = second && m?.blend ? m.blend : null;
  const engine = other ? other.engine : m?.engine;
  const text = other ? other.nativeModel : m?.nativeModel;
  const steps = schema?.forecast?.steps;
  const parts = schema?.task === 'multilabel' ? labelNames(schema) : steps?.map((s) => `${s.horizon} ahead`) ?? null;
  const trees = useMemo((): Tree[] => {
    if (!engine || text === undefined) return [];
    try {
      return treesOf(engine, text, parts ? Math.min(part, parts.length - 1) : null);
    } catch {
      return [];
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engine, text, part, parts === null]);
  const typed = state.useLoaded || schema?.forecast ? undefined : state.one.values;
  const row = useMemo(() => {
    if (!schema || schema.forecast) return null;
    return encodeOne(schema, typed ?? Object.fromEntries(schema.features.map((f) => [f.name, f.typical ?? ''])));
  }, [schema, typed]);
  // A wide tree opens with its first question in view.
  const scroll = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const box = scroll.current;
    const top = box?.querySelector<SVGGElement>('.tree-node');
    if (!box || !top) return;
    const b = box.getBoundingClientRect();
    const t = top.getBoundingClientRect();
    box.scrollLeft += t.left + t.width / 2 - (b.left + b.width / 2);
  }, [trees, at, from, state.tab]); // a hidden tab has no width to measure
  if (!m || !schema || trees.length === 0) return null;

  const i = Math.min(at, trees.length - 1);
  const tree = trees[i]!;
  const start = nodeAt(tree.root, from);
  const drawn = lay(start, from, row, 0, { x: 0 }, row !== null && onWay(tree.root, from, row));
  const nodes = flat(drawn);
  const width = Math.max(...nodes.map((n) => n.x)) + BOX.w;
  const height = Math.max(...nodes.map((n) => n.y)) + BOX.h;
  const labels = schema.task === 'multiclass' ? labelNames(schema) : null;
  // What this one tree adds for the row, and the trees before it.
  const say = (d: Drawn): string => (isLeaf(d.node) ? `adds ${d.node.leaf > 0 ? '+' : ''}${plainNumber(d.node.leaf)}` : question(d.node, schema));
  const go = (n: number) => {
    setAt(Math.max(0, Math.min(trees.length - 1, n)));
    setFrom('');
  };
  const about = labels ? ` It speaks for “${labels[tree.group] ?? tree.group}”.` : '';

  return (
    <section class="part" data-testid="trees">
      <h3>Look inside the model</h3>
      <p class="hint">
        The model is {trees.length.toLocaleString('en-US')} small trees like this one, read from the model itself. A row starts at the top, answers each
        question (yes goes left), and ends at a number; the numbers of all trees are added up{schema.task === 'regression' ? ' to the answer' : ' and turned into a chance'}.{about}
        {row && ' The yellow way is the row typed under Predict.'}
      </p>
      <div class="field-row">
        {m.blend && (
          <select aria-label="Which library’s trees" value={second ? 'b' : 'a'} onChange={(e) => { setSecond(e.currentTarget.value === 'b'); go(0); }}>
            <option value="a">{m.engine === 'xgboost' ? 'XGBoost' : 'LightGBM'}</option>
            <option value="b">{m.blend.engine === 'xgboost' ? 'XGBoost' : 'LightGBM'}</option>
          </select>
        )}
        {parts && parts.length > 1 && (
          <select aria-label="Which part of the model" value={String(part)} onChange={(e) => { setPart(Number(e.currentTarget.value)); go(0); }}>
            {parts.map((p, k) => <option key={p} value={String(k)}>{p}</option>)}
          </select>
        )}
        <button type="button" class="small" disabled={i === 0} onClick={() => go(i - 1)}>Before</button>
        <label for="tree-at">Tree {i + 1} of {trees.length}</label>
        <input id="tree-at" type="range" min={0} max={trees.length - 1} value={i} data-testid="tree-at" onInput={(e) => go(Number(e.currentTarget.value))} />
        <button type="button" class="small" disabled={i === trees.length - 1} onClick={() => go(i + 1)}>Next</button>
        {from !== '' && <button type="button" class="link-button" onClick={() => setFrom('')}>Back to the top</button>}
        <span class="hint">{depthOf(tree.root) === 1 ? '1 question' : `${depthOf(tree.root)} questions`} deep at most</span>
      </div>
      <div class="tree-scroll" ref={scroll} tabIndex={0} role="group" aria-label="The tree; scroll sideways to see all of it">
        <svg class="tree" width={width + 4} height={height + 4} viewBox={`-2 -2 ${width + 4} ${height + 4}`} data-testid="tree" role="img" aria-label={`Tree ${i + 1}: first it asks whether ${isLeaf(tree.root) ? 'nothing' : question(tree.root, schema)}.`}>
          {nodes.flatMap((d) => (d.kids ?? []).map((k, side) => {
            const [x1, y1, x2, y2] = [d.x + BOX.w / 2, d.y + BOX.h, k.x + BOX.w / 2, k.y];
            const mid = (y1 + y2) / 2;
            return (
              <g key={k.path}>
                <path class={`tree-link${k.on ? ' is-on' : ''}`} d={`M${x1} ${y1}V${mid}H${x2}V${y2}`} />
                <text class="check-tick" x={x2 + (side === 0 ? -4 : 4)} y={mid + 13} text-anchor={side === 0 ? 'end' : 'start'}>{side === 0 ? 'yes' : 'no'}</text>
              </g>
            );
          }))}
          {nodes.map((d) => {
            const full = say(d);
            const leaf = isLeaf(d.node);
            const rows = d.node.rows;
            return (
              <g key={d.path} class={`tree-node${leaf ? ' is-leaf' : ''}${d.on ? ' is-on' : ''}`} transform={`translate(${d.x} ${d.y})`}
                {...(d.more ? { role: 'button', tabIndex: 0, onClick: () => setFrom(d.path), onKeyDown: (e: KeyboardEvent) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setFrom(d.path); } } } : {})}>
                <title>{`${full}${rows !== undefined ? `\n${rows.toLocaleString('en-US')} rows came here` : ''}${d.more ? '\nClick to go further down' : ''}`}</title>
                <rect width={BOX.w} height={BOX.h} rx={leaf ? 21 : 6} />
                <text x={BOX.w / 2} y={d.more ? 17 : 26} text-anchor="middle">{short(full, 23)}</text>
                {d.more && <text class="tree-more" x={BOX.w / 2} y={33} text-anchor="middle">go further down</text>}
              </g>
            );
          })}
        </svg>
      </div>
    </section>
  );
}

/** Whether the row passes the place the drawing starts from. */
function onWay(root: TreeNode, path: string, row: Float32Array): boolean {
  let n = root;
  for (const c of path) {
    if (isLeaf(n)) return false;
    const left = goesLeft(n, row[n.feature] ?? NaN);
    if (left !== (c === 'L')) return false;
    n = left ? n.left : n.right;
  }
  return true;
}
