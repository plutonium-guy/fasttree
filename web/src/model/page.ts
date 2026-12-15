// A model as one self-contained web page: a form for one row and the answer. The trees of the model
// are written into the page and followed by a few lines of script, so no engine (about 6 MB) is
// needed, nothing is loaded from anywhere, and the row never leaves the computer.
import type { EngineName } from '../types';
import { modelFileName, type ModelFile } from './modelFile';
import runtime from './page.js.txt?raw';
import { isLeaf, treesOf, type Tree, type TreeNode } from './trees';

interface FlatTree { f: number[]; t: number[]; l: number[]; r: number[]; m: number[]; c: (number[] | null)[]; g: number }
interface Part { op: 0 | 1; link: 'identity' | 'sigmoid' | 'softmax'; base: number[]; trees: FlatTree[] }
export interface PageModel {
  task: 'regression' | 'binary' | 'multiclass';
  labels: string[];
  threshold: number;
  target: string;
  features: { name: string; kind: 'numeric' | 'categorical'; categories: string[]; typical: string }[];
  parts: Part[];
  shares: number[] | null;
  /** Seed averaging: a weight per part, added up as weight x answer. Absent or null for a blend. */
  average?: number[] | null;
  calibration: unknown;
  /** A number: its likely range, answer ± max(plus, times × |answer|), never below `floor`. */
  likely?: { plus: number; times: number; floor: number | null; cover: number };
}

/** Why a model cannot be given as a page, or null when it can. */
export function pageProblem(m: ModelFile): string | null {
  const s = m.schema;
  if (s.task !== 'regression' && s.task !== 'binary' && s.task !== 'multiclass') return 'Models with several labels are not supported yet.';
  if (s.forecast) return 'Forecasts need the history, which a one-row form cannot take.';
  if ((s.made?.length ?? 0) > 0) return 'This model uses columns worked out from others.';
  const dates = Object.keys(s.reading?.dates ?? {});
  if (s.features.some((f) => dates.some((d) => f.name.startsWith(`${d} (`)))) return 'This model uses parts of a date.';
  if ((s.reading?.decimalComma ?? []).some((c) => s.features.some((f) => f.name === c))) return 'This model reads numbers written with a decimal comma.';
  return null;
}

function flatten(tree: Tree): FlatTree {
  const out: FlatTree = { f: [], t: [], l: [], r: [], m: [], c: [], g: tree.group };
  const add = (n: TreeNode): number => {
    const i = out.f.length;
    out.f.push(-1); out.t.push(0); out.l.push(-1); out.r.push(-1); out.m.push(0); out.c.push(null);
    if (isLeaf(n)) {
      out.t[i] = n.leaf;
      return i;
    }
    out.f[i] = n.feature;
    out.t[i] = n.at ?? 0;
    out.m[i] = n.missingLeft ? 1 : 0;
    out.c[i] = n.codes ?? null;
    out.l[i] = add(n.left);
    out.r[i] = add(n.right);
    return i;
  };
  add(tree.root);
  return out;
}

const logit = (p: number): number => Math.log(p / (1 - p));

function partOf(engine: EngineName, text: string, task: PageModel['task'], classes: number): Part {
  const trees = treesOf(engine, text).map(flatten);
  const link = task === 'binary' ? 'sigmoid' : task === 'multiclass' ? 'softmax' : 'identity';
  const outputs = task === 'multiclass' ? classes : 1;
  let base = new Array<number>(outputs).fill(0);
  if (engine === 'xgboost') {
    const raw = (JSON.parse(text) as { learner: { learner_model_param: { base_score: string } } }).learner.learner_model_param.base_score;
    const nums = raw.replace(/[[\]]/g, '').split(',').map(Number);
    // The chance is stored for two answers; the other tasks keep the starting score itself.
    base = task === 'binary' ? [logit(nums[0]!)] : task === 'multiclass' ? nums : [nums[0]!];
  }
  return { op: engine === 'xgboost' ? 0 : 1, link, base, trees };
}

export function pageModel(m: ModelFile): PageModel {
  const s = m.schema;
  if (s.task !== 'regression' && s.task !== 'binary' && s.task !== 'multiclass') throw new Error('not supported');
  const classes = s.classLabels.length;
  const own = (e: EngineName, text: string) => partOf(e, text, s.task as PageModel['task'], classes);
  const parts = m.members ? m.members.map((x) => own(x.engine, x.text)) : [own(m.engine, m.nativeModel)];
  if (m.blend) parts.push(own(m.blend.engine, m.blend.nativeModel));
  return {
    task: s.task,
    labels: s.classLabels,
    threshold: s.threshold ?? 0.5,
    target: s.target,
    features: s.features.map((f) => ({ name: f.name, kind: f.kind, categories: f.categories ?? [], typical: f.typical ?? '' })),
    parts,
    shares: m.blend ? (m.blend.weights && m.blend.weights.length > 0 ? m.blend.weights : [m.blend.weight]) : null,
    ...(m.members ? { average: m.members.map((x) => x.weight) } : {}),
    calibration: (s.task === 'binary' ? s.calibration : s.calibrations) ?? null,
    ...(s.task === 'regression' && s.likely ? { likely: { plus: s.likely.plus, times: s.likely.times, floor: s.likely.floor ?? null, cover: s.likely.cover } } : {}),
  };
}

/** The script that answers: the same text the tests run. */
export const runtimeSource = runtime;

const esc = (t: string): string => t.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

export function modelPage(m: ModelFile): string {
  const pm = pageModel(m);
  // Written as JSON inside a script: "<" is escaped so no text can close the script early.
  const json = JSON.stringify(pm).replace(/</g, '\\u003c');
  const rows = pm.features
    .map((f, i) => {
      const id = `f${i}`;
      const input =
        f.kind === 'categorical'
          ? `<select id="${id}"><option value="">(leave empty)</option>${f.categories.map((c) => `<option>${esc(c)}</option>`).join('')}</select>`
          : `<input id="${id}" type="text" inputmode="decimal" placeholder="${esc(f.typical)}">`;
      return `<label for="${id}">${esc(f.name)}</label>${input}`;
    })
    .join('\n');
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Predict ${esc(pm.target)}</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:34rem;margin:2rem auto;padding:0 1rem;color:#1b1b1f}
form{display:grid;grid-template-columns:1fr 1fr;gap:.5rem 1rem;align-items:center}
input,select,button{font:inherit;padding:.4rem .5rem}
button{grid-column:1/-1;cursor:pointer}
#answer{margin-top:1.5rem;font-size:1.25rem}
.hint{color:#555;font-size:.9rem}
</style></head><body>
<h1>Predict ${esc(pm.target)}</h1>
<p class="hint">Fill in what you know about one row. A box left empty counts as unknown. Made with fasttree; everything happens on this page and nothing is sent anywhere.</p>
<form id="form">
${rows}
<button type="submit">Get the answer</button>
</form>
<p id="answer" aria-live="polite"></p>
${pm.likely ? `<p class="hint">The likely range is how far off the model was on rows it had not learned from: ${Math.round(pm.likely.cover * 10)} in 10 true answers landed inside it.</p>` : ''}
<script id="model" type="application/json">${json}</script>
<script>
${runtime}
var model = JSON.parse(document.getElementById('model').textContent);
document.getElementById('form').addEventListener('submit', function (ev) {
  ev.preventDefault();
  var values = {};
  model.features.forEach(function (f, i) { values[f.name] = document.getElementById('f' + i).value; });
  var a = answerRow(model, values), out = document.getElementById('answer');
  var plain = function (v) { return v.toLocaleString('en-US', { maximumSignificantDigits: 4 }); };
  out.textContent = model.target + ': ' + a.prediction + (a.probability === null ? '' : ' (' + Math.round(a.probability * 100) + '% sure)') +
    (a.likely ? ' (likely ' + plain(a.likely[0]) + ' – ' + plain(a.likely[1]) + ')' : '');
});
</script>
</body></html>
`;
}

export const pageFileName = (m: ModelFile): string => modelFileName(m).replace(/\.fasttree\.json$/, '-page.html');
