// Reads the trees out of a trained model's own text, so the page can draw them and follow a row
// from the top to its answer. Nothing here predicts for real: the libraries do that.
import type { EngineName } from '../types';
import { modelList } from './open';

export interface Leaf { leaf: number; rows?: number }
export interface Split {
  /** Column number, in the model's feature order. */
  feature: number;
  /** Numbers: left when the value is below (`<`) or at most (`<=`) this. */
  at?: number;
  op?: '<' | '<=';
  /** Categories: left when the value is one of these codes. */
  codes?: number[];
  /** Where an empty cell goes. */
  missingLeft: boolean;
  left: TreeNode;
  right: TreeNode;
  rows?: number;
}
export type TreeNode = Leaf | Split;
export const isLeaf = (n: TreeNode): n is Leaf => 'leaf' in n;

export interface Tree { root: TreeNode; /** Several categories: which one this tree speaks for. */ group: number }

interface XgbTree {
  left_children: number[]; right_children: number[]; split_indices: number[]; split_conditions: number[]; default_left: (number | boolean)[];
  split_type?: number[]; categories?: number[]; categories_nodes?: number[]; categories_segments?: number[]; categories_sizes?: number[]; sum_hessian?: number[];
}

function xgbTrees(text: string): Tree[] {
  const raw = JSON.parse(text) as { learner: { gradient_booster: { model: { trees: XgbTree[]; tree_info: number[] } } } };
  const { trees, tree_info } = raw.learner.gradient_booster.model;
  return trees.map((t, i) => {
    const sets = new Map<number, number[]>();
    (t.categories_nodes ?? []).forEach((node, k) => {
      const from = t.categories_segments![k]!;
      sets.set(node, t.categories!.slice(from, from + t.categories_sizes![k]!));
    });
    const node = (n: number): TreeNode => {
      const l = t.left_children[n]!;
      if (l < 0) return { leaf: t.split_conditions[n]! };
      const base = { feature: t.split_indices[n]!, missingLeft: Boolean(t.default_left[n]) };
      const right = node(t.right_children[n]!);
      const left = node(l);
      const codes = sets.get(n);
      // The categories listed go right in XGBoost; here the listed ones are those that go left, or the test is turned round.
      if (codes) return { ...base, codes, missingLeft: !base.missingLeft, left: right, right: left };
      // Written in short decimals, compared as 32-bit numbers.
      return { ...base, at: Math.fround(t.split_conditions[n]!), op: '<' as const, left, right };
    };
    return { root: node(0), group: tree_info[i] ?? 0 };
  });
}

function lgbTrees(text: string): Tree[] {
  const perRound = Number(/^num_tree_per_iteration=(\d+)/m.exec(text)?.[1] ?? 1);
  const blocks = text.split(/^Tree=\d+$/m).slice(1);
  return blocks.map((block, i) => {
    const field = (name: string): string | undefined => new RegExp(`^${name}=(.*)$`, 'm').exec(block)?.[1];
    const nums = (name: string): number[] => (field(name) ?? '').trim().split(/\s+/).filter((x) => x !== '').map(Number);
    const leaf = nums('leaf_value');
    const leafCount = nums('leaf_count');
    const features = nums('split_feature');
    const at = nums('threshold');
    const type = nums('decision_type');
    const left = nums('left_child');
    const right = nums('right_child');
    const counts = nums('internal_count');
    const bounds = nums('cat_boundaries');
    const bits = nums('cat_threshold');
    const node = (n: number): TreeNode => {
      if (n < 0) return { leaf: leaf[~n] ?? 0, ...(leafCount[~n] !== undefined ? { rows: leafCount[~n]! } : {}) };
      const rest = { feature: features[n]!, left: node(left[n]!), right: node(right[n]!), ...(counts[n] !== undefined ? { rows: counts[n]! } : {}) };
      if ((type[n]! & 1) === 1) {
        const codes: number[] = [];
        const k = at[n]!;
        for (let w = bounds[k]!; w < bounds[k + 1]!; w++) {
          for (let b = 0; b < 32; b++) if (((bits[w]! >>> b) & 1) === 1) codes.push((w - bounds[k]!) * 32 + b);
        }
        return { ...rest, codes, missingLeft: false };
      }
      // Without missing values in training, an empty cell is read as 0.
      const asZero = ((type[n]! >> 2) & 3) !== 2;
      return { ...rest, at: at[n]!, op: '<=' as const, missingLeft: asZero ? 0 <= at[n]! : (type[n]! & 2) === 2 };
    };
    return { root: node(features.length === 0 ? -1 : 0), group: i % perRound };
  });
}

/** Every tree of one library's model. `list`: the text is a list of models, of which the `part`-th is read. */
export function treesOf(engine: EngineName, text: string, part: number | null = null): Tree[] {
  const own = part === null ? text : modelList(text, null)[part]!;
  return engine === 'xgboost' ? xgbTrees(own) : lgbTrees(own);
}

/** Whether a value goes left at a split. */
export function goesLeft(s: Split, v: number): boolean {
  if (Number.isNaN(v)) return s.missingLeft;
  if (s.codes) return s.codes.includes(v);
  return s.op === '<' ? Math.fround(v) < s.at! : Math.fround(v) <= s.at!;
}

/** The turns a row takes from the top: true is left. */
export function pathOf(root: TreeNode, x: ArrayLike<number>): boolean[] {
  const out: boolean[] = [];
  let n = root;
  while (!isLeaf(n)) {
    const left = goesLeft(n, x[n.feature] ?? NaN);
    out.push(left);
    n = left ? n.left : n.right;
  }
  return out;
}

export function leafAt(root: TreeNode, path: boolean[]): Leaf | null {
  let n = root;
  for (const left of path) {
    if (isLeaf(n)) break;
    n = left ? n.left : n.right;
  }
  return isLeaf(n) ? n : null;
}

/** How many splits lie on the longest way down. */
export const depthOf = (n: TreeNode): number => (isLeaf(n) ? 0 : 1 + Math.max(depthOf(n.left), depthOf(n.right)));
