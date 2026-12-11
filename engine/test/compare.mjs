// Compares the JSON lines printed by the native and WASM builds of ft_parity.
// Usage: node engine/test/compare.mjs <native.jsonl> <wasm.jsonl>
// Exits 0 and prints "parity ok: N cases" when the builds agree.
import { readFileSync } from 'node:fs';

const XGB_PRED_TOL = 1e-6;
const RELOAD_TOL = 1e-9;
const EXPECTED_OUTPUTS = { regression: 1, binary: 1, multiclass3: 3 };
const ENGINES = ['xgboost', 'lightgbm'];

const [nativePath, wasmPath] = process.argv.slice(2);
if (!nativePath || !wasmPath) {
  console.error('usage: node compare.mjs <native.jsonl> <wasm.jsonl>');
  process.exit(2);
}

const failures = [];
const fail = (msg) => failures.push(msg);

function load(path, side) {
  const cases = new Map();
  const errors = new Map();
  const lines = readFileSync(path, 'utf8').split('\n').filter((l) => l.trim() !== '');
  for (const [i, line] of lines.entries()) {
    let rec;
    try {
      rec = JSON.parse(line);
    } catch {
      fail(`${side}:${i + 1}: not JSON: ${line.slice(0, 120)}`);
      continue;
    }
    const key = `${rec.case}/${rec.engine}`;
    const into = rec.case === 'error' ? errors : cases;
    if (into.has(key)) fail(`${side}: duplicate ${key}`);
    into.set(key, rec);
  }
  return { cases, errors };
}

const native = load(nativePath, 'native');
const wasm = load(wasmPath, 'wasm');

// Exactly the expected cases on each side: 6 cases x 2 engines, plus one error line per engine.
const EXPECTED_CASES = Object.keys(EXPECTED_OUTPUTS)
  .flatMap((task) => [task, `${task}_cat`])
  .flatMap((c) => ENGINES.map((e) => `${c}/${e}`))
  .sort();
const EXPECTED_ERRORS = ENGINES.map((e) => `error/${e}`).sort();
for (const [side, { cases, errors }] of [['native', native], ['wasm', wasm]]) {
  const got = [...cases.keys()].sort();
  if (got.join() !== EXPECTED_CASES.join()) {
    fail(`${side}: case set is [${got}], expected [${EXPECTED_CASES}]`);
  }
  const gotErrors = [...errors.keys()].sort();
  if (gotErrors.join() !== EXPECTED_ERRORS.join()) {
    fail(`${side}: error lines are [${gotErrors}], expected [${EXPECTED_ERRORS}]`);
  }
}

// The error case must be present (one line per engine) on both sides.
for (const [side, { errors }] of [['native', native], ['wasm', wasm]]) {
  for (const engine of ENGINES) {
    const rec = errors.get(`error/${engine}`);
    if (!rec) fail(`${side}: error case missing for ${engine}`);
    else if (typeof rec.msg !== 'string' || rec.msg === '') fail(`${side}: error case ${engine} has empty msg`);
  }
}

const isFiniteNumber = (v) => typeof v === 'number' && Number.isFinite(v);

function checkSide(side, key, rec) {
  const task = rec.case.replace(/_cat$/, '');
  if (!(task in EXPECTED_OUTPUTS)) return fail(`${side} ${key}: unknown task`);
  if (!ENGINES.includes(rec.engine)) fail(`${side} ${key}: unknown engine`);
  if (!isFiniteNumber(rec.metric)) {
    fail(`${side} ${key}: metric not finite (${rec.metric})`);
  }
  if (!(typeof rec.reload_max_abs_diff === 'number' && rec.reload_max_abs_diff <= RELOAD_TOL)) {
    fail(`${side} ${key}: reload_max_abs_diff ${rec.reload_max_abs_diff} > ${RELOAD_TOL}`);
  }
  if (rec.num_outputs !== EXPECTED_OUTPUTS[task]) {
    fail(`${side} ${key}: num_outputs ${rec.num_outputs}, expected ${EXPECTED_OUTPUTS[task]}`);
  }
  // NaN/Infinity serialise as null, which would otherwise compare equal on both sides.
  for (const field of ['preds', 'importance']) {
    const arr = rec[field];
    if (!Array.isArray(arr) || arr.length === 0) fail(`${side} ${key}: no ${field}`);
    else {
      const i = arr.findIndex((v) => !isFiniteNumber(v));
      if (i >= 0) fail(`${side} ${key}: ${field}[${i}] is not a finite number (${arr[i]})`);
    }
  }
}

let xgbMaxDiff = 0;
let lgbIdentical = 0;
let compared = 0;
for (const [key, n] of native.cases) {
  const w = wasm.cases.get(key);
  if (!w) continue;
  compared++;
  checkSide('native', key, n);
  checkSide('wasm', key, w);
  if (!Array.isArray(n.preds) || !Array.isArray(w.preds)) continue;
  if (n.preds.length !== w.preds.length) {
    fail(`${key}: preds length ${n.preds.length} vs ${w.preds.length}`);
    continue;
  }
  if (n.engine === 'lightgbm') {
    if (n.model_fnv1a !== w.model_fnv1a) fail(`${key}: model_fnv1a ${n.model_fnv1a} vs ${w.model_fnv1a}`);
    const i = n.preds.findIndex((v, j) => v !== w.preds[j]);
    if (i >= 0) fail(`${key}: preds[${i}] ${n.preds[i]} vs ${w.preds[i]} (must be exactly equal)`);
    if (n.model_fnv1a === w.model_fnv1a && i < 0) lgbIdentical++;
  } else {
    for (let j = 0; j < n.preds.length; j++) {
      const diff = Math.abs(n.preds[j] - w.preds[j]);
      if (!(diff <= XGB_PRED_TOL)) {
        fail(`${key}: preds[${j}] ${n.preds[j]} vs ${w.preds[j]} differ by ${diff} > ${XGB_PRED_TOL}`);
        break;
      }
      xgbMaxDiff = Math.max(xgbMaxDiff, diff);
    }
  }
}
if (compared === 0) fail('no cases to compare');

if (failures.length) {
  for (const f of failures) console.error(`FAIL ${f}`);
  console.error(`parity FAILED: ${failures.length} problem(s)`);
  process.exit(1);
}
console.log(`xgboost max |pred native - pred wasm|: ${xgbMaxDiff}`);
console.log(`lightgbm cases with identical model hash and preds: ${lgbIdentical}`);
console.log(`parity ok: ${compared} cases`);
