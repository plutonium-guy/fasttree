#!/usr/bin/env node
// Usage: node scripts/profile-compare.mjs <current.json> [baseline.json]
// Compares every numeric leaf (ms) of the profile JSON, keyed by its path (engine.stage...).
//
// Why ratios: CI runners are slower than a laptop and vary run to run, so absolute limits would give
// false failures. We estimate how much slower this machine is as the median of current/baseline over
// all stages >= MIN_MS, then fail only a stage that is > TOL x baseline x that speed factor, i.e. one
// that got slower relative to the others. A uniform slowdown beyond MAX_SPEED (4x) also fails, since
// the median would otherwise hide it. Stages under MIN_MS in the baseline are ignored as noise.
// The checked-in baseline was recorded on a dev Mac; refresh it from a CI run when convenient.
// Refresh the baseline from CI-class hardware with `npm run profile:baseline` (see package.json).
import { readFileSync } from 'node:fs'

const TOL = 1.5, MIN_MS = 20, MAX_SPEED = 4
const [curPath, basePath = new URL('./profile-baseline.json', import.meta.url).pathname] = process.argv.slice(2)
if (!curPath) { console.error('usage: profile-compare.mjs current.json [baseline.json]'); process.exit(2) }

function flat(o, p = '', out = {}) {
  for (const [k, v] of Object.entries(o)) {
    const key = p ? `${p}.${k}` : k
    if (typeof v === 'number') out[key] = v
    else if (v && typeof v === 'object') flat(v, key, out)
  }
  return out
}
const cur = flat(JSON.parse(readFileSync(curPath, 'utf8')))
const base = flat(JSON.parse(readFileSync(basePath, 'utf8')))
const keys = Object.keys(base).filter((k) => base[k] >= MIN_MS && k in cur)
if (!keys.length) { console.error('no comparable stages (>= 20 ms) in baseline'); process.exit(2) }

const ratios = keys.map((k) => cur[k] / base[k]).sort((a, b) => a - b)
const speed = ratios[Math.floor(ratios.length / 2)]
console.log(`machine speed factor vs baseline: ${speed.toFixed(2)}x over ${keys.length} stages`)
let bad = 0
for (const k of keys) {
  const r = cur[k] / base[k], rel = r / speed
  const fail = rel > TOL
  if (fail) bad++
  console.log(`${fail ? 'FAIL' : 'ok  '} ${k}: ${base[k].toFixed(0)} -> ${cur[k].toFixed(0)} ms (${r.toFixed(2)}x, ${rel.toFixed(2)}x relative)`)
}
if (speed > MAX_SPEED) { console.log(`FAIL overall slowdown ${speed.toFixed(2)}x > ${MAX_SPEED}x`); bad++ }
for (const k of Object.keys(base)) if (base[k] >= MIN_MS && !(k in cur)) console.log(`note: ${k} missing from current run`)
process.exit(bad ? 1 : 0)
