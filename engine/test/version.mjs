// Loads the built WASM module and checks that each engine reports its pinned version.
// Run: node engine/test/version.mjs   (after `engine/build.sh wasm`)
import createModule from '../../web/src/engine/gen/fasttree.js';

const expected = [
  [0, 'XGBoost', '3.4.2'],
  [1, 'LightGBM', '4.7.0'],
];

const mod = await createModule();
let failed = false;
for (const [engine, name, want] of expected) {
  const ptr = mod._ft_engine_version(engine);
  const got = ptr ? mod.UTF8ToString(ptr) : null;
  if (got === want) {
    console.log(`ok   ${name} ${got}`);
  } else {
    console.error(`FAIL ${name}: expected "${want}", got ${JSON.stringify(got)}`);
    failed = true;
  }
}
process.exit(failed ? 1 : 0);
