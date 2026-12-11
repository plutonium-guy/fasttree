// The page links the licence notices of everything it ships, and the served copy matches the repository's NOTICE.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { expect, test } from './helpers';

const NOTICE = readFileSync(fileURLToPath(new URL('../../NOTICE', import.meta.url)), 'utf8');

test('the footer links the third-party notices, identical to NOTICE', async ({ page }) => {
  await page.goto('./');
  const link = page.getByRole('link', { name: 'Licences of the software included in this page' });
  const href = await link.getAttribute('href');
  const res = await page.request.get(new URL(href!, page.url()).href);
  expect(res.ok()).toBe(true);
  const served = await res.text();
  expect(served).toBe(NOTICE);
  for (const name of ['XGBoost 3.4.2', 'LightGBM 4.7.0', 'Eigen', 'fmt', 'fast_double_parser', 'nanoarrow', 'Emscripten', 'Preact', 'PapaParse', 'DuckDB', 'Apache Arrow', 'Atkinson Hyperlegible Next']) {
    expect(served).toContain(name);
  }
});
