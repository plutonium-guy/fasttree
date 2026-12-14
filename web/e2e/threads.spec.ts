// A page served with the isolation headers (vite preview here, the service worker on GitHub Pages)
// trains with the threaded engine; the result is still a normal model.
import { test } from '@playwright/test';
import { housingTrain } from './data';
import { TRAINING_TIMEOUT, byId, chooseTarget, expect, uploadCsv, waitForResults, watchPage } from './helpers';

test('trains with the threaded engine on a cross-origin-isolated page', async ({ page, baseURL }) => {
  const problems = watchPage(page, baseURL!);
  const wasm: string[] = [];
  page.on('request', (r) => {
    const name = r.url().split('/').pop() ?? '';
    if (/^fasttree.*\.wasm$/.test(name)) wasm.push(name);
  });
  await page.goto('./');
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(true);
  await uploadCsv(page, housingTrain(), 600);
  await chooseTarget(page, 'price', 'regression', 'quick');
  await byId(page, 'train-button').click();
  // Its threads share the cores with the other test workers, so finishing can take twice as long as alone.
  await waitForResults(page, 2 * TRAINING_TIMEOUT);
  expect(wasm.some((n) => n.startsWith('fasttree-mt'))).toBe(true);
  expect(problems, 'console errors, page errors or requests to other origins').toEqual([]);
});
