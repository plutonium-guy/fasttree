// What the page opens up: one-click suggestions, columns made and joined, settings by hand, live
// attempts, trees, what-if, earlier models, Python code, undo, and a phone's menu.
import { readFileSync } from 'node:fs';
import { unzipSync } from 'fflate';
import { csvFile } from './data';
import { TRAINING_TIMEOUT, byId, expect, openMenuOf, openTab, test, uploadCsv } from './helpers';

test('an example is trained by hand from a suggestion, looked into, changed, and gone back to', async ({ page }) => {
  await page.goto('./');
  await byId(page, 'sample-flowers').click();
  await byId(page, 'goal-class').click();
  await expect(byId(page, 'target-select')).toHaveValue('flower');
  await expect(byId(page, 'pipe-goal')).toContainText('flower, one of several');

  await byId(page, 'hand-on').check({ force: true });
  await byId(page, 'hand-depth').fill('0');
  await expect(byId(page, 'train-button')).toBeDisabled();
  await byId(page, 'hand-depth').fill('3');
  await byId(page, 'hand-rounds').fill('40');
  await byId(page, 'engines-xgboost').check({ force: true });
  await byId(page, 'train-button').click();
  await expect(byId(page, 'verdict')).toBeVisible({ timeout: TRAINING_TIMEOUT });
  await expect(byId(page, 'verdict').locator('h2')).toHaveText(/Good|Useful/);
  await expect(byId(page, 'range')).toContainText('expect right');
  await expect(byId(page, 'baselines').locator('li')).toHaveCount(3);

  await openTab(page, 'predict');
  await expect(byId(page, 'whatif-chart').locator('path.time-line')).toBeVisible();
  await openTab(page, 'details');
  await expect(byId(page, 'tree').locator('.tree-node.is-on')).not.toHaveCount(0);
  await expect(byId(page, 'leaderboard-row')).toHaveCount(1);

  await openMenuOf(byId(page, 'download-python'));
  const [d] = await Promise.all([page.waitForEvent('download'), byId(page, 'download-python').click()]);
  const files = unzipSync(readFileSync((await d.path())!));
  expect(Object.keys(files).sort()).toEqual(['model.fasttree.json', 'predict.py', 'requirements.txt']);

  // A second model, beside the first; then back to the first.
  await byId(page, 'revise-button').click();
  await byId(page, 'engines-lightgbm').check({ force: true });
  await byId(page, 'train-button').click();
  await expect(byId(page, 'side-models').locator('li')).toHaveCount(2, { timeout: TRAINING_TIMEOUT });
  await openTab(page, 'details');
  await expect(byId(page, 'runs-table').locator('tbody tr')).toHaveCount(2);
  await byId(page, 'run-use').click();
  await openTab(page, 'details');
  await expect(byId(page, 'leaderboard-row').first()).toContainText('XGBoost');
  await openTab(page, 'predict');
  await expect(byId(page, 'one-answer')).toBeVisible();

  // Starting over is asked about first, and can be taken back.
  await byId(page, 'start-over').click();
  await byId(page, 'start-over-ask-no').click();
  await expect(byId(page, 'verdict')).toBeVisible();
  await byId(page, 'start-over').click();
  await byId(page, 'start-over-ask-yes').click();
  await byId(page, 'undo-button').click();
  await expect(byId(page, 'verdict')).toBeVisible();
  await expect(byId(page, 'side-models').locator('li')).toHaveCount(2);
});

test('copies are removed, a column is made, a second file is joined, and undo works', async ({ page }) => {
  await page.goto('./');
  const rows = Array.from({ length: 80 }, (_, i) => [`c${i % 20}`, String(100 + i * 3), String(5 + (i % 7))]);
  await uploadCsv(page, csvFile('orders.csv', ['customer', 'amount', 'items'], [...rows, rows[0]!, rows[1]!]), 82);
  await byId(page, 'fix-duplicates').click();
  await expect(page.locator('.data-bar-text').getByText('80 rows, 3 columns')).toBeVisible();
  await byId(page, 'undo-button').click();
  await expect(page.locator('.data-bar-text').getByText('82 rows, 3 columns')).toBeVisible();

  await byId(page, 'make-a').selectOption('amount');
  await byId(page, 'make-b').selectOption('items');
  await byId(page, 'make-add').click();
  await expect(byId(page, 'preview').locator('thead')).toContainText('amount / items');
  await expect(byId(page, 'preview').locator('tbody tr').first()).toContainText('20');

  // Customers: once each, so their columns are simply added.
  const customers = csvFile('customers.csv', ['customer', 'age', 'city'], Array.from({ length: 19 }, (_, i) => [`C${i}`, String(20 + i), i % 2 ? 'Oslo' : 'Rome']));
  await byId(page, 'join-input').setInputFiles(customers);
  await expect(byId(page, 'join-look')).toContainText('of 82 rows find a match', { timeout: 60_000 });
  await expect(byId(page, 'join-base')).toHaveValue('customer');
  await byId(page, 'join-apply').click();
  await expect(page.locator('.data-bar-text').getByText('82 rows, 5 columns')).toBeVisible();
  await expect(byId(page, 'preview').locator('tbody tr').nth(1)).toContainText('Oslo');

  // Payments: several per customer, so numbers are added up and averaged.
  const payments = csvFile('payments.csv', ['customer', 'paid'], Array.from({ length: 40 }, (_, i) => [`c${i % 20}`, `"${i},5"`]));
  await byId(page, 'join-input').setInputFiles(payments);
  await expect(byId(page, 'join-look')).toContainText('some several', { timeout: 60_000 });
  await byId(page, 'join-apply').click();
  await expect(page.locator('.data-bar-text').getByText('82 rows, 8 columns')).toBeVisible();
  await expect(byId(page, 'preview').locator('thead')).toContainText('paid (average)');
  // c0 paid 0.5 and 20.5.
  await expect(byId(page, 'preview').locator('tbody tr').first()).toContainText('10.5');
});

test('panels are resized and hidden, and on a phone the columns are behind a button', async ({ page }) => {
  await page.goto('./');
  await byId(page, 'sample-button').click();
  await expect(page.locator('.data-bar-text').getByText('500 rows')).toBeVisible();
  const side = page.locator('#sidebar');
  const before = (await side.boundingBox())!.width;
  await byId(page, 'handle-left').focus();
  await page.keyboard.press('ArrowRight');
  await expect.poll(async () => (await side.boundingBox())!.width).toBe(before + 16);
  const at = (await byId(page, 'handle-right').boundingBox())!;
  const panel = page.locator('.model-panel');
  const wide = (await panel.boundingBox())!.width;
  await page.mouse.move(at.x + 4, 400);
  await page.mouse.down();
  await page.mouse.move(at.x - 56, 400, { steps: 4 });
  await page.mouse.up();
  await expect.poll(async () => (await panel.boundingBox())!.width).toBeGreaterThan(wide + 40);
  await byId(page, 'menu-button').click();
  await expect(side).toBeHidden();
  await page.setViewportSize({ width: 390, height: 800 });
  await expect(side).toBeHidden();
  await byId(page, 'menu-button').click();
  await expect(byId(page, 'side-columns')).toBeVisible();
  await expect(page.locator('.steps')).toBeVisible();
  // Nothing pushes the page wider than the phone.
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
