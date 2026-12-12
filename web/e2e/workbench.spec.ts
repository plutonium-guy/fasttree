// The page as a workbench: steps and columns at the left, the rows in a grid, the model at the right.
import { csvFile } from './data';
import { byId, expect, openOptions, test, uploadCsv, waitForResults } from './helpers';

test('the sidebar, the grid and the look follow the person, and the answers are shown in a grid', async ({ page }) => {
  await page.goto('./');
  const steps = page.locator('.steps [aria-current=step]');
  await expect(steps).toHaveText('Open your data');

  const data = csvFile('sorted.csv', ['Id', 'size', 'kind'], Array.from({ length: 150 }, (_, i) => [String(i + 1), String(Math.floor(i / 50) * 10 + (i % 7)), ['a', 'b', 'c'][Math.floor(i / 50)]!]));
  await uploadCsv(page, data, 150);
  await expect(steps).toHaveText('Choose what to predict');
  const grid = byId(page, 'preview');
  await expect(grid.locator('thead th[scope=col]')).toHaveText([/Id/, /size\s*number/, /kind\s*category/]);
  await expect(grid.locator('tbody tr')).toHaveCount(100);

  await grid.getByRole('button', { name: 'kind' }).click();
  await expect(steps).toHaveText('Train');
  await expect(grid.locator('th.is-target')).toContainText('predict this');
  // The row number would give the answer away in a sorted file: it starts unticked.
  const side = byId(page, 'side-columns');
  await expect(side.getByLabel('Learn from Id')).not.toBeChecked();
  await expect(side.getByLabel('Learn from size')).toBeChecked();

  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await byId(page, 'theme-toggle').click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  // The choices are kept a moment after the last change.
  await expect(byId(page, 'kept-note')).toBeVisible();
  await page.waitForTimeout(600);
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');

  await expect(byId(page, 'train-button')).toBeEnabled({ timeout: 30_000 });
  await openOptions(page);
  await byId(page, 'effort-quick').check();
  await page.keyboard.press('Control+Enter');
  await waitForResults(page);
  await expect(steps).toHaveText('Use the model');
  await expect(byId(page, 'side-models').locator('li').first()).toContainText('in use');

  await byId(page, 'predict-input').setInputFiles(data);
  const answers = byId(page, 'answers-grid');
  await expect(answers.locator('thead th.is-target').first()).toHaveText('prediction', { timeout: 30_000 });
  await expect(answers.locator('tbody tr')).toHaveCount(100);
});
