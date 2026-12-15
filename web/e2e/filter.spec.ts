// Rows are filtered with DuckDB, fetched only when the filter is opened, and the kept rows train a model.
import { housingNew, housingTrain, parseCsv } from './data';
import { byId, chooseTarget, expect, predict, test, uploadCsv, waitForResults } from './helpers';

test('the example data loads, and clicking a column name chooses what to predict', async ({ page }) => {
  await page.goto('./');
  await byId(page, 'sample-button').click();
  await expect(page.locator('.data-bar-text').getByText('500 rows, 6 columns')).toBeVisible();
  await expect(byId(page, 'preview').locator('tbody tr')).toHaveCount(100);
  await byId(page, 'preview').getByRole('button', { name: 'price' }).click();
  await expect(byId(page, 'target-select')).toHaveValue('price');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');
  await expect(byId(page, 'train-button')).toBeEnabled();
});

test('filtering keeps the matching rows, survives a change of mind, and the kept rows train a model', async ({ page }) => {
  const train = housingTrain();
  const data = parseCsv(train.buffer.toString('utf8'));
  const city = data.header.indexOf('city');
  const size = data.header.indexOf('size');
  const oslo = data.rows.filter((r) => r[city] === 'Oslo').length;
  const osloBig = data.rows.filter((r) => r[city] === 'Oslo' && Number(r[size]) > 100).length;
  const big = data.rows.filter((r) => Number(r[size]) > 100).length;
  expect(osloBig).toBeGreaterThan(20);

  const requests: string[] = [];
  page.on('request', (r) => requests.push(r.url()));
  await page.goto('./');
  await uploadCsv(page, train, 600);
  await chooseTarget(page, 'price', 'regression', 'quick');
  expect(requests.some((u) => u.includes('duckdb')), 'DuckDB is not fetched before the filter is touched').toBe(false);

  // One condition on a text column, whatever the capitals …
  await expect(byId(page, 'condition')).toHaveCount(1);
  await byId(page, 'condition-column').focus();
  await expect(byId(page, 'filter-count')).toBeVisible({ timeout: 60_000 });
  expect(requests.some((u) => u.includes('duckdb'))).toBe(true);
  await byId(page, 'condition-column').selectOption('city');
  await byId(page, 'condition-value').fill('oslo');
  await expect(byId(page, 'filter-count')).toHaveText(`Keeps ${oslo} of 600 rows.`);

  // … and a second one on a number column.
  await byId(page, 'condition-add').click();
  await byId(page, 'condition-column').nth(1).selectOption('size');
  await byId(page, 'condition-op').nth(1).selectOption('gt');
  await byId(page, 'condition-value').nth(1).fill('100');
  await expect(byId(page, 'filter-count')).toHaveText(`Keeps ${osloBig} of 600 rows.`);

  // The same filter written as SQL, then changed by hand.
  await byId(page, 'filter-sql-toggle').click();
  await expect(byId(page, 'filter-count')).toHaveText(`Keeps ${osloBig} of 600 rows.`);
  await byId(page, 'filter-sql').fill('"size" > 100');
  await expect(byId(page, 'filter-count')).toHaveText(`Keeps ${big} of 600 rows.`);
  await byId(page, 'filter-sql').fill('"size" >');
  await expect(byId(page, 'filter-count')).toContainText('That condition could not be read');
  await expect(byId(page, 'filter-apply')).toBeDisabled();
  await byId(page, 'filter-sql').fill(`"city" = 'Nowhere'`);
  await expect(byId(page, 'filter-count')).toContainText('No rows match');
  await expect(byId(page, 'filter-apply')).toBeDisabled();
  await page.getByRole('button', { name: 'Back to the simple filter' }).click();
  await expect(byId(page, 'filter-count')).toHaveText(`Keeps ${osloBig} of 600 rows.`);

  // Using the rows keeps the choices already made.
  await byId(page, 'filter-apply').click();
  await expect(page.locator('.data-bar-text').getByText(`${osloBig} rows of 600, 5 columns`)).toBeVisible();
  await expect(byId(page, 'filter-applied')).toContainText('city is oslo and size is more than 100');
  await expect(byId(page, 'target-select')).toHaveValue('price');
  await expect(byId(page, 'effort-quick')).toBeChecked();
  for (const cell of await byId(page, 'preview').locator('tbody tr td:nth-child(5)').allTextContents()) expect(cell).toBe('Oslo');

  // Changing your mind brings every row back …
  await byId(page, 'filter-remove').click();
  await expect(page.locator('.data-bar-text').getByText('600 rows, 5 columns')).toBeVisible();
  await expect(byId(page, 'filter-applied')).toBeHidden();
  await expect(byId(page, 'target-select')).toHaveValue('price');

  // … and a filter can be put on again, and trained on.
  await byId(page, 'condition-column').selectOption('size');
  await byId(page, 'condition-op').selectOption('gt');
  await byId(page, 'condition-value').fill('100');
  await expect(byId(page, 'filter-count')).toHaveText(`Keeps ${big} of 600 rows.`);
  await byId(page, 'filter-apply').click();
  await expect(page.locator('.data-bar-text').getByText(`${big} rows of 600, 5 columns`)).toBeVisible();
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');
  await byId(page, 'train-button').click();
  await waitForResults(page);

  // The rows it got most wrong are named by their row in the whole file, not in the filtered copy.
  const worst = byId(page, 'surprises-table').locator('tbody tr');
  await expect(worst.first()).toBeVisible();
  const price = data.header.indexOf('price');
  for (const tr of await worst.all()) {
    const row = Number(await tr.locator('th').innerText());
    const inFile = data.rows[row - 2]!;
    expect(Number(inFile[size])).toBeGreaterThan(100);
    await expect(tr.locator('td').first()).toHaveText(inFile[price]!);
  }

  const out = parseCsv(await predict(page, housingNew(), 50));
  expect(out.header.slice(-3)).toEqual(['prediction', 'likely from', 'likely to']);
  expect(out.rows).toHaveLength(50);
});
