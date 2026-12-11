// The latest rows set aside, a predicted file that holds the answers, example rows in the
// report, and a forecast of daily amounts with closed days and public holidays.
import { csvFile, parseCsv, type CsvFile } from './data';
import { byId, download, expect, openOptions, test, uploadCsv, waitForResults } from './helpers';

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}
const DAY = 86_400_000;
const iso = (start: number, i: number) => new Date(start + i * DAY).toISOString().slice(0, 10);
const shot = async (page: import('@playwright/test').Page, name: string) => {
  const dir = process.env.FASTTREE_SHOTS;
  if (!dir) return;
  await page.screenshot({ path: `${dir}/${name}.png`, fullPage: true });
  // The same on a phone, in the dark.
  const size = page.viewportSize()!;
  await page.setViewportSize({ width: 390, height: 800 });
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.screenshot({ path: `${dir}/${name}-phone.png`, fullPage: true });
  await page.emulateMedia({ colorScheme: 'light' });
  await page.setViewportSize(size);
};

/** Loans granted day after day over 400 days. */
function loans(name: string, n: number, seed: number): CsvFile {
  const rnd = lcg(seed);
  const start = Date.UTC(2022, 0, 3);
  const rows: string[][] = [];
  for (let i = 0; i < n; i++) {
    const income = 20 + rnd() * 80;
    const debt = rnd() * 50;
    const p = 1 / (1 + Math.exp(-(-1.2 - 0.06 * (income - 60) + 0.08 * (debt - 25))));
    rows.push([iso(start, Math.floor((i / n) * 400)), income.toFixed(1), debt.toFixed(1), ['north', 'south', 'east'][i % 3]!, rnd() < p ? 'yes' : 'no']);
  }
  return csvFile(name, ['granted', 'income', 'debt', 'region', 'default'], rows);
}

test('loans are checked on the latest ones, the report explains three rows, and a later file with answers is scored and compared by group', async ({ page }) => {
  await page.goto('./');
  await uploadCsv(page, loans('loans.csv', 3000, 1), 3000);
  await byId(page, 'target-select').selectOption('default');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'binary');
  await openOptions(page);
  await byId(page, 'effort-quick').check();
  await page.locator('.column-choice').filter({ has: page.locator('.column-name', { hasText: /^region$/ }) }).getByRole('checkbox').uncheck();
  await byId(page, 'test-by').selectOption('granted');
  await byId(page, 'how-toggle').click();
  await expect(byId(page, 'plan')).toContainText('the fifth with the latest dates in “granted” is set aside');
  await byId(page, 'train-button').click();
  await waitForResults(page);
  await expect(byId(page, 'checked-on')).toContainText('with the latest dates in “granted” (from 2022-11-19 on)');
  // The figures a reader looks for first, in one strip.
  await expect(byId(page, 'tile-right').locator('.tile-value')).toHaveText(/^\d+(\.\d)?%$/);
  await expect(byId(page, 'tile-rows').locator('.tile-value')).toHaveText(/^6\d\d$/);
  await expect(byId(page, 'tile-auc')).toBeVisible();
  await shot(page, 'dashboard');

  // A cut-off can now be set in tenths of a percent at the ends of the scale.
  const slider = byId(page, 'cutoff-slider');
  await slider.fill('0.3');
  await expect(slider).toHaveValue('0.3');
  await slider.fill('37');
  await expect(slider).toHaveValue('37');

  const report = await download(page, byId(page, 'report-button'));
  expect(report.text).toContain('with the latest dates in “granted” (from 2022-11-19 on), set aside before the search');
  expect(report.text).toContain('Three rows, and why it answered as it did');
  expect(report.text).toContain('The highest chance.');
  expect(report.text).toMatch(/(for|against) this answer/);
  expect(report.text).not.toMatch(/<script|https?:\/\//);

  // A later file that also has the answers: the model is scored on it, group by group.
  await byId(page, 'predict-input').setInputFiles(loans('later.csv', 900, 5));
  await expect(byId(page, 'file-check-summary')).toContainText(/On its 900 rows with an answer, it was right \d+(\.\d)?% of the time \(AUC 0\.\d+\)/, { timeout: 30_000 });
  await byId(page, 'file-groups-toggle').click();
  await byId(page, 'file-groups-column').selectOption('region');
  await expect(byId(page, 'file-groups-table').locator('tbody tr')).toHaveCount(3);
  await byId(page, 'file-check-toggle').click();
  await shot(page, 'file-check');
  const out = parseCsv((await download(page, byId(page, 'download-predictions'))).text);
  expect(out.rows).toHaveLength(900);
  // A file without answers shows no such check.
  await byId(page, 'predict-input').setInputFiles(csvFile('plain.csv', ['granted', 'income', 'debt'], [['2023-03-01', '30', '40'], ['2023-03-02', '80', '5']]));
  await expect(page.getByText('Predicted 2 rows.')).toBeVisible({ timeout: 30_000 });
  await expect(byId(page, 'file-check')).toHaveCount(0);
});

test('a forecast of daily sales counts closed days as zero and knows the public holidays', async ({ page }) => {
  const start = Date.UTC(2022, 0, 3);
  const rnd = lcg(41);
  // Closed on 4 July, Christmas and so on: the file has no row for those days.
  const closed = new Set(['2022-01-17', '2022-02-21', '2022-05-30', '2022-06-20', '2022-07-04', '2022-09-05', '2022-10-10', '2022-11-11', '2022-11-24', '2022-12-26',
    '2023-01-02', '2023-01-16', '2023-02-20', '2023-05-29', '2023-06-19', '2023-07-04', '2023-09-04', '2023-10-09', '2023-11-10', '2023-11-23', '2023-12-25',
    '2024-01-01', '2024-01-15', '2024-02-19', '2024-05-27', '2024-06-19', '2024-07-04']);
  const rows: string[][] = [];
  // The history ends on 1 July 2024: the 4th lies inside the next week.
  for (let i = 0; iso(start, i) <= '2024-07-01'; i++) {
    const noise = (rnd() - 0.5) * 8;
    if (closed.has(iso(start, i))) continue;
    rows.push([iso(start, i), (300 + 40 * Math.sin((2 * Math.PI * (i % 7)) / 7) + noise).toFixed(1)]);
  }
  await page.goto('./');
  await uploadCsv(page, csvFile('shop.csv', ['day', 'sales'], rows), rows.length);
  await byId(page, 'target-select').selectOption('sales');
  await byId(page, 'forecast-toggle').click();
  await byId(page, 'forecast-on').check();
  await byId(page, 'forecast-horizon').fill('7');
  await byId(page, 'forecast-fill').selectOption('zero');
  await byId(page, 'forecast-holidays').selectOption('US');
  await openOptions(page);
  await byId(page, 'effort-quick').check();
  await byId(page, 'how-toggle').click();
  await expect(byId(page, 'plan')).toContainText('a missing date counts as 0');
  await expect(byId(page, 'plan')).toContainText('the public holidays of United States');
  await byId(page, 'train-button').click();
  await waitForResults(page);
  await expect(byId(page, 'backtest-periods').locator('tbody tr')).toHaveCount(3);
  await expect(byId(page, 'backtest-steps').locator('tbody tr')).toHaveCount(7);
  await expect(page.getByText(/counted as 0/).first()).toBeVisible();
  await shot(page, 'forecast-tables');

  await byId(page, 'forecast-button').click();
  await expect(byId(page, 'forecast-status')).toContainText('Forecast 7 values', { timeout: 30_000 });
  const out = parseCsv((await download(page, byId(page, 'download-predictions'))).text);
  const at = (d: string) => Number(out.rows.find((r) => r[0] === d)![1]);
  expect(at('2024-07-04')).toBeLessThan(80);
  expect(at('2024-07-03')).toBeGreaterThan(220);
  expect(at('2024-07-05')).toBeGreaterThan(220);
  // The history it forecasts from is the one it learned from: nothing has moved.
  await expect(byId(page, 'drift-ok')).toBeVisible();
  await shot(page, 'forecast-next');

  const report = await download(page, byId(page, 'report-button'));
  expect(report.text).toContain('A missing date counts as 0.');
  expect(report.text).toContain('It is told of the public holidays of United States (federal).');

  // The choices survive a reload.
  await page.waitForTimeout(600);
  await page.reload();
  await expect(byId(page, 'backtest-periods')).toBeVisible({ timeout: 30_000 });
});
