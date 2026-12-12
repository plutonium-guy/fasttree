// A history over time: forecast ahead, checked on its latest part.
import { csvFile, parseCsv, type CsvFile } from './data';
import { byId, download, expect, openOptions, test, uploadCsv, waitForResults, openTab } from './helpers';

const DAY = 86_400_000;
const START = Date.UTC(2023, 0, 2);
const iso = (i: number) => new Date(START + i * DAY).toISOString().slice(0, 10);
/** A steady climb with a weekly rhythm. */
const value = (i: number) => 100 + 0.5 * i + [0, 2, 4, 6, 10, 30, 25][i % 7]!;

function history(name: string, n: number): CsvFile {
  let a = 5;
  const rnd = () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
  return csvFile(name, ['day', 'promo', 'sales'], Array.from({ length: n }, (_, i) => [iso(i), i % 5 === 0 ? 'yes' : 'no', (value(i) + (rnd() - 0.5) * 4).toFixed(2)]));
}

test('a history is forecast ahead, checked on its latest part, and the saved model forecasts from a newer file', async ({ page, browser }) => {
  await page.goto('./');
  await uploadCsv(page, history('sales.csv', 360), 360);
  await byId(page, 'target-select').selectOption('sales');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');
  await byId(page, 'forecast-on').check();
  await expect(byId(page, 'forecast-date')).toHaveValue('day');
  await expect(byId(page, 'task-summary')).toContainText('forecast it 7 steps ahead');
  // A look ahead that is not a whole number of steps cannot be trained.
  await byId(page, 'forecast-horizon').fill('0');
  await expect(byId(page, 'train-button')).toBeDisabled();
  await byId(page, 'forecast-horizon').fill('7');
  await openOptions(page);
  await byId(page, 'effort-quick').check();
  await byId(page, 'train-button').click();
  await waitForResults(page);

  await expect(byId(page, 'quality')).toContainText('1 week ahead');
  await expect(byId(page, 'backtest-chart').locator('path.time-line')).toHaveCount(2);
  await expect(byId(page, 'backtest-note')).toContainText('smaller');
  await expect(byId(page, 'try-one')).toHaveCount(0);

  // A tree wider than the page opens with its first question in view.
  await openTab(page, 'details');
  const inView = await page.locator('.tree-scroll').evaluate((box) => {
    const b = box.getBoundingClientRect();
    const t = box.querySelector('.tree-node')!.getBoundingClientRect();
    return t.left >= b.left - 1 && t.right <= b.right + 1;
  });
  expect(inView).toBe(true);
  await openTab(page, 'predict');
  await byId(page, 'forecast-button').click();
  await expect(byId(page, 'forecast-status')).toContainText('Forecast 7 values', { timeout: 30_000 });
  await expect(byId(page, 'forecast-chart')).toBeVisible();
  const first = await download(page, byId(page, 'download-predictions'));
  expect(first.name).toBe('forecast.csv');
  const out = parseCsv(first.text);
  expect(out.header).toEqual(['day', 'sales', 'sales (low)', 'sales (high)']);
  expect(out.rows.map((r) => r[0])).toEqual(Array.from({ length: 7 }, (_, k) => iso(360 + k)));
  out.rows.forEach((r, k) => expect(Math.abs(Number(r[1]) - value(360 + k))).toBeLessThan(8));

  // The choices and the result survive a reload.
  const saved = await download(page, byId(page, 'download-best'));
  await expect(byId(page, 'kept-note')).toBeVisible();
  await page.waitForTimeout(600);
  await page.reload();
  await expect(byId(page, 'backtest-chart')).toBeVisible({ timeout: 30_000 });

  // On a fresh page the saved model forecasts from a newer history file.
  const other = await (await browser.newContext({ baseURL: new URL('./', page.url()).href })).newPage();
  await other.goto('./');
  await other.getByTestId('model-input').setInputFiles({ name: saved.name, mimeType: 'application/json', buffer: Buffer.from(saved.text) });
  await expect(other.getByTestId('predict-input')).toBeEnabled({ timeout: 30_000 });
  await other.getByTestId('predict-input').setInputFiles(history('newer.csv', 380));
  await expect(other.getByTestId('forecast-status')).toContainText('Forecast 7 values', { timeout: 30_000 });
  const later = parseCsv((await download(other, other.getByTestId('download-predictions'))).text);
  expect(later.rows[0]![0]).toBe(iso(380));
  await other.context().close();
});
