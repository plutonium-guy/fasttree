// What a careful reader asks of a model before using it for decisions: where the numbers come
// from, what a cut-off is worth, whether chances come true, whether it treats groups alike,
// whether new data still looks like the old, and a report to hand on.
import { csvFile, parseCsv, type CsvFile } from './data';
import { byId, download, expect, openOptions, test, uploadCsv, waitForResults } from './helpers';

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}

/** Loans: default is likelier with a low income and a high debt; `shift` moves every income up. */
function loans(name: string, n: number, seed: number, withTarget: boolean, shift = 0): CsvFile {
  const rnd = lcg(seed);
  const rows: string[][] = [];
  for (let i = 0; i < n; i++) {
    const income = 20 + rnd() * 80;
    const debt = rnd() * 50;
    const p = 1 / (1 + Math.exp(-(-1.2 - 0.06 * (income - 60) + 0.08 * (debt - 25))));
    const row = [(income + shift).toFixed(1), debt.toFixed(1), ['north', 'south', 'east'][i % 3]!];
    if (withTarget) row.push(rnd() < p ? 'yes' : 'no');
    rows.push(row);
  }
  return csvFile(name, withTarget ? ['income', 'debt', 'region', 'default'] : ['income', 'debt', 'region'], rows);
}

test('a yes/no model is checked on rows set aside, priced, compared across groups, reported, and warns when new data has moved', async ({ page }) => {
  await page.goto('./');
  await uploadCsv(page, loans('loans.csv', 3000, 1, true), 3000);
  await byId(page, 'target-select').selectOption('default');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'binary');
  await openOptions(page);
  await byId(page, 'effort-quick').check();
  // The region is for comparing afterwards, not for learning from.
  await page.locator('.column-choice').filter({ has: page.locator('.column-name', { hasText: /^region$/ }) }).getByRole('checkbox').uncheck();
  // A higher income must never make a default look likelier.
  await byId(page, 'rules-toggle').click();
  await expect(byId(page, 'rule-region')).toHaveCount(0);
  await byId(page, 'rule-income').selectOption('-1');
  await byId(page, 'train-button').click();
  await waitForResults(page);

  await expect(byId(page, 'checked-on')).toContainText('600 rows that were set aside');
  await expect(byId(page, 'rules-kept')).toContainText('a higher “income” never raises the answer');
  await expect(byId(page, 'too-good')).toHaveCount(0);

  // What a cut-off is worth: a caught default saves far more than a false alarm costs, so the best one is low.
  await byId(page, 'profit-toggle').click();
  await byId(page, 'profit-gain').fill('1000');
  await byId(page, 'profit-alarm').fill('50');
  await expect(byId(page, 'profit-summary')).toContainText('Most at a cut-off of');
  const use = byId(page, 'profit-use');
  // Whole percents, or tenths of a percent at the ends of the scale.
  const wanted = Number((await use.innerText()).match(/(\d+(?:\.\d)?)%/)![1]);
  expect(wanted).toBeLessThan(30);
  await use.click();
  await expect(byId(page, 'cutoff-slider')).toHaveValue(String(wanted));
  await expect(use).toHaveCount(0);

  await byId(page, 'scorecard-toggle').click();
  await expect(byId(page, 'scorecard-summary')).toContainText(/KS \d+(\.\d)?%, Gini \d+(\.\d)?%/);
  await expect(byId(page, 'scorecard').locator('tbody tr')).toHaveCount(10);
  await byId(page, 'reliability-toggle').click();
  await expect(byId(page, 'reliability-summary')).toContainText(/off by \d+(\.\d)?% on average/);
  await expect(byId(page, 'reliability').locator('circle').first()).toBeVisible();

  // Groups by a column the model never saw.
  await byId(page, 'groups-toggle').click();
  await byId(page, 'groups-column').selectOption('region');
  const groups = byId(page, 'groups-table').locator('tbody tr');
  await expect(groups).toHaveCount(3);
  // Every row set aside is in one of the three regions.
  const sizes = (await groups.locator('td:first-of-type').allInnerTexts()).map(Number);
  expect(sizes.reduce((x, y) => x + y, 0)).toBe(600);

  // The report holds what is on screen and asks nothing of the network.
  const report = await download(page, byId(page, 'report-button'));
  expect(report.name).toBe('default-report.html');
  expect(report.text).toContain('<title>Model report: default</title>');
  expect(report.text).toContain('600 rows set aside before the search');
  expect(report.text).toContain('income (higher never raises the answer)');
  expect(report.text).toContain(`from a chance of ${wanted}% on`);
  expect(report.text).toContain('Groups by “region”');
  expect(report.text).not.toMatch(/<script|https?:\/\//);

  // New rows like the old ones pass quietly; rows with much higher incomes are pointed out.
  await byId(page, 'predict-input').setInputFiles(loans('new.csv', 400, 2, false));
  await expect(page.getByText('Predicted 400 rows.')).toBeVisible({ timeout: 30_000 });
  await expect(byId(page, 'drift-ok')).toBeVisible();
  await expect(byId(page, 'drift-warning')).toHaveCount(0);
  await byId(page, 'predict-input').setInputFiles(loans('later.csv', 400, 3, false, 45));
  await expect(byId(page, 'drift-warning')).toContainText('“income”', { timeout: 30_000 });
  await expect(byId(page, 'drift-warning')).not.toContainText('“debt”');
  await byId(page, 'drift-toggle').click();
  await expect(byId(page, 'drift-table').locator('tbody tr').first()).toContainText('income');
  await expect(byId(page, 'drift-table').locator('tbody tr').first()).toContainText('moved a lot');
  const out = parseCsv((await download(page, byId(page, 'download-predictions'))).text);
  expect(out.rows).toHaveLength(400);
});

const DAY = 86_400_000;
const START = Date.UTC(2023, 0, 2);
const iso = (i: number) => new Date(START + i * DAY).toISOString().slice(0, 10);
// Promotions on about a third of the days, in no pattern, so that only the plan says when the next one is.
const PROMO = (() => {
  const rnd = lcg(77);
  return Array.from({ length: 600 }, () => rnd() < 0.3);
})();
const promoOn = (i: number) => PROMO[i]!;

test('a forecast uses a column whose future values are planned, and shows period by period how it would have done', async ({ page }) => {
  const rnd = lcg(6);
  const plan = [true, false, false, true, false];
  const rows = Array.from({ length: 500 }, (_, i) => [iso(i), promoOn(i) ? 'yes' : 'no', (200 + 0.1 * i + (promoOn(i) ? 60 : 0) + (rnd() - 0.5) * 6).toFixed(2)]);
  plan.forEach((promo, k) => rows.push([iso(500 + k), promo ? 'yes' : 'no', '']));
  await page.goto('./');
  await uploadCsv(page, csvFile('plan.csv', ['day', 'promo', 'sales'], rows), 505);
  await byId(page, 'target-select').selectOption('sales');
  await byId(page, 'forecast-toggle').click();
  await byId(page, 'forecast-on').check();
  await byId(page, 'forecast-horizon').fill('5');
  await byId(page, 'known-promo').check();
  await openOptions(page);
  await byId(page, 'effort-quick').check();
  await byId(page, 'train-button').click();
  await waitForResults(page);

  await expect(byId(page, 'backtest-note')).toContainText('played no part in choosing the settings');
  await expect(byId(page, 'backtest-periods').locator('tbody tr')).toHaveCount(3);
  await expect(byId(page, 'backtest-steps').locator('tbody tr')).toHaveCount(5);

  await byId(page, 'forecast-button').click();
  await expect(byId(page, 'forecast-status')).toContainText('Forecast 5 values', { timeout: 30_000 });
  const out = parseCsv((await download(page, byId(page, 'download-predictions'))).text);
  expect(out.rows.map((r) => r[0])).toEqual(plan.map((_, k) => iso(500 + k)));
  // The planned promotions show in the forecast: about 60 more on those days.
  out.rows.forEach((r, k) => expect(Math.abs(Number(r[1]) - (250 + (plan[k] ? 60 : 0)))).toBeLessThan(15));

  // A session restored after a reload keeps the choice.
  await page.waitForTimeout(600);
  await page.reload();
  await expect(byId(page, 'backtest-periods')).toBeVisible({ timeout: 30_000 });
});
