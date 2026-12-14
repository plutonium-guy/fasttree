// Stop during a Balanced run: the best models found so far appear quickly and the page carries on working.
import { churn, parseCsv } from './data';
import { byId, chooseTarget, expect, predict, test, uploadCsv } from './helpers';

test('Stop ends a Balanced run early with results, and the page stays usable', async ({ page }) => {
  await page.goto('./');
  await uploadCsv(page, churn('churn.csv', 400, 21, true), 400);
  await chooseTarget(page, 'churn', 'binary', 'balanced');
  await byId(page, 'train-button').click();

  await expect(page.locator('.progress-label')).toHaveText(/^\d+%$/, { timeout: 30_000 });
  await page.waitForTimeout(3_000);
  await byId(page, 'stop-button').click();

  const rows = byId(page, 'leaderboard-row');
  await expect(byId(page, 'quality')).toBeVisible({ timeout: 10_000 });
  await expect(byId(page, 'quality')).toHaveText(/it got “churn” right [\d.]+% of the time\./);
  await expect(byId(page, 'progress')).toBeHidden({ timeout: 10_000 });
  await expect(page.getByText('Training was stopped early.')).toBeVisible();
  expect(await rows.count()).toBeGreaterThanOrEqual(1);
  for (const t of await rows.allTextContents()) expect(t).toContain('Log loss');

  // Still usable: the stopped run's model predicts, with a probability column for a yes/no target …
  const file = churn('churn-new.csv', 30, 22, false);
  const out = parseCsv(await predict(page, file, 30));
  expect(out.header).toEqual(['a', 'b', 'city', 'prediction', 'chance of yes']);
  await expect(byId(page, 'probability-of')).toHaveText('The "chance of yes" column is how likely the answer "yes" is.');
  for (const r of out.rows) {
    expect(['yes', 'no']).toContain(r[3]);
    const p = Number(r[4]);
    expect(p >= 0 && p <= 1).toBe(true);
  }
  // … and a new run can start.
  await byId(page, 'revise-button').click();
  await expect(byId(page, 'train-button')).toBeEnabled();
  await expect(byId(page, 'csv-input')).toBeEnabled();
});
