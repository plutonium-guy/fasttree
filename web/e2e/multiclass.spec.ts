// A text target with three classes. (Regression, with RMSE, is covered by train-predict.spec.ts.)
import { grades, parseCsv } from './data';
import { byId, chooseTarget, expect, predict, test, uploadCsv, waitForResults } from './helpers';

test('a three-class text target trains, reports log loss and predicts one probability per class', async ({ page }) => {
  await page.goto('./');
  await uploadCsv(page, grades('grades.csv', 450, 41, true), 450);
  await chooseTarget(page, 'grade', 'multiclass', 'quick');
  await byId(page, 'train-button').click();

  const rows = await waitForResults(page);
  for (const r of rows) {
    expect(r).toContain('Log loss');
    expect(r).toContain('Accuracy');
  }

  // Every true grade against every given one, and how many of each were found.
  await expect(byId(page, 'confusion').locator('tbody tr')).toHaveCount(3);
  await expect(byId(page, 'class-scores').locator('tbody tr')).toHaveCount(3);
  await expect(byId(page, 'cutoff')).toHaveCount(0);

  const out = parseCsv(await predict(page, grades('grades-new.csv', 40, 42, false), 40));
  const probs = out.header.slice(4);
  expect(out.header.slice(0, 4)).toEqual(['x', 'y', 'colour', 'prediction']);
  expect([...probs].sort()).toEqual(['probability_high', 'probability_low', 'probability_mid']);
  for (const r of out.rows) {
    expect(['low', 'mid', 'high']).toContain(r[3]);
    const sum = r.slice(4).reduce((s, v) => s + Number(v), 0);
    expect(sum).toBeCloseTo(1, 4);
  }
});
