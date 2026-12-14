// Several labels per row, several yes/no columns at once, rare answers weighted up, and the cut-off.
import { csvFile, parseCsv, type CsvFile } from './data';
import { TRAINING_TIMEOUT, byId, chooseTarget, columnCheckbox, download, expect, openOptions, predict, test, uploadCsv, waitForResults, openTab } from './helpers';

function lcg(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (Math.imul(a, 1664525) + 1013904223) >>> 0;
    return a / 4294967296;
  };
}

/** Tags: "big" when a > 0.5, "odd" when b > 0.5, "top" when a > 0.85. */
function tagged(name: string, n: number, seed: number, withTags: boolean): CsvFile {
  const rnd = lcg(seed);
  const rows: string[][] = [];
  for (let i = 0; i < n; i++) {
    const a = rnd();
    const b = rnd();
    const tags = [a > 0.5 ? 'big' : '', b > 0.5 ? 'odd' : '', a > 0.85 ? 'top' : ''].filter((t) => t !== '').join('; ');
    rows.push(withTags ? [a.toFixed(4), b.toFixed(4), tags] : [a.toFixed(4), b.toFixed(4)]);
  }
  return csvFile(name, withTags ? ['a', 'b', 'tags'] : ['a', 'b'], rows);
}

/** "fraud" is rare and noisy, likelier when a is high; "late" is yes when b > 0.6. */
function orders(name: string, n: number, seed: number, withAnswers: boolean, withLate = false): CsvFile {
  const rnd = lcg(seed);
  const rows: string[][] = [];
  for (let i = 0; i < n; i++) {
    const a = rnd();
    const b = rnd();
    const fraud = rnd() < 0.03 + 0.3 * a ** 4 ? 'yes' : 'no';
    const late = b > 0.6 ? 'yes' : 'no';
    rows.push(withAnswers ? [a.toFixed(4), b.toFixed(4), fraud, late] : withLate ? [a.toFixed(4), b.toFixed(4), late] : [a.toFixed(4), b.toFixed(4)]);
  }
  return csvFile(name, withAnswers ? ['a', 'b', 'fraud', 'late'] : withLate ? ['a', 'b', 'late'] : ['a', 'b'], rows);
}

test('a column listing several labels per row trains one answer per label', async ({ page }) => {
  await page.goto('./');
  await uploadCsv(page, tagged('tagged.csv', 400, 11, true), 400);
  await chooseTarget(page, 'tags', 'multilabel', 'quick');
  await expect(byId(page, 'task-summary')).toContainText('3 different labels');
  await byId(page, 'train-button').click();
  await waitForResults(page);

  await expect(byId(page, 'quality')).toContainText('each of the 3 labels');
  await expect(byId(page, 'label-scores').locator('tbody tr')).toHaveCount(3);
  // The row typed by hand gets a chance for every label.
  await expect(byId(page, 'one-chances').locator('li')).toHaveCount(3, { timeout: 15_000 });
  await openTab(page, 'predict');
  await byId(page, 'one-field-a').fill('0.95');
  await byId(page, 'one-field-b').fill('0.1');
  await expect(byId(page, 'one-answer')).toContainText('big, top');

  const out = parseCsv(await predict(page, tagged('new.csv', 30, 12, false), 30));
  expect(out.header).toEqual(['a', 'b', 'prediction', 'probability_big', 'probability_odd', 'probability_top']);
  for (const r of out.rows) {
    const want = [Number(r[0]) > 0.5 ? 'big' : '', Number(r[1]) > 0.5 ? 'odd' : '', Number(r[0]) > 0.85 ? 'top' : ''].filter((t) => t !== '');
    // Rows right on a border may go either way; the clear ones must be right.
    const clear = [Number(r[0]) - 0.5, Number(r[1]) - 0.5, Number(r[0]) - 0.85].every((d) => Math.abs(d) > 0.05);
    if (clear) expect(r[2]).toBe(want.join(';'));
  }
});

test('rare answers can be weighted up, the cut-off moved, and more yes/no columns answered together', async ({ page }) => {
  await page.goto('./');
  await uploadCsv(page, orders('orders.csv', 1200, 21, true), 1200);
  await chooseTarget(page, 'fraud', 'binary', 'quick');
  await byId(page, 'balance-toggle').check();
  await byId(page, 'train-button').click();
  await waitForResults(page);

  // Two answers: the grid of true against given answers, and the cut-off.
  await expect(byId(page, 'confusion').locator('tbody tr')).toHaveCount(2);
  await expect(byId(page, 'class-scores').locator('tbody tr')).toHaveCount(2);
  const before = await byId(page, 'cutoff-summary').innerText();
  const qualityBefore = await byId(page, 'quality').innerText();
  await byId(page, 'cutoff-slider').fill('90');
  await expect(byId(page, 'cutoff')).toContainText('at least 90%');
  await expect(byId(page, 'cutoff-summary')).not.toHaveText(before);
  await expect(byId(page, 'quality')).not.toHaveText(qualityBefore);

  // The choice travels with the model: into the saved file, the predictions, and a reload.
  const saved = JSON.parse((await download(page, byId(page, 'download-best'))).text) as { schema: { threshold?: number; balanced?: boolean } };
  expect(saved.schema).toMatchObject({ threshold: 0.9, balanced: true });
  // "late" is one of the columns this first model learns from.
  const strict = parseCsv(await predict(page, orders('new.csv', 200, 22, false, true), 200));
  expect(strict.header).toEqual(['a', 'b', 'late', 'prediction', 'chance of yes']);
  for (const r of strict.rows) expect(r[3]).toBe(Number(r[4]) >= 0.9 ? 'yes' : 'no');
  await expect(byId(page, 'kept-note')).toBeVisible();
  await page.waitForTimeout(600);
  await page.reload();
  await expect(byId(page, 'cutoff')).toContainText('at least 90%', { timeout: 30_000 });
  await byId(page, 'cutoff-reset').click();
  await expect(byId(page, 'cutoff')).toContainText('at least 50%');

  // Now both yes/no columns at once.
  await byId(page, 'revise-button').click();
  await byId(page, 'also-toggle').click();
  await byId(page, 'also-late').check();
  await expect(byId(page, 'task-summary')).toContainText('2 yes/no columns');
  await openOptions(page);
  await expect(columnCheckbox(page, 'late')).toHaveCount(0); // only as an answer, no longer to learn from
  await expect(columnCheckbox(page, 'a')).toHaveCount(1);
  await byId(page, 'train-button').click();
  await expect(byId(page, 'label-scores').locator('tbody tr')).toHaveCount(2, { timeout: TRAINING_TIMEOUT });
  const both = parseCsv(await predict(page, orders('new2.csv', 50, 23, false), 50));
  expect(both.header).toEqual(['a', 'b', 'prediction_fraud', 'prediction_late', 'probability_fraud', 'probability_late']);
  for (const r of both.rows) if (Math.abs(Number(r[1]) - 0.6) > 0.05) expect(r[3]).toBe(Number(r[1]) > 0.6 ? 'yes' : 'no');
});
