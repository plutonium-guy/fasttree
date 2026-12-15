import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { strToU8, zipSync } from 'fflate';
import { csvFile, parseCsv, type CsvFile } from './data';
import { TRAINING_TIMEOUT, byId, download, expect, openOptions, openTab, test, uploadCsv } from './helpers';

/** A small workbook: text, numbers, a date column (style 1) and a shared string, on the first sheet. */
function workbook(): CsvFile {
  const cities = ['Oslo', 'Lima', 'Pune'];
  const rows: string[] = [
    '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c><c r="D1" t="inlineStr"><is><t>price</t></is></c></row>',
  ];
  for (let i = 0; i < 90; i++) {
    const r = i + 2;
    const size = 30 + ((i * 37) % 101);
    // 45292 is 2024-01-01 in Excel's day count.
    rows.push(
      `<row r="${r}"><c r="A${r}"><v>${size}.5</v></c><c r="B${r}" t="s"><v>${3 + (i % 3)}</v></c><c r="C${r}" s="1"><v>${45292 + i * 5}</v></c><c r="D${r}"><v>${size * 2 + (i % 3) * 40}</v></c></row>`,
    );
  }
  const strings = ['size', 'city', 'sold', ...cities].map((s) => `<si><t>${s}</t></si>`).join('');
  const ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"';
  const files = {
    'xl/workbook.xml': `<workbook ${ns} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>`,
    'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="x" Target="worksheets/sheet1.xml"/></Relationships>',
    'xl/styles.xml': `<styleSheet ${ns}><cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>`,
    'xl/sharedStrings.xml': `<sst ${ns}>${strings}</sst>`,
    'xl/worksheets/sheet1.xml': `<worksheet ${ns}><sheetData>${rows.join('')}</sheetData></worksheet>`,
  };
  const zipped = zipSync(Object.fromEntries(Object.entries(files).map(([k, v]) => [k, strToU8(v)])));
  return { name: 'homes.xlsx', mimeType: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', buffer: Buffer.from(zipped) };
}

test('a trained model shows how close it gets, answers a row typed by hand, and survives a reload', async ({ page }) => {
  await page.goto('./');
  await byId(page, 'sample-button').click();
  await expect(page.locator('.data-bar-text').getByText('500 rows')).toBeVisible();
  await byId(page, 'target-select').selectOption('price');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');
  await expect(byId(page, 'data-warnings')).toHaveCount(0);

  // Graphs of the data: the column to predict on its own, then another column against it.
  await expect(byId(page, 'chart-spread').locator('rect')).toHaveCount(20);
  await byId(page, 'look-select').selectOption('size_m2');
  await expect(byId(page, 'chart-relation').locator('circle').first()).toBeVisible();
  await byId(page, 'look-select').selectOption('city');
  await expect(byId(page, 'chart-spread').locator('li').first()).toBeVisible();
  await expect(byId(page, 'chart-relation')).toContainText('average price');
  await openOptions(page);
  await byId(page, 'effort-quick').check();
  await byId(page, 'train-button').click();
  await expect(byId(page, 'quality')).toBeVisible({ timeout: TRAINING_TIMEOUT });

  // The picture of predicted against actual, one dot per held-back row.
  await expect(byId(page, 'check-chart').locator('circle').first()).toBeVisible();
  expect(await byId(page, 'check-chart').locator('circle').count()).toBeGreaterThan(50);
  await expect(byId(page, 'miss-chart').locator('rect').first()).toBeVisible();
  // How sure the range given with each number is.
  await expect(byId(page, 'likely-range')).toContainText('8 in 10 true answers landed inside the range shown');

  await openTab(page, 'predict');
  // One row by hand: an answer at once, and it moves when a value changes.
  const answer = byId(page, 'one-answer');
  await expect(answer).toContainText('“price” would be about');
  await expect(byId(page, 'one-likely')).toHaveText(/\(likely -?[\d,.]+ – -?[\d,.]+\)/);
  const before = await answer.innerText();
  await expect(byId(page, 'one-reasons').locator('li').first()).toContainText(/moved it (up|down) by/);
  await byId(page, 'one-field-size_m2').fill('400');
  await expect(answer).not.toHaveText(before);
  await byId(page, 'one-field-size_m2').fill('lots');
  await expect(page.getByText('The model cannot use what is typed for size_m2')).toBeVisible();

  // A file of new rows, with the reasons asked for.
  await byId(page, 'reasons-toggle').check();
  await byId(page, 'predict-input').setInputFiles(
    csvFile('new.csv', ['size_m2', 'rooms', 'city', 'age_years', 'garden'], [['80', '3', 'lyon', '10', 'yes'], ['200', '6', 'porto', '2', 'no']]),
  );
  await expect(page.getByText('Predicted 2 rows.')).toBeVisible({ timeout: 30_000 });
  const predicted = parseCsv((await download(page, byId(page, 'download-predictions'))).text);
  expect(predicted.header).toEqual(['size_m2', 'rooms', 'city', 'age_years', 'garden', 'prediction', 'likely from', 'likely to', 'why']);
  for (const r of predicted.rows) expect(Number(r[6])).toBeLessThan(Number(r[5]));
  for (const r of predicted.rows) expect(Number(r[7])).toBeGreaterThan(Number(r[5]));
  expect(predicted.rows[0]![8]).toMatch(/\w+ [+-]\d/);
  await expect(byId(page, 'likely-hint')).toBeVisible();

  // Reloading the page keeps the data and the model.
  const quality = await byId(page, 'quality').innerText();
  await expect(byId(page, 'kept-note')).toBeVisible(); // shown once the page has stored the session
  await page.waitForTimeout(600); // and a moment for the last change to be stored too
  await page.reload();
  await expect(page.locator('.data-bar-text').getByText('500 rows')).toBeVisible();
  await expect(byId(page, 'quality')).toHaveText(quality);
  await openTab(page, 'predict');
  await expect(byId(page, 'one-answer')).toContainText('“price” would be about');

  // Start over forgets it, also after another reload.
  await byId(page, 'start-over').click();
  await byId(page, 'start-over-ask-yes').click();
  await expect(byId(page, 'sample-button')).toBeVisible();
  await page.waitForTimeout(300); // forgetting starts at once and takes a few milliseconds
  await page.reload();
  await expect(byId(page, 'sample-button')).toBeVisible();
  await expect(byId(page, 'quality')).toHaveCount(0);
});

test('Excel and Parquet files open, and a date is used through its parts', async ({ page }) => {
  await page.goto('./');
  await byId(page, 'csv-input').setInputFiles(workbook());
  await expect(page.locator('.data-bar-text').getByText('90 rows')).toBeVisible();
  const preview = byId(page, 'preview');
  await expect(preview.locator('thead th[scope=col]')).toHaveCount(4);
  await expect(preview.locator('tbody tr').first()).toContainText('2024-01-01');
  await expect(preview.locator('tbody tr').first()).toContainText('Oslo');
  await byId(page, 'target-select').selectOption('price');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');
  await openOptions(page);
  await expect(byId(page, 'side-columns').getByLabel('Learn from sold (month)')).toBeVisible();
  await expect(byId(page, 'side-columns').getByLabel('Learn from sold (weekday)')).toBeVisible();
  await expect(byId(page, 'train-button')).toBeEnabled();

  const parquet = readFileSync(fileURLToPath(new URL('./homes.parquet', import.meta.url)));
  await byId(page, 'csv-input').setInputFiles({ name: 'homes.parquet', mimeType: 'application/octet-stream', buffer: parquet });
  await expect(page.locator('.data-bar-text').getByText('120 rows')).toBeVisible({ timeout: 60_000 });
  await expect(byId(page, 'preview').locator('tbody tr').first()).toContainText('2024-01-01');
  await byId(page, 'target-select').selectOption('price');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');

  // An old-style Excel file is refused in plain words.
  await byId(page, 'csv-input').setInputFiles({ name: 'old.xls', mimeType: 'application/vnd.ms-excel', buffer: Buffer.from('x') });
  await expect(byId(page, 'error-banner')).toContainText('save it as .xlsx or as CSV');
});

test('a semicolon file with decimal commas is read as numbers, and the filter offers real values', async ({ page }) => {
  const cities = ['Lyon', 'Porto', 'Turin'];
  const lines = ['size;city;price'];
  let big = 0;
  let lyon = 0;
  for (let i = 0; i < 90; i++) {
    const size = 30 + ((i * 37) % 101) + 0.5;
    if (size > 100) big++;
    if (i % 3 === 0) lyon++;
    lines.push(`${String(size).replace('.', ',')};${cities[i % 3]};${String(size * 2000 + 0.25).replace('.', ',')}`);
  }
  await page.goto('./');
  await byId(page, 'csv-input').setInputFiles({ name: 'eu.csv', mimeType: 'text/csv', buffer: Buffer.from(lines.join('\n')) });
  await expect(page.locator('.data-bar-text').getByText('90 rows')).toBeVisible();
  await expect(byId(page, 'preview').locator('tbody tr').first()).toContainText('30,5');
  await byId(page, 'target-select').selectOption('price');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');

  await byId(page, 'condition-column').focus(); // the filter tool is fetched on the first touch
  await expect(page.locator('.condition-range')).toContainText('goes from 30.5 to 130.5', { timeout: 60_000 });
  await byId(page, 'condition-op').selectOption('gt');
  await byId(page, 'condition-value').fill('100,25'); // typed the way the column is written
  await expect(byId(page, 'filter-count')).toHaveText(`Keeps ${big} of 90 rows.`);
  await byId(page, 'condition-column').selectOption('city');
  await expect(byId(page, 'condition-values').locator('option')).toHaveCount(3);
  // SQL written by hand matches text whatever its capitals.
  await byId(page, 'filter-sql-toggle').click();
  await byId(page, 'filter-sql').fill(`"city" = 'LYON'`);
  await expect(byId(page, 'filter-count')).toHaveText(`Keeps ${lyon} of 90 rows.`);
  await byId(page, 'filter-apply').click();
  await expect(page.locator('.data-bar-text').getByText(`${lyon} rows of 90`)).toBeVisible();
  // The kept rows are still read with a decimal comma.
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');
});

test('a column that gives the answer away is pointed out and can be left out', async ({ page }) => {
  const rows: string[][] = [];
  for (let i = 0; i < 120; i++) rows.push([String(i % 7), i % 3 === 0 ? 'closed' : 'open', i % 3 === 0 ? 'yes' : 'no']);
  await page.goto('./');
  await byId(page, 'csv-input').setInputFiles(csvFile('churn.csv', ['visits', 'status', 'churned'], rows));
  await expect(page.locator('.data-bar-text').getByText('120 rows')).toBeVisible();
  await byId(page, 'target-select').selectOption('churned');
  const warnings = byId(page, 'data-warnings');
  await expect(warnings).toContainText('“status” gives “churned” away almost exactly');
  await byId(page, 'leave-out-status').click();
  await expect(warnings).toContainText('Left out.');
});

test('once opened, the page works without a connection', async ({ page, context, browserName }) => {
  test.skip(browserName === 'webkit', 'Playwright WebKit cannot go offline with a service worker in control');
  await page.goto('./');
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
  });
  // The worker stores the site's files once the page has loaded.
  await expect
    .poll(() => page.evaluate(async () => (await (await caches.open('fasttree-v1')).keys()).some((r) => r.url.endsWith('.wasm'))), { timeout: 30_000 })
    .toBe(true);
  await context.setOffline(true);
  await page.reload();
  await expect(byId(page, 'sample-button')).toBeVisible();
  await byId(page, 'sample-button').click();
  await expect(page.locator('.data-bar-text').getByText('500 rows')).toBeVisible();
  await byId(page, 'target-select').selectOption('price');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');
  await context.setOffline(false);
});

test('the page shows how it read the column, lets the person choose another way, and says what training will do', async ({ page }) => {
  const rows = Array.from({ length: 300 }, (_, i) => [new Date(Date.UTC(2023, 0, 2) + i * 86_400_000).toISOString().slice(0, 10), String((i * 7) % 13), ['a', 'b', 'c'][i % 3]!, String(18 + (i % 30))]);
  await page.goto('./');
  await uploadCsv(page, csvFile('people.csv', ['day', 'score', 'group', 'age'], rows), 300);
  await byId(page, 'target-select').selectOption('age');
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'regression');
  await byId(page, 'how-toggle').click();
  await expect(byId(page, 'how-facts')).toHaveText('“age” has 300 filled cells, all whole numbers, with 30 different values.');
  await expect(byId(page, 'how-rule')).toContainText('more than 10 different values are taken as amounts');
  await expect(byId(page, 'kind-regression')).toBeChecked();
  await expect(byId(page, 'kind-binary')).toBeDisabled();
  await expect(byId(page, 'kind-why-binary')).toContainText('30 different values, not two');
  await expect(byId(page, 'plan').locator('li')).toHaveCount(4);
  await expect(byId(page, 'plan')).toContainText('about 60 (a fifth');
  await expect(byId(page, 'plan')).toContainText('squared error');

  // The person overrules the page: ages as categories.
  await byId(page, 'kind-multiclass').check();
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', 'multiclass');
  await expect(byId(page, 'task-summary')).toContainText('30 different values');
  await expect(byId(page, 'how-rule')).toContainText('You chose otherwise below.');
  await expect(byId(page, 'plan')).toContainText('log loss over all categories');
  await expect(byId(page, 'train-button')).toBeEnabled();

  // Or a number followed over time: the forecast choices switch on with it.
  await byId(page, 'kind-forecast').check();
  await expect(byId(page, 'task-summary')).toContainText('forecast it 7 steps ahead');
  await expect(byId(page, 'plan')).toContainText('Build rows from the history');
  if (process.env.SHOT) await byId(page, 'how').screenshot({ path: process.env.SHOT });
  await byId(page, 'kind-regression').check();
  await expect(byId(page, 'task-summary')).toHaveText('“age” holds numbers, so the model will predict a number.');
});
