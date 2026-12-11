// Files the page cannot use are explained in plain words, and the page keeps working afterwards.
import { churn } from './data';
import { byId, expect, expectPlainError, test, uploadCsv } from './helpers';

test.beforeEach(async ({ page }) => {
  await page.goto('./');
});

test('a file that is not a table shows an error, and a real CSV still loads', async ({ page }) => {
  const notCsv = 'Dear team,\nplease find the numbers attached.\nThanks\n';
  await byId(page, 'csv-input').setInputFiles({ name: 'letter.csv', mimeType: 'text/csv', buffer: Buffer.from(notCsv) });
  await expectPlainError(page);

  await uploadCsv(page, churn('churn.csv', 120, 31, true), 120);
  await expect(byId(page, 'error-banner')).toBeHidden();
  await expect(byId(page, 'target-select')).toBeEnabled();
});

test('a binary file shows an error, and a real CSV still loads', async ({ page }) => {
  const bytes = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 1, 2, 3]);
  await byId(page, 'csv-input').setInputFiles({ name: 'photo.png', mimeType: 'image/png', buffer: bytes });
  await expectPlainError(page);

  await uploadCsv(page, churn('churn.csv', 120, 31, true), 120);
  await expect(byId(page, 'error-banner')).toBeHidden();
});

for (const [what, text] of [
  ['JSON that is not a fasttree model', '{"name": "my settings", "values": [1, 2, 3]}'],
  ['a file that is not JSON at all', 'tree\nversion=v4\nnum_class=1\n'],
] as const) {
  test(`loading ${what} as a model shows an error, and the page stays usable`, async ({ page }) => {
    await byId(page, 'model-input').setInputFiles({
      name: 'model.json',
      mimeType: 'application/json',
      buffer: Buffer.from(text),
    });
    await expectPlainError(page);
    await expect(page.getByText('Using the model file')).toHaveCount(0);

    await page.getByRole('button', { name: 'Dismiss' }).click();
    await expect(byId(page, 'error-banner')).toBeHidden();
    await expect(byId(page, 'model-input')).toBeEnabled();
    await uploadCsv(page, churn('churn.csv', 120, 31, true), 120);
  });
}
