import { expect, test as base, type Locator, type Page } from '@playwright/test';
import type { CsvFile } from './data';

/** Generous: Quick is 30 s of tuning, then a refit, possibly on a machine running three browsers. */
export const TRAINING_TIMEOUT = 90_000;

/**
 * Records what must never happen on the page: console errors, uncaught errors, and any request to an
 * origin other than the page's own (the data must stay on the machine; the page loads nothing else).
 * Requests are watched on the whole context so the worker's requests are included.
 */
export function watchPage(page: Page, baseURL: string): string[] {
  const origin = new URL(baseURL).origin;
  const problems: string[] = [];
  page.on('console', (m) => {
    if (m.type() === 'error') problems.push(`console error: ${m.text()}`);
  });
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('websocket', (ws) => problems.push(`websocket opened: ${ws.url()}`));
  page.context().on('request', (r) => {
    const url = new URL(r.url());
    if (url.protocol !== 'data:' && url.protocol !== 'blob:' && url.origin !== origin) {
      problems.push(`request to another origin: ${r.url()}`);
    }
  });
  return problems;
}

/** `page` comes with `watchPage` attached, and the test fails if anything was recorded. */
export const test = base.extend<{ problems: string[] }>({
  problems: [
    async ({ page, baseURL }, use) => {
      const problems = watchPage(page, baseURL!);
      await use(problems);
      expect(problems, 'console errors, page errors or requests to other origins').toEqual([]);
    },
    { auto: true },
  ],
});
export { expect };

export const byId = (page: Page, id: string): Locator => page.getByTestId(id);

/** Opens the "More downloads" menu when `button` sits in it. */
export async function openMenuOf(button: Locator): Promise<void> {
  await button.evaluate((el) => { const d = el.closest('details'); if (d) d.open = true; });
}

/** Clicks `button` and returns the downloaded file's name and text. */
export async function download(page: Page, button: Locator): Promise<{ name: string; text: string }> {
  await openMenuOf(button);
  const [d] = await Promise.all([page.waitForEvent('download'), button.click()]);
  const stream = await d.createReadStream();
  const chunks: Buffer[] = [];
  for await (const c of stream) chunks.push(c as Buffer);
  return { name: d.suggestedFilename(), text: Buffer.concat(chunks).toString('utf8') };
}

/** Loads a CSV and waits until the page has read it. */
export async function uploadCsv(page: Page, file: CsvFile, rows: number): Promise<void> {
  await byId(page, 'csv-input').setInputFiles(file);
  await expect(page.locator('.data-bar-text').getByText(`${rows.toLocaleString('en-US')} rows`)).toBeVisible();
}

/** Picks the target and effort, and waits until training can start. */
export async function chooseTarget(page: Page, target: string, task: string, effort: string): Promise<void> {
  await byId(page, 'target-select').selectOption(target);
  await expect(byId(page, 'task-summary')).toHaveAttribute('data-task', task);
  await openOptions(page);
  await byId(page, `effort-${effort}`).check();
  await expect(byId(page, 'train-button')).toBeEnabled();
}

/** The search time is on screen without opening anything. */
export async function openOptions(page: Page): Promise<void> {
  await expect(byId(page, 'effort-quick')).toBeVisible();
}

/** Goes to one of the three views of a finished model. */
export async function openTab(page: Page, tab: 'summary' | 'predict' | 'details'): Promise<void> {
  await byId(page, `tab-${tab}`).click();
}

/** Goes to the scores and per-library downloads. */
export async function openDetails(page: Page): Promise<void> {
  const first = byId(page, 'leaderboard-row').first();
  if (!(await first.isVisible())) await openTab(page, 'details');
  await expect(first).toBeVisible();
}

/** The checkbox for one column the model can learn from. */
export function columnCheckbox(page: Page, name: string): Locator {
  return byId(page, 'side-columns').getByLabel(`Learn from ${name}`, { exact: true });
}

/** Waits for training to finish and both engines to be on the leaderboard. Returns the text of each row. */
export async function waitForResults(page: Page, timeout = TRAINING_TIMEOUT): Promise<string[]> {
  const rows = byId(page, 'leaderboard-row');
  // The plain-words verdict is what the person sees first; the scores are one click away.
  await expect(byId(page, 'verdict')).toBeVisible({ timeout });
  await expect(byId(page, 'quality')).toBeVisible();
  await expect(byId(page, 'progress')).toBeHidden();
  await openDetails(page);
  // Each library's best model, and above them a mix of the two when mixing did better.
  const count = await rows.count();
  expect(count === 2 || count === 3).toBe(true);
  const texts = await rows.allTextContents();
  if (count === 3) expect(texts[0]).toContain('Mix');
  expect(texts.some((t) => t.includes('XGBoost 3.4.2'))).toBe(true);
  expect(texts.some((t) => t.includes('LightGBM 4.7.0'))).toBe(true);
  await openTab(page, 'summary');
  return texts;
}

/** Predicts on `file` with the model the page is using and returns the downloaded predictions. */
export async function predict(page: Page, file: CsvFile, rows: number): Promise<string> {
  await expect(byId(page, 'predict-input')).toBeEnabled();
  await byId(page, 'predict-input').setInputFiles(file);
  await expect(page.getByText(`Predicted ${rows} rows.`)).toBeVisible({ timeout: 30_000 });
  const p = await download(page, byId(page, 'download-predictions'));
  expect(p.name).toBe('predictions.csv');
  return p.text;
}

/** The message in the error banner reads as a plain sentence, not a stack trace or an internal code. */
export async function expectPlainError(page: Page, pattern?: RegExp): Promise<void> {
  const banner = byId(page, 'error-banner');
  await expect(banner).toBeVisible();
  const text = (await banner.locator('p').innerText()).trim();
  expect(text).toMatch(/^[A-Z“"].*[.!?]$/s);
  expect(text).not.toMatch(/undefined|NaN|\bnull\b|Error:|Exception|\bat \S+:\d+/);
  if (pattern) expect(text).toMatch(pattern);
}
