// The main path, in one browser session: train on Quick, download the model, predict on new data,
// then load the downloaded model on a fresh page and get the same predictions.
import { unzipSync, strFromU8 } from 'fflate';
import { test, type BrowserContext, type Page } from '@playwright/test';
import { housingNew, housingTrain, parseCsv } from './data';
import {
  byId,
  chooseTarget,
  columnCheckbox,
  download,
  expect,
  openTab,
  predict,
  uploadCsv,
  waitForResults,
  watchPage,
} from './helpers';

test.describe.configure({ mode: 'serial' });

let context: BrowserContext;
let page: Page;
let problems: string[];
// Carried from one test to the next.
let modelFile: { name: string; text: string } | null = null;
let predictions: string | null = null;

test.beforeAll(async ({ browser, baseURL }) => {
  context = await browser.newContext({ acceptDownloads: true });
  page = await context.newPage();
  problems = watchPage(page, baseURL!);
  await page.goto('./');
});

test.afterEach(() => {
  expect(problems, 'console errors, page errors or requests to other origins').toEqual([]);
});

test.afterAll(async () => {
  await context.close();
});

test('trains XGBoost and LightGBM on Quick while the page stays responsive', async () => {
  await expect(page.getByRole('heading', { name: 'Predict any column of your spreadsheet.' })).toBeVisible();
  await uploadCsv(page, housingTrain(), 600);
  await chooseTarget(page, 'price', 'regression', 'quick');
  await expect(columnCheckbox(page, 'id')).not.toBeChecked();
  for (const c of ['size', 'rooms', 'city']) await expect(columnCheckbox(page, c)).toBeChecked();
  // rooms (1–6) is guessed to be a category; use it as a number instead. city cannot be a number.
  await expect(byId(page, 'kind-rooms')).toHaveValue('categorical');
  await byId(page, 'kind-rooms').selectOption('numeric');
  await expect(byId(page, 'kind-rooms')).toHaveValue('numeric');
  await expect(byId(page, 'kind-city')).toBeDisabled();

  await byId(page, 'train-button').click();
  await expect(byId(page, 'progress')).toBeVisible();

  // The page must not freeze while training: the progress text moves on and the main thread keeps running timers on time.
  const label = page.locator('.progress-label');
  await expect(label).toHaveText(/^\d+%$/);
  const first = await label.innerText();
  await expect(label).not.toHaveText(first, { timeout: 15_000 });

  // Every attempt is listed as it comes in.
  await expect(byId(page, 'attempts').locator('tbody tr').nth(3)).toBeVisible();
  await expect(byId(page, 'attempts').locator('tr.is-best')).toHaveCount(1);

  const longestGapMs = await page.evaluate(
    () =>
      new Promise<number>((resolve) => {
        let last = performance.now();
        let longest = 0;
        const end = last + 2_000;
        const tick = () => {
          const now = performance.now();
          longest = Math.max(longest, now - last);
          last = now;
          if (now < end) setTimeout(tick, 10);
          else resolve(longest);
        };
        setTimeout(tick, 10);
      }),
  );
  expect(longestGapMs).toBeLessThan(500);
  await expect(byId(page, 'progress')).toBeVisible(); // still training: the checks above ran during it

  const rows = await waitForResults(page);
  expect(rows.every((r) => r.includes('RMSE'))).toBe(true);
  expect(rows[0]).toContain('★');
  await expect(byId(page, 'quality')).toHaveText(/its guess for “price” was off by about [\d.,]+ on average\./);
  // The choices are put away once there is a model, and the preview showed the person their data.
  await expect(byId(page, 'train-button')).toBeHidden();
});

test('downloads the model file and the raw model', async () => {
  const best = byId(page, 'leaderboard-row').first();
  await openTab(page, 'details');
  const mixed = (await best.innerText()).includes('Mix');

  // The button beside the verdict saves the same file as the best row's own button.
  const quick = await download(page, byId(page, 'download-best'));
  const model = await download(page, best.getByTestId('download-model'));
  expect(quick).toEqual(model);
  const parsed = JSON.parse(model.text) as Record<string, unknown>;
  const engine = parsed.engine as string;
  expect(['xgboost', 'lightgbm']).toContain(engine);
  // A mix of the two libraries is one file holding both models.
  expect(model.name).toBe(`price-${mixed ? 'mix' : engine}.fasttree.json`);
  expect(parsed.blend !== undefined).toBe(mixed);
  expect(parsed.format).toBe('fasttree-model');
  expect(parsed.formatVersion).toBe(1);
  expect(parsed.engineVersion).toBe(engine === 'xgboost' ? '3.4.2' : '4.7.0');
  const features = (parsed.schema as { features: { name: string; kind: string }[] }).features;
  expect(features.find((f) => f.name === 'rooms')?.kind).toBe('numeric');
  modelFile = model;

  const raw = await download(page, best.getByTestId('download-raw'));
  if (mixed) {
    expect(raw.name).toBe('price.mix.json');
    const parts = (JSON.parse(raw.text) as { models: { engine: string; weight: number }[] }).models;
    expect(parts.map((x) => x.engine).sort()).toEqual(['lightgbm', 'xgboost']);
    expect(parts[0]!.weight + parts[1]!.weight).toBeCloseTo(1, 6);
  } else if (engine === 'xgboost') {
    expect(raw.name).toBe('price.xgboost.json');
    expect(JSON.parse(raw.text)).toHaveProperty('learner');
  } else {
    expect(raw.name).toBe('price.lightgbm.txt');
    expect(raw.text.startsWith('tree\n')).toBe(true);
  }
});

test('predicts on a CSV with reordered columns and an extra column', async () => {
  const file = housingNew();
  const text = await predict(page, file, 50);
  await expect(page.getByText('1 value was a category the model never saw')).toBeVisible();

  const input = parseCsv(file.buffer.toString('utf8'));
  const out = parseCsv(text);
  expect(out.header).toEqual([...input.header, 'prediction', 'likely from', 'likely to']);
  expect(out.rows).toHaveLength(50);
  out.rows.forEach((r, i) => {
    expect(r.slice(0, input.header.length)).toEqual(input.rows[i]);
    expect(Number.isFinite(Number(r[input.header.length]))).toBe(true);
  });
  predictions = text;
});

test('downloads the same predictions as an Excel file', async () => {
  const [d] = await Promise.all([page.waitForEvent('download'), byId(page, 'download-xlsx').click()]);
  expect(d.suggestedFilename()).toMatch(/predictions\.xlsx$/);
  const chunks: Buffer[] = [];
  for await (const c of await d.createReadStream()) chunks.push(c as Buffer);
  const bytes = new Uint8Array(Buffer.concat(chunks));
  expect(String.fromCharCode(bytes[0]!, bytes[1]!)).toBe('PK');
  const files = unzipSync(bytes);
  const sheet = strFromU8(files['xl/worksheets/sheet1.xml']!);
  expect(sheet).toContain('<t>prediction</t>');
  expect(sheet).toContain('<t>likely from</t>');
  // One row of cells for the header and one for each of the 50 predicted rows.
  expect(sheet.match(/<row /g)).toHaveLength(51);
});

test('a fresh page loads the downloaded model file and predicts the same', async ({ browser, baseURL }) => {
  expect(modelFile).not.toBeNull();
  const fresh = await browser.newContext({ acceptDownloads: true });
  try {
    const p = await fresh.newPage();
    const freshProblems = watchPage(p, baseURL!);
    await p.goto('./');
    await byId(p, 'model-input').setInputFiles({
      name: modelFile!.name,
      mimeType: 'application/json',
      buffer: Buffer.from(modelFile!.text),
    });
    await expect(p.getByText('Using the model file')).toBeVisible();
    await expect(p.getByText(modelFile!.name)).toBeVisible();
    const text = await predict(p, housingNew(), 50);
    expect(text).toBe(predictions);
    expect(freshProblems, 'console errors, page errors or requests to other origins').toEqual([]);
  } finally {
    await fresh.close();
  }
});
