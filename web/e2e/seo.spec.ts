// What search engines and link previews are given.
import { expect, test } from './helpers';
import { GUIDES } from '../src/ui/guides';

const SITE = 'https://plutonium-guy.github.io/fasttree/';

test('the first page says what it is before any script runs, and the app takes its place', async ({ page }) => {
  const html = await (await page.request.get('./')).text();
  expect(html).toContain('<h1>Predict any column of your spreadsheet.</h1>');
  expect(html).toContain(`<link rel="canonical" href="${SITE}" />`);
  await page.goto('./');
  await expect(page.locator('h1')).toHaveCount(1);
  await expect(page.locator('.plain-start')).toHaveCount(0);
  for (const g of GUIDES) await expect(page.locator(`.guides a[href="${g.href}"]`)).toHaveText(g.title);
});

test('every page in the sitemap is there, described once, and links back', async ({ page }) => {
  const map = await (await page.request.get('./sitemap.xml')).text();
  const urls = [...map.matchAll(/<loc>([^<]+)/g)].map((m) => m[1]!);
  expect(urls).toEqual([SITE, ...GUIDES.map((g) => new URL(g.href, SITE).href)]);
  const seen = new Set<string>();
  for (const url of urls) {
    const res = await page.goto(`./${url.slice(SITE.length)}`);
    expect(res!.status()).toBe(200);
    await expect(page.locator('link[rel=canonical]')).toHaveAttribute('href', url);
    const description = (await page.locator('meta[name=description]').getAttribute('content'))!;
    expect(description.length).toBeLessThanOrEqual(160);
    seen.add(description).add(await page.title());
    JSON.parse((await page.locator('script[type="application/ld+json"]').textContent())!);
    await expect(page.locator('h1')).toHaveCount(1);
  }
  expect(seen.size).toBe(urls.length * 2);
  await page.locator('a.go').click();
  await expect(page.getByTestId('csv-input')).toBeAttached();
  expect((await page.request.get('./share.png')).headers()['content-type']).toBe('image/png');
});
