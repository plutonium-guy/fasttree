import { mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { defineConfig, devices } from '@playwright/test';

// The production build, served under the same sub-path GitHub Pages uses. The site is built with
// relative URLs (`base: './'`), so this also checks that nothing assumes it lives at the server root.
const PORT = 4793;
const BASE_URL = `http://localhost:${PORT}/fasttree/`;

// Firefox keeps its profile list in a per-user application-data folder
// (~/Library/Application Support/Firefox on macOS). Where that folder cannot be created, Firefox exits
// at launch with "Could not find profile folder.". Pointing it at a private folder avoids the
// dependency on the user's own Firefox data altogether; Playwright still passes its own -profile.
const firefoxAppData = join(tmpdir(), 'fasttree-e2e-firefox-appdata');
mkdirSync(firefoxAppData, { recursive: true });

export default defineConfig({
  testDir: './e2e',
  outputDir: './test-results',
  // Each training takes about 30 s of tuning plus a refit; give it room, also on a busy machine.
  timeout: 240_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 4,
  forbidOnly: !!process.env.CI,
  retries: 0,
  reporter: [['list']],
  use: {
    baseURL: BASE_URL,
    acceptDownloads: true,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
    {
      name: 'firefox',
      use: {
        ...devices['Desktop Firefox'],
        launchOptions: {
          env: { ...(process.env as Record<string, string>), MOZ_APP_DATA: firefoxAppData, MOZ_LOCAL_APP_DATA: firefoxAppData },
        },
      },
    },
    { name: 'webkit', use: { ...devices['Desktop Safari'] } },
  ],
  webServer: {
    command: `npm run build && npx vite preview --base /fasttree/ --port ${PORT} --strictPort`,
    url: BASE_URL,
    reuseExistingServer: false,
    timeout: 180_000,
    stdout: 'ignore',
    stderr: 'pipe',
  },
});
