import { defineConfig, devices } from '@playwright/test';

// The production build, served under the same sub-path GitHub Pages uses. The site is built with
// relative URLs (`base: './'`), so this also checks that nothing assumes it lives at the server root.
const PORT = 4793;
const BASE_URL = `http://localhost:${PORT}/fasttree/`;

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
