import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    include: ['scripts/**/*.test.ts'],
    exclude: ['scripts/profile.test.ts'],
    testTimeout: 600_000,
    hookTimeout: 120_000,
  },
});
