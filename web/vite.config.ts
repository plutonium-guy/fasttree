import { defineConfig } from 'vitest/config';
import preact from '@preact/preset-vite';

export default defineConfig({
  // Relative asset URLs, so the built site works from any sub-path (e.g. GitHub Pages /fasttree/).
  base: './',
  plugins: [preact()],
  worker: { format: 'es' },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    passWithNoTests: true,
  },
});
