import { defineConfig } from 'vitest/config';
import preact from '@preact/preset-vite';
import { readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Plugin } from 'vite';

/**
 * Lists the built files the page stores for use without a connection (dist/offline.json).
 * DuckDB is left out: it is large and only fetched when the filter is opened; it is stored then.
 */
function offlineList(): Plugin {
  let outDir = 'dist';
  return {
    name: 'fasttree-offline-list',
    apply: 'build',
    configResolved(config) {
      outDir = config.build.outDir;
    },
    closeBundle() {
      let assets: string[];
      try {
        assets = readdirSync(join(outDir, 'assets'));
      } catch {
        return; // a worker sub-build: nothing to list yet
      }
      const files = assets.filter((f) => !/duckdb/i.test(f)).map((f) => `./assets/${f}`);
      writeFileSync(join(outDir, 'offline.json'), JSON.stringify(['./', './index.html', ...files]));
    },
  };
}

/** The headers that let the page use threads (see public/sw.js, which adds them on a static host). */
const ISOLATED = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

export default defineConfig({
  server: { headers: ISOLATED },
  preview: { headers: ISOLATED },
  // Relative asset URLs, so the built site works from any sub-path (e.g. GitHub Pages /fasttree/).
  base: './',
  plugins: [preact(), offlineList()],
  worker: { format: 'es' },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    passWithNoTests: true,
  },
});
