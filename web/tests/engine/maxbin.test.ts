import { describe, it, expect } from 'vitest';
import { loadEngine } from '../../src/engine/engine';
import { DEFAULTS, engineParams } from '../../src/tuner/spaces';

describe('LightGBM max_bin', () => {
  it('changes the bins of datasets made after it, and setMaxBin(0) restores the default', async () => {
    const engine = await loadEngine();
    const rows = 2000, cols = 2;
    const x = new Float32Array(rows * cols).map((_, i) => ((i * 2654435761) % 10007) / 10007);
    const y = Float32Array.from({ length: rows }, (_, r) => x[r * cols]! * 3);
    const dump = (bins: number) => {
      engine.setMaxBin(bins);
      const ds = engine.createDataset('lightgbm', x, rows, cols, y, []);
      engine.setMaxBin(0);
      const b = engine.createBooster('lightgbm', ds, engineParams('lightgbm', 'regression', 0, { ...DEFAULTS.lightgbm, max_bin: bins || 255 }, 1));
      for (let i = 0; i < 5; i++) b.update();
      const text = b.save();
      b.free();
      ds.free();
      return text;
    };
    const t63 = dump(63), t255 = dump(0);
    const thresholds = (t: string) => new Set(t.split('\n').filter((l) => l.startsWith('threshold=')).flatMap((l) => l.slice(10).split(' '))).size;
    expect(thresholds(t63)).toBeLessThan(thresholds(t255));
    expect(dump(0)).toBe(t255);
  });
});
