// Made-up example data, so someone can try the page without a file of their own.

/** A small repeatable random source (mulberry32). */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const CITIES: [string, number][] = [
  ['Porto', 2100],
  ['Leeds', 2600],
  ['Lyon', 3400],
  ['Turin', 1900],
];

export const SAMPLE_NAME = 'example-homes.csv';
export const SAMPLE_ROWS = 500;

/** 500 invented home sales: the price depends on the other columns, plus noise. */
export function sampleCsv(): string {
  const rnd = random(7);
  const lines = ['size_m2,rooms,city,age_years,garden,price'];
  for (let i = 0; i < SAMPLE_ROWS; i++) {
    const size = Math.round(35 + rnd() * 165);
    const rooms = Math.max(1, Math.min(7, Math.round(size / 32 + (rnd() - 0.5) * 2)));
    const [city, perM2] = CITIES[Math.floor(rnd() * CITIES.length)]!;
    const age = Math.round(rnd() * 90);
    const garden = rnd() < 0.35;
    const noise = 1 + (rnd() + rnd() + rnd() - 1.5) * 0.12;
    const price = (size * perM2 * (1 - age * 0.003) + rooms * 4000 + (garden ? 22000 : 0)) * noise;
    lines.push(`${size},${rooms},${city},${age},${garden ? 'yes' : 'no'},${Math.round(price / 100) * 100}`);
  }
  return lines.join('\n') + '\n';
}

export function sampleFile(): File {
  return new File([sampleCsv()], SAMPLE_NAME, { type: 'text/csv' });
}
