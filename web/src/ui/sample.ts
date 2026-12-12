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

const normal = (rnd: () => number): number => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());

const FLOWERS: [string, [number, number, number, number]][] = [
  ['daisy', [2.1, 0.9, 14, 5.2]],
  ['cornflower', [3.2, 1.1, 28, 7.6]],
  ['poppy', [4.6, 3.1, 8, 9.1]],
];

/** 240 invented flowers of three types, two of them easily mixed up. */
export function flowersCsv(): string {
  const rnd = random(11);
  const lines = ['petal_length_cm,petal_width_cm,petals,stem_mm,flower'];
  for (let i = 0; i < 240; i++) {
    const [name, [length, width, petals, stem]] = FLOWERS[Math.floor(rnd() * FLOWERS.length)]!;
    const grown = 1 + normal(rnd) * 0.16;
    const cell = (v: number, spread: number) => Math.max(0.1, v * grown * (1 + normal(rnd) * spread));
    lines.push(`${cell(length, 0.14).toFixed(1)},${cell(width, 0.2).toFixed(1)},${Math.max(4, Math.round(petals + normal(rnd) * petals * 0.2))},${cell(stem, 0.22).toFixed(1)},${name}`);
  }
  return lines.join('\n') + '\n';
}

/** Two years of an invented café's daily sales: a weekly rhythm, warm summers, slow growth and the odd offer. */
export function salesCsv(): string {
  const rnd = random(23);
  const lines = ['date,offer,sales'];
  const start = Date.UTC(2023, 0, 1);
  const week = [1.25, 0.82, 0.86, 0.94, 1.02, 1.2, 1.38];
  for (let i = 0; i < 730; i++) {
    const day = new Date(start + i * 86_400_000);
    const offer = rnd() < 0.12;
    const season = 1 + 0.16 * Math.sin((2 * Math.PI * (i - 100)) / 365);
    const sales = 640 * (1 + i / 2600) * season * week[day.getUTCDay()]! * (offer ? 1.22 : 1) * (1 + normal(rnd) * 0.05);
    lines.push(`${day.toISOString().slice(0, 10)},${offer ? 'yes' : 'no'},${sales.toFixed(2)}`);
  }
  return lines.join('\n') + '\n';
}

const csvOf = (text: string, name: string): File => new File([text], name, { type: 'text/csv' });

/** The examples on the first screen, one for each kind of question. */
export const EXAMPLES: { id: string; title: string; asks: string; file: () => File }[] = [
  { id: 'homes', title: 'House prices', asks: 'What is this home worth?', file: sampleFile },
  { id: 'flowers', title: 'Flower types', asks: 'Which flower is this?', file: () => csvOf(flowersCsv(), 'example-flowers.csv') },
  { id: 'sales', title: 'Café sales', asks: 'How much will we sell next week?', file: () => csvOf(salesCsv(), 'example-sales.csv') },
];
