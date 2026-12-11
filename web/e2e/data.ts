// Test data for the browser end-to-end tests, generated from a fixed seed so every run sees the same files.
import { Rng } from '../src/tuner/rng';

export interface CsvFile {
  name: string;
  mimeType: string;
  buffer: Buffer;
}

export function csvFile(name: string, header: string[], rows: string[][]): CsvFile {
  const text = [header, ...rows].map((r) => r.join(',')).join('\n') + '\n';
  return { name, mimeType: 'text/csv', buffer: Buffer.from(text) };
}

const CITIES = ['Oslo', 'Lima', 'Pune', 'Kyiv'];
const CITY_PREMIUM: Record<string, number> = { Oslo: 90, Lima: 20, Pune: 0, Kyiv: 40 };

/**
 * House prices: `id` (unique text), `size` (float), `rooms` (1–6), `city` (4 values, about 3% empty),
 * `price` (depends on the others plus noise). 600 rows.
 */
export function housingTrain(): CsvFile {
  const rng = new Rng(11);
  const rows: string[][] = [];
  for (let i = 0; i < 600; i++) {
    const size = 30 + rng.next() * 170;
    const rooms = 1 + rng.int(6);
    const city = rng.next() < 0.03 ? '' : CITIES[rng.int(4)]!;
    const price = 50 + 1.8 * size + 12 * rooms + (CITY_PREMIUM[city] ?? 30) + rng.normal() * 15;
    rows.push([`h${String(i).padStart(4, '0')}`, size.toFixed(2), String(rooms), city, price.toFixed(1)]);
  }
  return csvFile('train.csv', ['id', 'size', 'rooms', 'city', 'price'], rows);
}

/**
 * 50 new houses to predict: the feature columns in a different order, no `price`, one extra column the
 * model never saw (`note`), and exactly one row whose city was not in training.
 */
export function housingNew(): CsvFile {
  const rng = new Rng(12);
  const rows: string[][] = [];
  for (let i = 0; i < 50; i++) {
    const size = 30 + rng.next() * 170;
    const rooms = 1 + rng.int(6);
    const city = i === 17 ? 'Quito' : CITIES[rng.int(4)]!;
    rows.push([city, `n${i}`, String(rooms), `listing-${i}`, size.toFixed(2)]);
  }
  return csvFile('new.csv', ['city', 'id', 'rooms', 'note', 'size'], rows);
}

/** Customer churn (`yes`/`no`) from two numbers and a city. */
export function churn(name: string, n: number, seed: number, withTarget: boolean): CsvFile {
  const rng = new Rng(seed);
  const rows: string[][] = [];
  for (let i = 0; i < n; i++) {
    const a = rng.next() * 10;
    const b = rng.next() * 5;
    const city = CITIES[rng.int(4)]!;
    const score = a - 2 * b + (city === 'Oslo' ? 3 : 0) + rng.normal();
    const row = [a.toFixed(3), b.toFixed(3), city];
    if (withTarget) row.push(score > 0 ? 'yes' : 'no');
    rows.push(row);
  }
  return csvFile(name, withTarget ? ['a', 'b', 'city', 'churn'] : ['a', 'b', 'city'], rows);
}

/** Three text classes (`low`, `mid`, `high`) from two numbers and a colour. */
export function grades(name: string, n: number, seed: number, withTarget: boolean): CsvFile {
  const rng = new Rng(seed);
  const COLOURS = ['red', 'green', 'blue'];
  const rows: string[][] = [];
  for (let i = 0; i < n; i++) {
    const x = rng.next() * 10;
    const y = rng.next() * 10;
    const colour = COLOURS[rng.int(3)]!;
    const s = x + 0.5 * y + (colour === 'blue' ? 2 : 0) + rng.normal() * 0.7;
    const row = [x.toFixed(3), y.toFixed(3), colour];
    if (withTarget) row.push(s < 5.5 ? 'low' : s < 9 ? 'mid' : 'high');
    rows.push(row);
  }
  return csvFile(name, withTarget ? ['x', 'y', 'colour', 'grade'] : ['x', 'y', 'colour'], rows);
}

/** Splits CSV text the app produced. The test data holds no quotes or commas inside fields. */
export function parseCsv(text: string): { header: string[]; rows: string[][] } {
  const lines = text.replace(/\n$/, '').split(/\r?\n/);
  const [head = '', ...rest] = lines;
  return { header: head.split(','), rows: rest.map((l) => l.split(',')) };
}
