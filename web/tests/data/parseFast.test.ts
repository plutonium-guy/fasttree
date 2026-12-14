import { describe, it, expect } from 'vitest';
import { isMissing, parseNumber } from '../../src/data/detect';

// The rules as they were before the quick paths: the quick paths must answer exactly the same.
const MISSING = new Set(['', 'na', 'n/a', 'nan', 'null', 'none']);
const slowMissing = (cell: string) => MISSING.has(cell.trim().toLowerCase());
const NUM_RE = /^([+-]?)([$€£₹¥]?)([+-]?)(?:([1-9]\d{0,2}(?:,\d{3})+(?:\.\d*)?)|((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))(%?)$/;
function slowNumber(cell: string): number {
  if (slowMissing(cell)) return NaN;
  const m = NUM_RE.exec(cell.trim());
  if (!m) return NaN;
  const [, sign1 = '', currency = '', sign2 = '', grouped, plain, percent = ''] = m;
  if (sign1 && sign2) return NaN;
  if (currency && percent) return NaN;
  const body = grouped !== undefined ? grouped.replace(/,/g, '') : (plain ?? '');
  const v = Number((sign1 || sign2) + body);
  return Number.isFinite(v) ? v : NaN;
}

const EDGES = [
  '', ' ', '0', '-0', '+0', '00', '007', '1.', '.5', '-.5', '+.5', '.', '-', '+', '+-1', '--1', '1..2', '1.2.3',
  '12', '-3.5', ' 12 ', '12 ', '\t7', '1e5', '1E-3', '0x10', '0b1', '0o7', 'Infinity', '-Infinity', 'NaN', 'nan', 'NA',
  ' n/a ', 'None', 'NULL', 'null ', 'Lyon', 'Paris', 'abcde', '1,234', '1,234.5', '$5', '-$5', '45%', '5,5', ' 12',
  '12 ', '١٢', '9'.repeat(400), `${'9'.repeat(400)}.5`, '﻿1', '1\n', 'n a',
];

describe('quick paths of isMissing and parseNumber', () => {
  it('answer like the full rules on awkward cells', () => {
    for (const c of EDGES) {
      expect(isMissing(c), JSON.stringify(c)).toBe(slowMissing(c));
      expect(Object.is(parseNumber(c), slowNumber(c)), JSON.stringify(c)).toBe(true);
    }
  });

  it('answer like the full rules on many made-up cells', () => {
    const alphabet = '0123456789.-+eE, $%na\t';
    let a = 11;
    const rnd = () => { a = (Math.imul(a, 1103515245) + 12345) >>> 0; return a / 4294967296; };
    for (let i = 0; i < 50_000; i++) {
      let c = '';
      const len = Math.floor(rnd() * 7);
      for (let k = 0; k < len; k++) c += alphabet[Math.floor(rnd() * alphabet.length)];
      expect(isMissing(c), JSON.stringify(c)).toBe(slowMissing(c));
      expect(Object.is(parseNumber(c), slowNumber(c)), JSON.stringify(c)).toBe(true);
    }
  });
});
