// Row numbers and IDs are not learned from unless the person asks for it.
import { describe, expect, it } from 'vitest';
import type { Table } from '../../src/data/csv';
import { detectColumns } from '../../src/data/detect';

const kindOf = (name: string, cells: number[]) => detectColumns({ headers: [name], columns: [cells.map(String)], rows: cells.length } as Table)[0]!.kind;
const count = (n: number, from = 1) => Array.from({ length: n }, (_, i) => from + i);

describe('row numbers', () => {
  it('leaves out a count of the rows, whatever its name', () => {
    expect(kindOf('Id', count(150))).toBe('skip');
    expect(kindOf('n', count(150))).toBe('skip');
    expect(kindOf('n', count(150, 0))).toBe('skip');
  });
  it('leaves out a different whole number on every row when the name says ID', () => {
    const mixed = count(100).map((i) => 1000 + ((i * 37) % 101));
    for (const name of ['customer_id', 'customerId', 'ID', 'Unnamed: 0']) expect(kindOf(name, mixed)).toBe('skip');
    expect(kindOf('price', mixed)).toBe('numeric');
    expect(kindOf('grid', mixed)).toBe('numeric');
  });
  it('keeps years, repeated IDs and short lists', () => {
    expect(kindOf('year', count(40, 1980))).toBe('numeric');
    expect(kindOf('shop id', count(100).map((i) => i % 30))).toBe('numeric');
    expect(kindOf('n', count(12))).toBe('numeric');
  });
});
