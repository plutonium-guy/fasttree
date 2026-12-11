import { describe, expect, it } from 'vitest';
import {
  conditionSql,
  csvHeaderLine,
  describeConditions,
  ident,
  literal,
  numberExpr,
  opsFor,
  typedNumber,
  whereSql,
  type FilterColumn,
} from '../../src/filter/conditions';

const COLUMNS: FilterColumn[] = [
  { name: 'price', numeric: true },
  { name: 'city', numeric: false },
  { name: 'odd "name"', numeric: false },
];

describe('SQL pieces', () => {
  it('quotes names and text so nothing in them can end the quote', () => {
    expect(ident('odd "name"')).toBe('"odd ""name"""');
    expect(literal("O'Brien")).toBe("'O''Brien'");
  });

  it('reads a text column as a number without currency signs, commas or %', () => {
    expect(numberExpr('price')).toBe(`TRY_CAST(regexp_replace("price", '[$€£₹¥,%\\s]', '', 'g') AS DOUBLE)`);
  });

  it('reads the number the person typed the same way', () => {
    expect(typedNumber('$1,200')).toBe(1200);
    expect(typedNumber(' 45% ')).toBe(45);
    expect(typedNumber('-0.5')).toBe(-0.5);
    expect(typedNumber('')).toBeNull();
    expect(typedNumber('lots')).toBeNull();
    expect(typedNumber('1e999')).toBeNull();
  });
});

describe('conditionSql', () => {
  it('compares number columns as numbers', () => {
    expect(conditionSql({ column: 'price', op: 'gt', value: '1,000' }, COLUMNS)).toBe('"price" > 1000');
    expect(conditionSql({ column: 'price', op: 'le', value: '5' }, COLUMNS)).toBe('"price" <= 5');
    expect(conditionSql({ column: 'price', op: 'eq', value: '5' }, COLUMNS)).toBe('"price" = 5');
  });

  it('"is not" keeps the rows where the cell is empty', () => {
    expect(conditionSql({ column: 'price', op: 'ne', value: '5' }, COLUMNS)).toBe('("price" IS NULL OR "price" <> 5)');
    expect(conditionSql({ column: 'city', op: 'ne', value: 'Oslo' }, COLUMNS)).toBe(
      `("city" IS NULL OR lower(trim("city")) <> 'oslo')`,
    );
  });

  it('compares text without regard to capitals or spaces around it', () => {
    expect(conditionSql({ column: 'city', op: 'eq', value: ' Oslo ' }, COLUMNS)).toBe(`lower(trim("city")) = 'oslo'`);
    expect(conditionSql({ column: 'city', op: 'contains', value: "o'" }, COLUMNS)).toBe(`contains(lower(trim("city")), 'o''')`);
    expect(conditionSql({ column: 'odd "name"', op: 'notContains', value: 'x' }, COLUMNS)).toBe(
      `("odd ""name""" IS NULL OR NOT contains(lower(trim("odd ""name""")), 'x'))`,
    );
  });

  it('treats the words training treats as missing as empty', () => {
    expect(conditionSql({ column: 'city', op: 'empty', value: '' }, COLUMNS)).toBe(
      `("city" IS NULL OR lower(trim("city")) IN ('', 'na', 'n/a', 'nan', 'null', 'none'))`,
    );
    expect(conditionSql({ column: 'price', op: 'notEmpty', value: 'ignored' }, COLUMNS)).toBe('"price" IS NOT NULL');
  });

  it('is null while incomplete or impossible', () => {
    expect(conditionSql({ column: 'price', op: 'gt', value: '' }, COLUMNS)).toBeNull();
    expect(conditionSql({ column: 'price', op: 'gt', value: 'many' }, COLUMNS)).toBeNull();
    expect(conditionSql({ column: 'city', op: 'eq', value: '  ' }, COLUMNS)).toBeNull();
    expect(conditionSql({ column: 'city', op: 'gt', value: 'a' }, COLUMNS)).toBeNull();
    expect(conditionSql({ column: 'price', op: 'contains', value: '1' }, COLUMNS)).toBeNull();
    expect(conditionSql({ column: 'gone', op: 'eq', value: '1' }, COLUMNS)).toBeNull();
  });

  it('offers each kind of column only its own comparisons', () => {
    expect(opsFor(COLUMNS[0]!)).toContain('gt');
    expect(opsFor(COLUMNS[0]!)).not.toContain('contains');
    expect(opsFor(COLUMNS[1]!)).toContain('contains');
    expect(opsFor(COLUMNS[1]!)).not.toContain('gt');
  });
});

describe('whereSql and describeConditions', () => {
  const conditions = [
    { column: 'city', op: 'eq' as const, value: 'Oslo' },
    { column: 'price', op: 'gt' as const, value: '' }, // not filled in yet
    { column: 'price', op: 'lt' as const, value: '900' },
    { column: 'city', op: 'notEmpty' as const, value: '' },
  ];

  it('joins the complete conditions and leaves out the rest', () => {
    expect(whereSql(conditions, COLUMNS, 'all')).toBe(
      `lower(trim("city")) = 'oslo' AND "price" < 900 AND ("city" IS NOT NULL AND lower(trim("city")) NOT IN ('', 'na', 'n/a', 'nan', 'null', 'none'))`,
    );
    expect(whereSql(conditions.slice(0, 3), COLUMNS, 'any')).toBe(`lower(trim("city")) = 'oslo' OR "price" < 900`);
    expect(whereSql([conditions[1]!], COLUMNS, 'all')).toBeNull();
    expect(whereSql([], COLUMNS, 'all')).toBeNull();
  });

  it('says the same thing in plain words', () => {
    expect(describeConditions(conditions, COLUMNS, 'all')).toBe('city is Oslo and price is less than 900 and city is not empty');
    expect(describeConditions(conditions.slice(0, 3), COLUMNS, 'any')).toBe('city is Oslo or price is less than 900');
  });
});

describe('csvHeaderLine', () => {
  it('quotes only the names that need it', () => {
    expect(csvHeaderLine(['a', 'b c', 'd,e', 'f"g', ' h'])).toBe('a,b c,"d,e","f""g"," h"\n');
  });
});

describe('decimal-comma columns', () => {
  it('read typed numbers the way the column writes them', () => {
    const cols = [{ name: 'size', numeric: true, decimalComma: true }];
    expect(conditionSql({ column: 'size', op: 'gt', value: '3,5' }, cols)).toBe('"size" > 3.5');
    expect(conditionSql({ column: 'size', op: 'gt', value: '1.234,5' }, cols)).toBe('"size" > 1234.5');
    expect(conditionSql({ column: 'size', op: 'gt', value: '3,5' }, [{ name: 'size', numeric: true }])).toBe('"size" > 35');
  });
});
