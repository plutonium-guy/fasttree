// The row filter's database: DuckDB, loaded only when the person opens the filter. DuckDB runs in
// its own worker; this file is the page-side handle to it. It reads the file the person chose,
// keeps every cell as text, and writes the kept rows back out as CSV, which then goes through the
// page's normal CSV loading. Nothing here talks to the network beyond fetching DuckDB itself from
// this site.
import * as duckdb from '@duckdb/duckdb-wasm';
import workerUrl from '@duckdb/duckdb-wasm/dist/duckdb-browser-eh.worker.js?url';
import wasmUrl from '@duckdb/duckdb-wasm/dist/duckdb-eh.wasm?url';
import { csvHeaderLine, ident, numberExpr, type FilterColumn } from './conditions';

/** A problem the person can be told about in plain words. */
export class FilterError extends Error {}

export interface FilterSession {
  /** The columns as the filter sees them, fixed when the file was opened. */
  columns: FilterColumn[];
  /** Rows DuckDB read from the file. */
  total: number;
  /** What a column holds, to help the person fill in a condition. */
  values(column: string): Promise<ColumnValues>;
  /** How many rows the condition keeps. Rejects with FilterError when the condition is not valid. */
  count(where: string): Promise<number>;
  /** The kept rows as a CSV file's bytes, with the column names as the first line. */
  export(where: string): Promise<Uint8Array>;
  /** Where each kept row was among the file's data rows, from 0, in the order `export` writes them. */
  rows(where: string): Promise<Int32Array>;
}

export interface ColumnValues {
  /** Number columns: the smallest and largest value. */
  min: number | null;
  max: number | null;
  /** Text columns: the most common values, most common first. */
  common: string[];
}

/** Values offered for a text column. */
const COMMON_VALUES = 40;

interface Db {
  db: duckdb.AsyncDuckDB;
  conn: duckdb.AsyncDuckDBConnection;
}

let dbPromise: Promise<Db> | null = null;

async function start(): Promise<Db> {
  const worker = new Worker(workerUrl);
  try {
    const db = new duckdb.AsyncDuckDB(new duckdb.VoidLogger(), worker);
    await db.instantiate(wasmUrl);
    const conn = await db.connect();
    // Never fetch extensions: the page promises to contact no other site.
    await conn.query('SET autoinstall_known_extensions = false');
    await conn.query('SET autoload_known_extensions = false');
    // Text compares without regard to case, in the simple filter and in SQL the person writes.
    await conn.query("SET default_collation = 'nocase'");
    return { db, conn };
  } catch (e) {
    worker.terminate();
    throw e;
  }
}

function getDb(): Promise<Db> {
  if (!dbPromise) {
    dbPromise = start().catch((e: unknown) => {
      dbPromise = null; // let a later try start again
      throw new FilterError(
        `DuckDB, which the row filter and Parquet files need, could not start in this browser. Everything else still works. (${message(e)})`,
      );
    });
  }
  return dbPromise;
}

function message(e: unknown): string {
  const text = e instanceof Error ? e.message : String(e);
  // DuckDB messages carry a long tail; the first line says what is wrong.
  return (text.split('\n')[0] ?? text).trim();
}

const FILE = 'chosen.csv';
const OUT = 'kept.csv';
let opened: { file: File; session: FilterSession } | null = null;
let opening: Promise<unknown> = Promise.resolve();

/**
 * Loads `file` into DuckDB (once per file) and returns a session for filtering it.
 * `columns` are the file's columns in order, as the page knows them.
 */
export function openFilter(file: File, columns: FilterColumn[]): Promise<FilterSession> {
  // One at a time: the database holds a single file.
  const next = opening.then(
    () => open(file, columns),
    () => open(file, columns),
  );
  opening = next.catch(() => undefined);
  return next;
}

async function open(file: File, columns: FilterColumn[]): Promise<FilterSession> {
  if (opened && opened.file === file) return opened.session;
  opened = null;
  const { db, conn } = await getDb();
  try {
    await conn.query('DROP VIEW IF EXISTS typed');
    await conn.query('DROP TABLE IF EXISTS data');
    await db.dropFile(FILE).catch(() => null);
    await db.registerFileHandle(FILE, file, duckdb.DuckDBDataProtocol.BROWSER_FILEREADER, true);
    await conn.query(`CREATE TABLE data AS SELECT * FROM read_csv('${FILE}', header = true, all_varchar = true)`);
  } catch (e) {
    throw new FilterError(`The filter tool could not read this file. You can still train on all rows. (${message(e)})`);
  }

  const described = await conn.query('DESCRIBE data');
  const names = described.toArray().map((r) => String((r as { column_name: unknown }).column_name));
  if (names.length !== columns.length) {
    throw new FilterError(
      'The filter tool reads the columns of this file differently from the rest of the page, so it cannot be used on it. You can still train on all rows.',
    );
  }

  // A view with the page's own column names: number columns as numbers, the rest as text.
  const exprs = columns.map((c, i) => {
    const source = names[i] ?? c.name;
    const expr = c.numeric ? numberExpr(source, c.decimalComma === true) : ident(source);
    return `${expr} AS ${ident(c.name)}`;
  });
  try {
    await conn.query(`CREATE VIEW typed AS SELECT rowid AS "__row", ${exprs.join(', ')} FROM data`);
  } catch (e) {
    throw new FilterError(
      `The filter tool cannot be used on this file's column names. You can still train on all rows. (${message(e)})`,
    );
  }

  const total = await scalar(conn, 'SELECT count(*)::DOUBLE AS n FROM data');
  const header = new TextEncoder().encode(csvHeaderLine(columns.map((c) => c.name)));
  const kept = (where: string) => `SELECT "__row" FROM typed WHERE (${where})`;

  const known = new Map<string, Promise<ColumnValues>>();
  const lookUp = async (c: FilterColumn): Promise<ColumnValues> => {
    const id = ident(c.name);
    if (c.numeric) {
      const row = (await conn.query(`SELECT min(${id})::DOUBLE AS a, max(${id})::DOUBLE AS b FROM typed`)).toArray()[0] as { a: unknown; b: unknown } | undefined;
      const num = (v: unknown) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Number(v));
      return { min: num(row?.a), max: num(row?.b), common: [] };
    }
    const rows = (await conn.query(
      `SELECT trim(${id}) AS v, count(*) AS n FROM typed WHERE ${id} IS NOT NULL AND trim(${id}) <> '' GROUP BY 1 ORDER BY n DESC, v LIMIT ${COMMON_VALUES}`,
    )).toArray() as { v: unknown }[];
    return { min: null, max: null, common: rows.map((r) => String(r.v)) };
  };

  const session: FilterSession = {
    columns,
    total,
    values(name) {
      const column = columns.find((c) => c.name === name);
      if (!column) return Promise.resolve({ min: null, max: null, common: [] });
      let p = known.get(name);
      if (!p) {
        p = lookUp(column).catch(() => ({ min: null, max: null, common: [] }));
        known.set(name, p);
      }
      return p;
    },
    async count(where) {
      try {
        return await scalar(conn, `SELECT count(*)::DOUBLE AS n FROM (${kept(where)})`);
      } catch (e) {
        throw new FilterError(message(e));
      }
    },
    async export(where) {
      try {
        await conn.query(
          `COPY (SELECT * FROM data WHERE rowid IN (${kept(where)}) ORDER BY rowid) TO '${OUT}' (FORMAT CSV, HEADER false)`,
        );
        const body = await db.copyFileToBuffer(OUT);
        await db.dropFile(OUT).catch(() => null);
        const all = new Uint8Array(header.length + body.length);
        all.set(header, 0);
        all.set(body, header.length);
        return all;
      } catch (e) {
        throw new FilterError(message(e));
      }
    },
    async rows(where) {
      try {
        const kept = (await conn.query(`SELECT "__row"::INTEGER AS r FROM typed WHERE (${where}) ORDER BY "__row"`)).toArray() as { r: unknown }[];
        return Int32Array.from(kept, (x) => Number(x.r));
      } catch (e) {
        throw new FilterError(message(e));
      }
    },
  };
  opened = { file, session };
  return session;
}

async function scalar(conn: duckdb.AsyncDuckDBConnection, sql: string): Promise<number> {
  const table = await conn.query(sql);
  const row = table.toArray()[0] as { n: unknown } | undefined;
  return Number(row?.n ?? 0);
}

let parquetLoaded = false;
const PARQUET_IN = 'chosen.parquet';
const PARQUET_OUT = 'from-parquet.csv';

/** A Parquet file's rows as CSV bytes, column names first. */
export function parquetToCsv(file: File): Promise<Uint8Array> {
  const run = async (): Promise<Uint8Array> => {
    const { db, conn } = await getDb();
    try {
      // DuckDB's Parquet reader is an add-on. It is served by this site (never DuckDB's own server).
      if (!parquetLoaded) {
        const repository = new URL('./duckdb', document.baseURI).href;
        await conn.query(`SET custom_extension_repository = '${repository.replace(/'/g, "''")}'`);
        await conn.query('LOAD parquet');
        parquetLoaded = true;
      }
      await db.dropFile(PARQUET_IN).catch(() => null);
      await db.registerFileHandle(PARQUET_IN, file, duckdb.DuckDBDataProtocol.BROWSER_FILEREADER, true);
      await conn.query(`COPY (SELECT * FROM read_parquet('${PARQUET_IN}')) TO '${PARQUET_OUT}' (FORMAT CSV, HEADER true)`);
      const bytes = await db.copyFileToBuffer(PARQUET_OUT);
      await db.dropFile(PARQUET_OUT).catch(() => null);
      await db.dropFile(PARQUET_IN).catch(() => null);
      return bytes;
    } catch (e) {
      throw new FilterError(`This Parquet file could not be read. (${message(e)})`);
    }
  };
  // One at a time, with the filter: the database is shared.
  const next = opening.then(run, run);
  opening = next.catch(() => undefined);
  return next;
}

export interface JoinSession {
  base: string[];
  other: string[];
  /** The pair of columns that match best, or null when nothing matches. */
  suggested: { base: string; other: string } | null;
  /** How many rows of the first file find something in the second, and whether a row can find several. */
  look(base: string, other: string): Promise<{ matched: number; total: number; several: boolean }>;
  /** The first file's rows with the second file's columns added, as CSV bytes. */
  join(base: string, other: string): Promise<Uint8Array>;
}

const JOIN_OUT = 'joined.csv';

/**
 * Opens two files for joining. Every row of the first is kept once; where the second file has
 * several rows for it, they are summed up: how many, totals and averages of numbers, the latest
 * date, the most common text.
 */
export function openJoin(base: File, other: File): Promise<JoinSession> {
  const run = async (): Promise<JoinSession> => {
    const { db, conn } = await getDb();
    const read = async (file: File, table: string): Promise<string[]> => {
      const name = `${table}.csv`;
      await db.dropFile(name).catch(() => null);
      await db.registerFileHandle(name, file, duckdb.DuckDBDataProtocol.BROWSER_FILEREADER, true);
      await conn.query(`CREATE OR REPLACE TABLE ${table} AS SELECT * FROM read_csv('${name}', header = true, all_varchar = true)`);
      await db.dropFile(name).catch(() => null);
      return (await conn.query(`DESCRIBE ${table}`)).toArray().map((r) => String((r as { column_name: unknown }).column_name));
    };
    let names: [string[], string[]];
    try {
      names = [await read(base, 'join_a'), await read(other, 'join_b')];
    } catch (e) {
      throw new FilterError(`The two files could not be read together. (${message(e)})`);
    }
    const [a, b] = names;
    const keyOf = (side: string, c: string) => `nullif(lower(trim(${side}.${ident(c)})), '')`;

    const look: JoinSession['look'] = async (ka, kb) => {
      const total = await scalar(conn, 'SELECT count(*)::DOUBLE AS n FROM join_a');
      const matched = await scalar(conn, `SELECT count(*)::DOUBLE AS n FROM join_a a WHERE ${keyOf('a', ka)} IN (SELECT ${keyOf('b', kb)} FROM join_b b WHERE ${keyOf('b', kb)} IS NOT NULL)`);
      const most = await scalar(conn, `SELECT coalesce(max(c), 0)::DOUBLE AS n FROM (SELECT count(*) AS c FROM join_b b WHERE ${keyOf('b', kb)} IS NOT NULL GROUP BY ${keyOf('b', kb)})`);
      return { matched, total, several: most > 1 };
    };

    // Columns of the same name first, then any pair of columns that look like keys.
    const plain = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');
    const pairs = a.flatMap((x) => b.filter((y) => plain(x) === plain(y)).map((y) => [x, y] as const));
    const keyish = (s: string) => /(id|code|key|no|number|name|email)$/i.test(s.trim());
    if (pairs.length === 0) for (const x of a.filter(keyish).slice(0, 5)) for (const y of b.filter(keyish).slice(0, 5)) pairs.push([x, y]);
    let suggested: JoinSession['suggested'] = null;
    let best = 0;
    for (const [x, y] of pairs.slice(0, 12)) {
      const found = await look(x, y);
      // A column that tells the rows of the first file apart makes the better key.
      const distinct = await scalar(conn, `SELECT count(DISTINCT ${ident(x)})::DOUBLE AS n FROM join_a`);
      const score = (found.matched / Math.max(1, found.total)) * Math.sqrt(distinct);
      if (score > best) {
        best = score;
        suggested = { base: x, other: y };
      }
    }

    return {
      base: a, other: b, suggested, look,
      async join(ka, kb) {
        try {
          const { several } = await look(ka, kb);
          const used = new Set(a.map((x) => x.toLowerCase()));
          const named = (want: string): string => {
            let name = want;
            for (let i = 2; used.has(name.toLowerCase()); i++) name = `${want} ${i}`;
            used.add(name.toLowerCase());
            return ident(name);
          };
          const parts: string[] = [];
          const outer: string[] = [];
          const add = (expr: string, want: string, zero = false): void => {
            const name = named(want);
            parts.push(`${expr} AS ${name}`);
            outer.push(zero ? `coalesce(j.${name}, 0) AS ${name}` : `j.${name}`);
          };
          if (several) add('count(*)', `rows in ${other.name.replace(/\.[^.]+$/, '')}`, true);
          for (const c of b) {
            if (c === kb) continue;
            const id = `b.${ident(c)}`;
            if (!several) {
              add(`any_value(${id})`, c);
              continue;
            }
            const share = (cast: string) => scalar(conn, `SELECT coalesce(count(${cast}) / nullif(count(nullif(trim(${id}), '')), 0), 0)::DOUBLE AS n FROM join_b b`);
            // `3,5` and `1.234,50` end in a comma and other than three digits: a decimal comma.
            const comma = (await scalar(conn, `SELECT count(*)::DOUBLE AS n FROM join_b b WHERE regexp_matches(trim(${id}), '^[^a-zA-Z]*,(\\d{1,2}|\\d{4,})$')`)) > 0;
            const number = numberExpr(c, comma).replaceAll(ident(c), id);
            if ((await share(number)) >= 0.95) {
              add(`round(sum(${number}), 6)`, `${c} (total)`);
              add(`round(avg(${number}), 6)`, `${c} (average)`);
            } else if ((await share(`try_cast(${id} AS DATE)`)) >= 0.95) add(`max(try_cast(${id} AS DATE))`, `${c} (latest)`);
            else add(`mode(${id})`, `${c} (most common)`);
          }
          const cols = [...a.map((x) => `a.${ident(x)}`), ...outer].join(', ');
          await conn.query(
            `COPY (SELECT ${cols} FROM (SELECT *, rowid AS "__at" FROM join_a) a LEFT JOIN (SELECT ${keyOf('b', kb)} AS "__key"${parts.length ? ', ' : ''}${parts.join(', ')} FROM join_b b WHERE ${keyOf('b', kb)} IS NOT NULL GROUP BY 1) j ON ${keyOf('a', ka)} = j."__key" ORDER BY a."__at") TO '${JOIN_OUT}' (FORMAT CSV, HEADER true)`,
          );
          const bytes = await db.copyFileToBuffer(JOIN_OUT);
          await db.dropFile(JOIN_OUT).catch(() => null);
          return bytes;
        } catch (e) {
          throw new FilterError(`The files could not be joined. (${message(e)})`);
        }
      },
    };
  };
  const next = opening.then(run, run);
  opening = next.catch(() => undefined);
  return next;
}
