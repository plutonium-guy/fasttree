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
