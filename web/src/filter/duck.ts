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
  /** How many rows the condition keeps. Rejects with FilterError when the condition is not valid. */
  count(where: string): Promise<number>;
  /** The kept rows as a CSV file's bytes, with the column names as the first line. */
  export(where: string): Promise<Uint8Array>;
}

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
        `The filter tool could not start in this browser. You can still train on all rows. (${message(e)})`,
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
    const expr = c.numeric ? numberExpr(source) : ident(source);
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

  const session: FilterSession = {
    columns,
    total,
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
