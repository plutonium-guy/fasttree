// Keeps the data and the trained models in this browser's own storage (IndexedDB), so a reload
// or a closed tab does not lose them. Nothing is sent anywhere; "Start over" deletes it.
import type { SavedSession } from './state';

const DB = 'fasttree';
const STORE = 'session';
const KEY = 'last';
/** Larger data is not kept: storing it would be slow and may not fit. */
export const MAX_SAVED_BYTES = 100 * 1024 * 1024;

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('storage is not available'));
  });
}

async function withStore<T>(mode: IDBTransactionMode, work: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = work(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(req.result);
      tx.onerror = () => reject(tx.error ?? new Error('storage failed'));
      tx.onabort = () => reject(tx.error ?? new Error('storage failed'));
    });
  } finally {
    db.close();
  }
}

/** A file as plain bytes: some browsers (Safari in a private window) cannot store File objects. */
interface StoredFile { name: string; type: string; bytes: ArrayBuffer }
type Stored = Omit<SavedSession, 'source' | 'current'> & { source: StoredFile; current: StoredFile | null };

/** A file's bytes are read once, however often the session is saved. */
const packed = new WeakMap<File, StoredFile>();
const pack = async (f: File): Promise<StoredFile> => {
  let p = packed.get(f);
  if (!p) {
    p = { name: f.name, type: f.type, bytes: await f.arrayBuffer() };
    packed.set(f, p);
  }
  return p;
};
const unpack = (f: StoredFile): File => new File([f.bytes], f.name, { type: f.type });
const isStoredFile = (v: unknown): v is StoredFile =>
  typeof v === 'object' && v !== null && typeof (v as StoredFile).name === 'string' && (v as StoredFile).bytes instanceof ArrayBuffer;

let latest = 0;
let chain: Promise<unknown> = Promise.resolve();

/**
 * Stores the session, or deletes the stored one when given null or data too large to keep.
 * Calls run one after another and only the newest counts, so a slow save can never bring back
 * what a later "Start over" deleted. Resolves to whether the session is now stored. Never throws.
 */
export function saveSession(s: SavedSession | null): Promise<boolean> {
  const mine = ++latest;
  const run = async (): Promise<boolean> => {
    if (mine !== latest) return false;
    try {
      const tooBig = s !== null && s.source.size + (s.current === s.source ? 0 : s.current.size) > MAX_SAVED_BYTES;
      if (s === null || tooBig) {
        await withStore('readwrite', (store) => store.delete(KEY));
        return false;
      }
      const stored: Stored = { ...s, source: await pack(s.source), current: s.current === s.source ? null : await pack(s.current) };
      if (mine !== latest) return false;
      await withStore('readwrite', (store) => store.put(stored, KEY));
      return true;
    } catch {
      // Private windows and full disks: the page works the same, it just does not survive a reload.
      return false;
    }
  };
  const next = chain.then(run, run);
  chain = next;
  return next;
}

/** The stored session, or null. Never throws. */
export async function loadSession(): Promise<SavedSession | null> {
  try {
    const v = await withStore<unknown>('readonly', (store) => store.get(KEY));
    if (typeof v !== 'object' || v === null) return null;
    const s = v as Partial<Stored>;
    if (!isStoredFile(s.source) || typeof s.fileName !== 'string' || !Array.isArray(s.models) || !Array.isArray(s.results)) return null;
    const source = unpack(s.source);
    return { ...(s as Stored), source, current: isStoredFile(s.current) ? unpack(s.current) : source };
  } catch {
    return null;
  }
}
