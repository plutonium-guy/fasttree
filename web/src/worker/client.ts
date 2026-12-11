// UI-side wrapper around the training worker. Imports protocol types only: never the WASM module.
import type { Request, Response } from './protocol';

function createDefaultWorker(): Worker {
  return new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
}

/** Restarts after `onerror` allowed in a row without any response from a worker in between. */
const MAX_RESTARTS = 3;
export const WORKER_FAILED_MESSAGE = 'The page could not start its background worker. Reload the page.';

/**
 * Owns the worker. On a fatal error response or the worker's `onerror` it terminates the
 * worker, starts a fresh one, and forwards exactly one `error` response. All state held in
 * the old worker (the loaded CSV, trained models) is gone after a restart. If the worker keeps
 * failing (e.g. its script cannot load), it gives up after MAX_RESTARTS restarts in a row.
 */
export class WorkerClient {
  private worker: Worker | null;
  private restartsInARow = 0;

  constructor(
    private readonly onResponse: (r: Response) => void,
    private readonly createWorker: () => Worker = createDefaultWorker,
  ) {
    this.worker = this.start();
  }

  send(r: Request): void {
    this.worker?.postMessage(r);
  }

  dispose(): void {
    this.stop();
  }

  private start(): Worker {
    const w = this.createWorker();
    w.onmessage = (ev: MessageEvent<Response>) => {
      if (w !== this.worker) return;
      this.restartsInARow = 0;
      const r = ev.data;
      if (r.type === 'error' && r.fatal) this.restart();
      this.onResponse(r);
    };
    w.onerror = (ev: ErrorEvent) => {
      ev.preventDefault();
      if (w !== this.worker) return;
      if (this.restartsInARow >= MAX_RESTARTS) {
        this.stop();
        this.onResponse({ type: 'error', message: WORKER_FAILED_MESSAGE, fatal: true });
        return;
      }
      this.restartsInARow++;
      this.restart();
      this.onResponse({
        type: 'error',
        message: `The training worker stopped unexpectedly (${ev.message || 'unknown error'}). It has been restarted; load your CSV again.`,
        fatal: true,
      });
    };
    return w;
  }

  private stop(): void {
    const w = this.worker;
    this.worker = null;
    if (!w) return;
    w.onmessage = null;
    w.onerror = null;
    w.terminate();
  }

  private restart(): void {
    this.stop();
    this.worker = this.start();
  }
}
