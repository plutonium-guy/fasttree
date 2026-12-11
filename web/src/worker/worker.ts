// Worker entry: the only place the WASM module is loaded. All logic lives in Handlers.
import { loadEngine } from '../engine/engine';
import type { HelperPort } from '../tuner/helper';
import { Handlers } from './handlers';
import type { Request, Response } from './protocol';
import { yieldToEvents } from './yield';

const scope = self as unknown as DedicatedWorkerGlobalScope;

// Set to null after a fatal error: the WASM heap may be broken, so this worker only waits to be terminated.
let handlers: Handlers | null = new Handlers({
  loadEngine: () => loadEngine(),
  now: () => performance.now(),
  yieldToEvents,
  cores: scope.navigator?.hardwareConcurrency ?? 1,
  // Not every browser lets a worker start workers; without them the search runs on one core.
  ...(typeof Worker === 'undefined'
    ? {}
    : { createHelper: () => new Worker(new URL('./trialWorker.ts', import.meta.url), { type: 'module' }) as unknown as HelperPort }),
});

const post = (r: Response): void => {
  if (r.type === 'error' && r.fatal) handlers = null;
  scope.postMessage(r);
};

scope.onmessage = (ev: MessageEvent<Request>) => {
  void handlers?.handle(ev.data, post);
};
