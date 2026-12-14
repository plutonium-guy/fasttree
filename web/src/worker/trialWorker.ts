// Helper worker entry: runs the trials the tuner's worker hands it. All logic lives in HelperCore.
import { loadEngine } from '../engine/engine';
import { HelperCore, type HelperRequest, type HelperResponse } from '../tuner/helper';
import { yieldToEvents } from './yield';

const scope = self as unknown as DedicatedWorkerGlobalScope;

const core = new HelperCore(
  { loadEngine: (threads) => loadEngine(threads ? { threads } : {}), now: () => performance.now(), yieldToEvents },
  (r: HelperResponse) => scope.postMessage(r),
);

scope.onmessage = (ev: MessageEvent<HelperRequest>) => {
  core.handle(ev.data);
};
