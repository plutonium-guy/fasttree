/**
 * Gives the worker's event loop one turn so queued messages (a `cancel`) are delivered.
 * A MessageChannel round-trip, not setTimeout: browsers clamp nested timers to 4 ms.
 */
export function yieldToEvents(): Promise<void> {
  return new Promise<void>((resolve) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => {
      port1.close();
      resolve();
    };
    port2.postMessage(null);
  });
}
