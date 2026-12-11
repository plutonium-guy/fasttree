import { describe, expect, it } from 'vitest';
import { yieldToEvents } from '../../src/worker/yield';

describe('yieldToEvents', () => {
  it('resolves, and lets an already queued message be delivered first', async () => {
    const { port1, port2 } = new MessageChannel();
    let delivered = false;
    port1.onmessage = () => {
      delivered = true;
      port1.close();
    };
    port2.postMessage('cancel');
    await yieldToEvents();
    expect(delivered).toBe(true);
  });

  it('is fast (well under the 4 ms timer clamp on average)', async () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) await yieldToEvents();
    expect((performance.now() - t0) / 200).toBeLessThan(4);
  });
});
