import { describe, expect, it } from 'vitest';
import { EngineError, LOAD_FAILED_MESSAGE, instantiate, sharedLoader, type EngineHandle } from '../../src/engine/engine';
import type { CreateModule } from '../../src/engine/fasttree-module';

describe('engine loading', () => {
  it('a failed module start gives a plain message and keeps the original as cause', async () => {
    const original = new TypeError('Failed to fetch');
    const failing: CreateModule = () => Promise.reject(original);
    let err: unknown;
    try {
      await instantiate({}, failing);
    } catch (e) {
      err = e;
    }
    expect(err).toBeInstanceOf(EngineError);
    expect((err as Error).message).toBe(
      'Could not start the training engine. Check your connection and reload the page; if it keeps failing, update your browser.',
    );
    expect((err as Error).message).toBe(LOAD_FAILED_MESSAGE);
    expect((err as Error).message).not.toMatch(/build\.sh|WASM/);
    expect((err as Error).cause).toBe(original);
  });

  it('a failed shared load is retried on the next call, then shared', async () => {
    const fake = { heapBytes: () => 0 } as unknown as EngineHandle;
    let calls = 0;
    const load = sharedLoader(() => {
      calls++;
      return calls === 1 ? Promise.reject(new EngineError(LOAD_FAILED_MESSAGE)) : Promise.resolve(fake);
    });
    await expect(load()).rejects.toThrow(LOAD_FAILED_MESSAGE);
    expect(await load()).toBe(fake);
    expect(await load()).toBe(fake);
    expect(calls).toBe(2);
  });

  it('two calls during one pending load share it', async () => {
    const fake = { heapBytes: () => 0 } as unknown as EngineHandle;
    let calls = 0;
    const load = sharedLoader(() => {
      calls++;
      return Promise.resolve(fake);
    });
    const [a, b] = await Promise.all([load(), load()]);
    expect(a).toBe(fake);
    expect(b).toBe(fake);
    expect(calls).toBe(1);
  });

  it('quiet loads are never shared', async () => {
    let calls = 0;
    const load = sharedLoader(() => {
      calls++;
      return Promise.resolve({} as EngineHandle);
    });
    await load({ quiet: true });
    await load({ quiet: true });
    expect(calls).toBe(2);
  });
});
