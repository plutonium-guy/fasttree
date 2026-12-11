import { describe, expect, it } from 'vitest';
import { WorkerClient } from '../../src/worker/client';
import type { Request, Response } from '../../src/worker/protocol';

/** Just enough of a Worker for WorkerClient. */
class FakeWorker {
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: ErrorEvent) => void) | null = null;
  sent: Request[] = [];
  terminated = false;
  postMessage(r: Request): void {
    this.sent.push(r);
  }
  terminate(): void {
    this.terminated = true;
  }
  reply(r: Response): void {
    this.onmessage?.({ data: r } as MessageEvent);
  }
  crash(message: string): void {
    this.onerror?.({ message, preventDefault() {} } as ErrorEvent);
  }
}

function setup() {
  const workers: FakeWorker[] = [];
  const got: Response[] = [];
  const client = new WorkerClient((r) => got.push(r), () => {
    const w = new FakeWorker();
    workers.push(w);
    return w as unknown as Worker;
  });
  return { workers, got, client };
}

describe('WorkerClient', () => {
  it('sends requests and forwards responses', () => {
    const { workers, got, client } = setup();
    expect(workers).toHaveLength(1);
    client.send({ type: 'cancel' });
    expect(workers[0]!.sent).toEqual([{ type: 'cancel' }]);
    workers[0]!.reply({ type: 'cancelled' });
    workers[0]!.reply({ type: 'error', message: 'bad CSV', fatal: false });
    expect(got).toEqual([{ type: 'cancelled' }, { type: 'error', message: 'bad CSV', fatal: false }]);
    expect(workers).toHaveLength(1);
    expect(workers[0]!.terminated).toBe(false);
  });

  it('restarts the worker on a fatal error response and forwards it once', () => {
    const { workers, got, client } = setup();
    const old = workers[0]!;
    const fatal: Response = { type: 'error', message: 'too large', fatal: true };
    old.reply(fatal);
    expect(got).toEqual([fatal]);
    expect(old.terminated).toBe(true);
    expect(workers).toHaveLength(2);
    // Anything the dead worker still emits is dropped.
    old.reply({ type: 'cancelled' });
    old.crash('late');
    expect(got).toEqual([fatal]);
    expect(workers).toHaveLength(2);
    client.send({ type: 'cancel' });
    expect(workers[1]!.sent).toEqual([{ type: 'cancel' }]);
    expect(old.sent).toEqual([]);
  });

  it('restarts the worker on onerror and forwards one fatal error', () => {
    const { workers, got } = setup();
    workers[0]!.crash('RangeError: x');
    expect(workers[0]!.terminated).toBe(true);
    expect(workers).toHaveLength(2);
    expect(got).toHaveLength(1);
    const r = got[0]!;
    if (r.type !== 'error') throw new Error(r.type);
    expect(r.fatal).toBe(true);
    expect(r.message).toContain('RangeError: x');
    workers[1]!.reply({ type: 'cancelled' });
    expect(got).toHaveLength(2);
  });

  it('dispose terminates the worker and stops forwarding', () => {
    const { workers, got, client } = setup();
    client.dispose();
    expect(workers[0]!.terminated).toBe(true);
    workers[0]!.reply({ type: 'cancelled' });
    workers[0]!.crash('x');
    client.send({ type: 'cancel' });
    expect(got).toEqual([]);
    expect(workers).toHaveLength(1);
    expect(workers[0]!.sent).toEqual([]);
  });
});
