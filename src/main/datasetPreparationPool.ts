import { freemem } from "node:os";
import { getHeapStatistics } from "node:v8";

// I/O readers, not neural writers. Each hashes incrementally; never a file-sized
// buffer. Shared across manifests/brains to avoid multiplying the host budget.
const MAX_READERS = 2;
const READER_SCRATCH = 2 * 1024 * 1024;
let readers = 0;
const waiters = new Set<() => void>();
function stopped(signal: AbortSignal): void { signal.throwIfAborted(); }
async function acquire(signal: AbortSignal): Promise<() => void> {
  while (readers >= MAX_READERS) {
    stopped(signal);
    await new Promise<void>((resolve, reject) => {
      const finish = () => { waiters.delete(finish); signal.removeEventListener("abort", abort); resolve(); };
      const abort = () => { waiters.delete(finish); signal.removeEventListener("abort", abort); reject(signal.reason); };
      waiters.add(finish); signal.addEventListener("abort", abort, { once: true });
      if (signal.aborted) abort();
    });
  }
  stopped(signal);
  const free = freemem(), heap = getHeapStatistics();
  if (free < (readers + 1) * READER_SCRATCH + 64 * 1024 * 1024 ||
      heap.heap_size_limit - heap.used_heap_size < (readers + 1) * READER_SCRATCH) {
    throw new Error("Dataset preparation needs more host memory headroom before opening another reader.");
  }
  readers += 1;
  let released = false;
  return () => { if (released) return; released = true; readers -= 1; for (const wake of waiters) wake(); };
}

/** Concurrent reads, bounded lookahead, and exactly one ordered manifest writer.
 * Stop/failure joins every in-flight reader before its caller removes scratch.
 */
export async function* prepareDatasetEntries<T, R>(source: AsyncIterable<T>,
  prepare: (entry: T, index: number, signal: AbortSignal) => Promise<R>,
  signal?: AbortSignal, accelerationEnabled = true): AsyncGenerator<R> {
  const controller = new AbortController();
  const abort = () => controller.abort(signal?.reason);
  signal?.addEventListener("abort", abort, { once: true });
  if (signal?.aborted) abort();
  const iterator = source[Symbol.asyncIterator]();
  type Result = { ok: true; value: R } | { ok: false; error: unknown };
  const pending: Promise<Result>[] = [];
  const lookahead = accelerationEnabled ? MAX_READERS : 1;
  let nextIndex = 0, done = false;
  const start = async (entry: T, index: number): Promise<R> => {
    const release = await acquire(controller.signal);
    try { stopped(controller.signal); return await prepare(entry, index, controller.signal); }
    finally { release(); }
  };
  try {
    while (!done || pending.length) {
      while (!done && pending.length < lookahead) {
        stopped(controller.signal);
        const next = await iterator.next();
        done = Boolean(next.done);
        if (!done) pending.push(start(next.value, nextIndex++).then(
          value => ({ ok: true as const, value }), error => {
            controller.abort(error);
            return { ok: false as const, error };
          }));
      }
      if (!pending.length) break;
      const next = await pending.shift()!;
      stopped(controller.signal);
      if (!next.ok) throw next.error;
      yield next.value;
    }
  } finally {
    controller.abort(new DOMException("Dataset preparation ended.", "AbortError"));
    await Promise.all(pending);
    await iterator.return?.();
    signal?.removeEventListener("abort", abort);
  }
}
