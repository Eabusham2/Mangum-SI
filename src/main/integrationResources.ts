import { AsyncLocalStorage } from "node:async_hooks";
import type { PluginRuntimeResources } from "./pluginRuntimeResources";

interface IntegrationScope {
  brainId: string;
  signal: AbortSignal;
  closed: boolean;
  peak: number;
  leases: Array<{ release(): Promise<void> }>;
  tail: Promise<unknown>;
}

/** Own transfer reservations through the complete integration call, not merely its admission check. */
export class IntegrationResources {
  private readonly owner = new AsyncLocalStorage<IntegrationScope>();
  constructor(private readonly resources: Pick<PluginRuntimeResources, "admitTransfer">) {}

  async run<T>(brainId: string, signal: AbortSignal, work: () => Promise<T>): Promise<T> {
    if (this.owner.getStore()) throw new Error("An integration transfer must use its existing owned admission scope.");
    signal.throwIfAborted();
    const scope: IntegrationScope = { brainId, signal, closed: false, peak: 0, leases: [], tail: Promise.resolve() };
    return this.owner.run(scope, async () => {
      try { return await work(); }
      finally {
        scope.closed = true;
        await scope.tail;
        await Promise.all(scope.leases.map(lease => lease.release()));
      }
    });
  }

  async admit(brainId: string, bytes: number, _purpose: string): Promise<void> {
    const scope = this.owner.getStore();
    if (!scope || scope.closed || scope.brainId !== brainId) throw new Error("Integration transfer has no current matching execution owner.");
    if (!Number.isSafeInteger(bytes) || bytes < 0) throw new Error("Integration transfer needs an actual finite byte estimate.");
    const work = scope.tail.then(async () => {
      scope.signal.throwIfAborted();
      if (scope.closed) throw new Error("Integration transfer owner has finished.");
      // Consumers supply the size of their current live working set. Grow only
      // the peak, not one never-released reservation per streamed file chunk.
      const delta = Math.max(0, bytes - scope.peak);
      const lease = await this.resources.admitTransfer(brainId, delta);
      if (scope.closed || scope.signal.aborted) { await lease.release(); scope.signal.throwIfAborted(); throw new Error("Integration transfer owner has finished."); }
      if (delta) { scope.leases.push(lease); scope.peak = bytes; }
      else await lease.release(); // Still remeasure actual family pressure on every check.
    });
    scope.tail = work.catch(() => undefined);
    return work;
  }
}
