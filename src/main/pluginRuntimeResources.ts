import type { PluginRuntimeResourceLease } from "../shared/pluginRuntime";
import { requireSharedHostMemoryHeadroom, sharedHostAvailableHeadroom, type SharedHostMemoryReading, type SharedHostPendingMemory } from "./sharedHostMemoryAdmission";

export interface PluginRuntimeMemoryReading extends SharedHostMemoryReading {}
export type PluginRuntimeMemoryPurpose = "transfer" | "runtime";

/** Cooperative whole-family admission, not an OS-enforced memory sandbox. */
export class PluginRuntimeResources {
  private tail: Promise<unknown> = Promise.resolve();
  private readonly reservations = new Set<{ brainId: string; bytes: number; released: boolean; started: boolean; processId?: number }>();
  private processRevision = 0;
  get ownedProcessRevision(): number { return this.processRevision; }
  constructor(private readonly measure: (brainId: string, purpose?: PluginRuntimeMemoryPurpose) => Promise<PluginRuntimeMemoryReading>,
    private readonly startupEstimateBytes = 64 * 1024 * 1024) {}

  private serialize<T>(work: () => Promise<T>): Promise<T> {
    const result = this.tail.then(work);
    this.tail = result.catch(() => undefined);
    return result;
  }
  private reserved(brainId: string): SharedHostPendingMemory {
    return [...this.reservations].reduce((total, value) => ({
      ownerBytes: total.ownerBytes + (value.brainId === brainId ? value.bytes : 0), globalBytes: total.globalBytes + value.bytes,
    }), { ownerBytes: 0, globalBytes: 0 });
  }
  /** Include these actual renderer PIDs in the same collector owner inventory. */
  ownedProcessIds(brainId: string): readonly number[] {
    return [...new Set([...this.reservations].filter(row => row.brainId === brainId && row.processId !== undefined).map(row => row.processId!))].sort((a, b) => a - b);
  }
  ownedProcessInventory(): readonly { brainId: string; processIds: readonly number[] }[] {
    return [...new Set([...this.reservations].filter(row => row.processId !== undefined).map(row => row.brainId))]
      .sort().map(brainId => ({ brainId, processIds: this.ownedProcessIds(brainId) }));
  }

  admitTransfer(brainId: string, bytes: number): Promise<{ release(): Promise<void> }> {
    return this.serialize(async () => {
      if (!Number.isSafeInteger(bytes) || bytes < 0 || !Number.isSafeInteger(bytes * 6)) throw new Error("Invalid runtime transfer byte accounting.");
      const entry = { brainId, bytes: bytes * 6 + 4096, released: false, started: true };
      requireSharedHostMemoryHeadroom(entry.bytes, await this.measure(brainId, "transfer"), this.reserved(brainId), brainId);
      this.reservations.add(entry);
      return { release: () => this.serialize(async () => { entry.released = true; this.reservations.delete(entry); }) };
    });
  }

  admit(brainId: string, scriptBytes: number): Promise<PluginRuntimeResourceLease> {
    return this.serialize(async () => {
      if (!Number.isSafeInteger(scriptBytes) || scriptBytes < 0) throw new Error("Invalid runtime script byte accounting.");
      const readings = await this.measure(brainId, "runtime"), reserved = this.reserved(brainId);
      const available = sharedHostAvailableHeadroom(readings, reserved, brainId);
      const maxMessageBytes = Math.floor(available / 64);
      if (!Number.isSafeInteger(maxMessageBytes) || maxMessageBytes < 4096) throw new Error("Runtime awaits physical transfer headroom.");
      const entry: { brainId: string; bytes: number; released: boolean; started: boolean; processId?: number } =
        { brainId, bytes: this.startupEstimateBytes + scriptBytes * 8 + maxMessageBytes * 6, released: false, started: false };
      requireSharedHostMemoryHeadroom(entry.bytes, readings, reserved, brainId);
      this.reservations.add(entry);
      return {
        maxMessageBytes,
        check: processId => this.serialize(async () => {
          if (entry.released) throw new Error("Runtime resource owner was released.");
          if (processId !== undefined) {
            if (!Number.isSafeInteger(processId) || processId < 1) throw new Error("Runtime renderer measurement needs its actual OS identity.");
            if (entry.processId !== undefined && entry.processId !== processId || [...this.reservations].some(row => row.processId === processId && row.brainId !== brainId))
              throw new Error("Runtime renderer process belongs to another allocation owner or incarnation.");
            // The real renderer is now included in whole-family RSS; retain
            // transfer reserves, not a second copy of the startup estimate.
            if (entry.processId === undefined) this.processRevision++;
            entry.processId = processId; entry.started = true; entry.bytes = maxMessageBytes * 6;
          }
          requireSharedHostMemoryHeadroom(0, await this.measure(brainId, "runtime"), this.reserved(brainId), brainId);
        }),
        release: () => this.serialize(async () => {
          if (!entry.released && entry.processId !== undefined) this.processRevision++;
          entry.released = true; this.reservations.delete(entry);
        })
      };
    });
  }
}
