import { HostMemoryHeadroomRefused, requireAutomationHeadroom } from "./automationResources";
import type { RuntimeResidencySnapshot, SharedResourceRegistryStatus } from "./sharedResourceRegistry";

export interface SharedHostMemoryScope {
  readonly brainId: string;
  readonly ownerResidentBytes: number;
  readonly ownerCeilingBytes: number;
  readonly globalCeilingBytes: number;
}

export interface SharedHostMemoryReading {
  /** Conservative process RSS sum; shared pages are not uniquely attributed. */
  readonly residentBytes: number;
  /** Family-compatible ceiling, including only this owner's remaining room. */
  readonly ceilingBytes: number;
  readonly freeBytes: number;
  readonly heapAvailableBytes: number;
  readonly ownerScope?: SharedHostMemoryScope;
}

export interface SharedHostPendingMemory {
  readonly ownerBytes: number;
  readonly globalBytes: number;
}

const NO_PENDING: SharedHostPendingMemory = { ownerBytes: 0, globalBytes: 0 };
function bytes(value: number): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error("Host work awaits verified per-brain memory accounting.");
  return value;
}
function identifier(value: string): string {
  if (typeof value !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/u.test(value)) throw new Error("Host memory needs its actual saved brain owner.");
  return value;
}
function sum(left: number, right: number): number { return bytes(bytes(left) + bytes(right)); }
function checked(reading: SharedHostMemoryReading, pending: SharedHostPendingMemory, expectedBrainId?: string): void {
  [reading.residentBytes, reading.ceilingBytes, reading.freeBytes, reading.heapAvailableBytes, pending.ownerBytes, pending.globalBytes].forEach(bytes);
  if (pending.ownerBytes > pending.globalBytes) throw new Error("Host pending allocations lost their owner scope.");
  if (reading.ownerScope) {
    const scope = reading.ownerScope; identifier(scope.brainId);
    [scope.ownerResidentBytes, scope.ownerCeilingBytes, scope.globalCeilingBytes].forEach(bytes);
    if (scope.ownerResidentBytes > reading.residentBytes || expectedBrainId !== undefined && scope.brainId !== identifier(expectedBrainId))
      throw new Error("Host memory observation belongs to a different allocation owner.");
  }
}
function physicalReserve(reading: SharedHostMemoryReading): number {
  return Math.min(64 * 1024 * 1024, Math.floor(reading.freeBytes / 16));
}
function observedFamily(observation: RuntimeResidencySnapshot): { family: number; sharedHost: number } {
  if (observation.verified !== true || !Number.isSafeInteger(observation.sampledAtMs) || observation.sampledAtMs < 0)
    throw new Error("Host work awaits a verified current process inventory.");
  const family = bytes(observation.familyResidentBytes); let attributed = 0;
  for (const [owner, value] of Object.entries(observation.ownerResidentBytes)) {
    identifier(owner); attributed = sum(attributed, value);
  }
  if (attributed > family) throw new Error("Host memory inventory attributes overlapping worker residency.");
  return { family, sharedHost: family - attributed };
}
type HostRegistryReading = Pick<SharedResourceRegistryStatus, "activeRuntimeBudgets" | "globalRamCeilingBytes" | "sharedHostOverheadBytes">;
function activeBudget(registry: HostRegistryReading, brainId: string): number | undefined {
  bytes(registry.sharedHostOverheadBytes);
  const seen = new Set<string>(); let selected: number | undefined;
  for (const owner of registry.activeRuntimeBudgets) {
    identifier(owner.brainId); bytes(owner.budgetBytes);
    if (seen.has(owner.brainId) || !["auto", "manual"].includes(owner.mode)) throw new Error("Host memory grants repeat or lose an active owner.");
    seen.add(owner.brainId);
    if (owner.brainId === brainId) selected = owner.budgetBytes;
  }
  return selected;
}

/** Pure admission arithmetic over one collector inventory and current grants. */
export function sharedHostMemoryReading(input: {
  brainId: string;
  residency: RuntimeResidencySnapshot;
  registry: HostRegistryReading;
  ownerMaximumBytes: number;
  freeBytes: number;
  heapAvailableBytes: number;
}): SharedHostMemoryReading & { readonly sharedHostResidentBytes: number; readonly measurementBasis: "conservative-managed-process-RSS-sum" } {
  const brainId = identifier(input.brainId), observation = input.residency;
  const { family, sharedHost } = observedFamily(observation), free = bytes(input.freeBytes), heap = bytes(input.heapAvailableBytes);
  const maximum = bytes(input.ownerMaximumBytes), global = input.registry.globalRamCeilingBytes;
  if (global === null) throw new Error("Host work awaits its current global RAM grant.");
  bytes(global); const selected = activeBudget(input.registry, brainId);
  if (selected === undefined || !Object.hasOwn(observation.ownerResidentBytes, brainId))
    throw new Error("Host work awaits this brain's active RAM grant and measured worker family.");
  const own = bytes(observation.ownerResidentBytes[brainId]!), ownCeiling = Math.min(selected, maximum);
  const reserve = Math.min(64 * 1024 * 1024, Math.floor(free / 16));
  const room = Math.min(ownCeiling - own, global - family, free - reserve, heap - reserve);
  return { residentBytes: family, ceilingBytes: bytes(Math.max(0, family + room)), freeBytes: free, heapAvailableBytes: heap,
    ownerScope: Object.freeze({ brainId, ownerResidentBytes: own, ownerCeilingBytes: ownCeiling, globalCeilingBytes: global }),
    // The collector's family already contains host overhead exactly once.
    // Never add the registry's selected shared-overhead allowance to RSS.
    sharedHostResidentBytes: sharedHost, measurementBasis: "conservative-managed-process-RSS-sum" };
}

/** Resource allowance for an already-authorized independent host action.
 * This is not authority to run an action, load a brain, or create a native grant.
 * Main supplies an explicitly prepared/measured target-owner row (possibly 0)
 * and its reviewed configured maximum; missing observation is never zero RSS.
 */
export function sharedHostDetachedMemoryReading(input: {
  brainId: string;
  residency: RuntimeResidencySnapshot;
  registry: HostRegistryReading;
  ownerMaximumBytes: number;
  freeBytes: number;
  heapAvailableBytes: number;
}): SharedHostMemoryReading & { readonly allocationMode: "detached-host"; readonly measurementBasis: "conservative-managed-process-RSS-sum" } {
  const brainId = identifier(input.brainId), { family } = observedFamily(input.residency);
  if (!Object.hasOwn(input.residency.ownerResidentBytes, brainId))
    throw new Error("Detached host work awaits its measured or prepared process owner.");
  const own = bytes(input.residency.ownerResidentBytes[brainId]!), maximum = bytes(input.ownerMaximumBytes);
  const free = bytes(input.freeBytes), heap = bytes(input.heapAvailableBytes), selected = activeBudget(input.registry, brainId);
  const ownCeiling = Math.min(maximum, selected ?? maximum);
  let global = sum(family, Math.min(free, heap));
  if (input.registry.activeRuntimeBudgets.length) {
    const current = input.registry.globalRamCeilingBytes;
    if (current === null) throw new Error("Detached host work awaits its current global RAM grant.");
    global = bytes(current);
  }
  const reserve = Math.min(64 * 1024 * 1024, Math.floor(free / 16));
  const room = Math.min(ownCeiling - own, global - family, free - reserve, heap - reserve);
  return { residentBytes: family, ceilingBytes: bytes(Math.max(0, family + room)), freeBytes: free, heapAvailableBytes: heap,
    ownerScope: Object.freeze({ brainId, ownerResidentBytes: own, ownerCeilingBytes: ownCeiling, globalCeilingBytes: global }),
    allocationMode: "detached-host", measurementBasis: "conservative-managed-process-RSS-sum" };
}

/** Read-only saved-data/metadata transfers, never a plugin or neural start grant.
 * With no active native owners, main's reviewed physical/heap envelope bounds
 * the read instead of treating a historical host-only/null policy as zero RAM.
 * With active owners, the actual global grant still governs the transfer.
 */
export function sharedHostTransferMemoryReading(input: {
  residency: RuntimeResidencySnapshot;
  registry: Pick<SharedResourceRegistryStatus, "activeRuntimeBudgets" | "globalRamCeilingBytes">;
  freeBytes: number;
  heapAvailableBytes: number;
}): SharedHostMemoryReading & { readonly readOnlyTransfer: true } {
  const { family } = observedFamily(input.residency), free = bytes(input.freeBytes), heap = bytes(input.heapAvailableBytes);
  let ceiling = sum(family, Math.min(free, heap));
  if (input.registry.activeRuntimeBudgets.length) {
    const global = input.registry.globalRamCeilingBytes;
    if (global === null) throw new Error("Host transfer awaits its current global RAM grant.");
    ceiling = Math.min(ceiling, bytes(global));
  }
  return { residentBytes: family, ceilingBytes: ceiling, freeBytes: free, heapAvailableBytes: heap, readOnlyTransfer: true };
}

/** Own pending bytes consume its cap; all pending bytes consume global/physical room. */
export function sharedHostAvailableHeadroom(reading: SharedHostMemoryReading, pending: SharedHostPendingMemory = NO_PENDING, expectedBrainId?: string): number {
  checked(reading, pending, expectedBrainId);
  const scope = reading.ownerScope, reserve = physicalReserve(reading);
  return Math.max(0, Math.min(
    scope ? scope.ownerCeilingBytes - scope.ownerResidentBytes - pending.ownerBytes : reading.ceilingBytes - reading.residentBytes - pending.globalBytes,
    scope ? scope.globalCeilingBytes - reading.residentBytes - pending.globalBytes : Number.MAX_SAFE_INTEGER,
    reading.freeBytes - pending.globalBytes - reserve, reading.heapAvailableBytes - pending.globalBytes - reserve,
  ));
}

export function requireSharedHostMemoryHeadroom(requestedBytes: number, reading: SharedHostMemoryReading,
  pending: SharedHostPendingMemory = NO_PENDING, expectedBrainId?: string): void {
  bytes(requestedBytes); checked(reading, pending, expectedBrainId);
  const scope = reading.ownerScope;
  if (scope && sum(sum(scope.ownerResidentBytes, pending.ownerBytes), requestedBytes) > scope.ownerCeilingBytes)
    throw new HostMemoryHeadroomRefused("allocation");
  requireAutomationHeadroom(sum(pending.globalBytes, requestedBytes), { ...reading,
    ceilingBytes: scope?.globalCeilingBytes ?? reading.ceilingBytes });
}
