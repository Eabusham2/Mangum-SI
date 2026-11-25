import type { WorkingMemoryResourcePlan } from "../shared/types";
import type { RuntimeResidencySnapshot, SharedResourceRegistryStatus } from "./sharedResourceRegistry";
import type { AgentForkResources } from "./agentForkService";

function bytes(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`Agent capacity is waiting for verified ${label}.`);
  return value;
}

/** Read-only prospective admission. No native grant is created here. */
function familyGlobalHeadroom(input: Parameters<typeof agentResourceMeasurement>[0], familyResidentBytes: number): number {
  const { rootBrainId, childIds, plan, residency, registry } = input;
  if (!Array.isArray(registry.activeRuntimeBudgets)) throw new Error("Agent capacity is waiting for current native RAM declarations.");
  const family = new Set([rootBrainId, ...childIds]), active = new Map<string, number>();
  for (const row of registry.activeRuntimeBudgets) {
    if (!row || typeof row.brainId !== "string" || active.has(row.brainId) || !["auto", "manual"].includes(row.mode))
      throw new Error("Agent capacity has repeated or invalid native RAM owners.");
    active.set(row.brainId, bytes(row.budgetBytes, "native owner allocations"));
  }
  const allOwners = new Set([...active.keys(), ...Object.keys(residency.ownerResidentBytes)]);
  let attributed = 0, unrelatedReserved = 0, currentFamilyGrant = 0;
  for (const [id, value] of Object.entries(residency.ownerResidentBytes)) attributed = bytes(attributed + bytes(value, "owner residency"), "attributed residency");
  const measuredApp = bytes(residency.familyResidentBytes, "app residency");
  if (attributed > measuredApp) throw new Error("Agent capacity contains overlapping owner residency.");
  for (const id of allOwners) {
    const grant = active.get(id) ?? 0, resident = bytes(residency.ownerResidentBytes[id] ?? 0, "owner residency");
    if (family.has(id)) currentFamilyGrant = bytes(currentFamilyGrant + grant, "family grants");
    else unrelatedReserved = bytes(unrelatedReserved + Math.max(grant, resident), "other committed allocations");
  }
  const sharedHost = Math.max(measuredApp - attributed, bytes(registry.sharedHostOverheadBytes, "shared host reservation"));
  const safePool = bytes(plan.resources.safeRamPoolBytes, "safe physical pool");
  const available = bytes(plan.resources.availableSafeRamBytes, "available physical headroom");
  // Other brains keep their committed limits even when their RSS is smaller.
  // Host overhead is one max(measured,reserved), never added to app RSS twice.
  const usableFamilyCeiling = Math.max(0, safePool - unrelatedReserved - sharedHost);
  let headroom: number;
  if (active.has(rootBrainId)) {
    if (registry.globalRamCeilingBytes === null) throw new Error("A loaded agent family has no current global RAM grant.");
    // An unchanged loaded family cannot borrow another owner's unused grant
    // or prospectively multiply its existing per-owner subdivision.
    headroom = Math.min(currentFamilyGrant - familyResidentBytes,
      bytes(registry.globalRamCeilingBytes, "global RAM ceiling") - measuredApp,
      usableFamilyCeiling - familyResidentBytes);
  } else {
    // A safe pause releases native rows. Its old global grant therefore no
    // longer includes this main brain. Estimate its reviewed readmission,
    // including surviving children as ONE family, before asking Load to admit
    // it atomically. Counting only the old global cap would deadlock Resume.
    headroom = Math.min(bytes(plan.resources.systemRamBudgetBytes, "selected root allocation"), usableFamilyCeiling) - familyResidentBytes;
  }
  return Math.max(0, Math.min(headroom, available));
}

/** One host-owned plan and one birth-verified RSS frame. Never credits swap as RAM. */
export function agentResourceMeasurement(input: {
  rootBrainId: string;
  childIds: readonly string[];
  plan: WorkingMemoryResourcePlan;
  residency: RuntimeResidencySnapshot;
  registry: SharedResourceRegistryStatus;
}): AgentForkResources {
  const { rootBrainId, childIds, plan, residency, registry } = input;
  const own = (id: string): number => {
    const value = residency.ownerResidentBytes[id];
    if (value === undefined) return 0; // No worker/helper was present in this exact inventory.
    if (!Number.isSafeInteger(value) || value < 0) throw new Error("Agent memory inventory contains invalid owner bytes.");
    return value;
  };
  if (new Set([rootBrainId, ...childIds]).size !== childIds.length + 1) throw new Error("Agent family repeats a resource owner.");
  const childResidentBytes = Object.fromEntries(childIds.map(id => [id, own(id)]));
  const familyResidentBytes = own(rootBrainId) + Object.values(childResidentBytes).reduce((sum, value) => sum + value, 0);
  // The plan already reserves the Electron/worker overhead. Count it for every
  // copy conservatively; never pretend COW disk sharing makes live agents free.
  const runtimeDemandBytes = Math.max(plan.resources.residentFoundationBytes,
    plan.resources.runtimeOverheadBytes + plan.resources.minimumLayerResidencyBytes);
  const applied = plan.deviceResources?.appliedStorage;
  const spillHeadroomBytes = applied
    ? Math.max(0, Math.min(applied.largestSharedPoolBytes - applied.chargedBytes - applied.pendingBytes,
      ...applied.groups.map(group => Math.min(group.ceilingBytes - group.chargedBytes - group.pendingBytes - group.unmaterializedPromiseBytes,
        group.availableAfterReserveBytes - group.pendingBytes - group.unmaterializedPromiseBytes))))
    : Math.max(0, Math.min(plan.resources.sharedStoragePoolBytes - plan.resources.requiredStoragePoolBytes,
      plan.diskSpace.projectedAboveReserveBytes));
  const globalHeadroomBytes = familyGlobalHeadroom(input, familyResidentBytes);
  return {
    rootBrainId, verified: residency.verified && registry.pendingDeclarations === 0 && !registry.lastError,
    sampledAtMs: residency.sampledAtMs,
    allocationBytes: plan.resources.systemRamBudgetBytes,
    familyResidentBytes,
    globalHeadroomBytes: Math.min(globalHeadroomBytes, plan.resources.availableSafeRamBytes),
    physicalHeadroomBytes: plan.resources.availableSafeRamBytes,
    runtimeDemandBytes,
    contextBytes: plan.context.evidence.selectedContextResidentBytes,
    spillDemandBytes: Math.max(0, plan.offload.modelSpillBytes + (plan.offload.contextSpillBytes ?? 0) + plan.offload.modelOffloadScratchBytes),
    spillHeadroomBytes,
    childResidentBytes
  };
}
