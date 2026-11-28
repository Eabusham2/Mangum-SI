import type { WorkingMemoryResourcePlan } from "../shared/types";

export interface NewBrainBuildHeadroomPool {
  kind: "ram" | "storage" | "primary-storage";
  estimatedBytes: number;
  requiredCapacityBytes: number;
  selectedCapacityBytes: number;
  fits: boolean;
}
export interface NewBrainBuildHeadroomReport {
  policy: "new-brain-build-headroom-v1";
  numerator: 11;
  denominator: 10;
  allowed: boolean;
  pools: NewBrainBuildHeadroomPool[];
  blockers: string[];
}

type HeadroomPlan = Pick<WorkingMemoryResourcePlan, "resources" | "context" | "offload" | "diskSpace" | "nativeArchitecture">;
type MutableHeadroomPlan = HeadroomPlan & Pick<WorkingMemoryResourcePlan, "allowed" | "blockers" | "deviceResources"> & {
  buildHeadroom?: NewBrainBuildHeadroomReport;
};
const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);

function count(value: number): bigint {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error("New Build headroom requires exact nonnegative measured byte counts.");
  return BigInt(value);
}
function exact(value: bigint): number {
  if (value < 0n || value > MAX_SAFE) throw new Error("The complete build estimate exceeds exactly representable resource capacity.");
  return Number(value);
}
function sum(...values: number[]): number { return exact(values.reduce((total, value) => total + count(value), 0n)); }

/** This is 10% above an estimate, not a second application of the 90% RCC law. */
export function newBuildRequiredCapacity(estimatedBytes: number): number {
  return exact((count(estimatedBytes) * 11n + 9n) / 10n);
}

/** Pure new-build decision. Existing modeled buffers/checkpoints are costs,
 * not credit against this explicit margin; existing runtime locks stay separate.
 * RAM and persistent/primary storage cannot cover one another's shortfall.
 */
export function evaluateNewBrainBuildHeadroom(plan: HeadroomPlan,
  options: { allowAutoStorageIncrease?: boolean } = {}): NewBrainBuildHeadroomReport {
  const resources = plan.resources, evidence = plan.context.evidence;
  const selectedMemoryActivityBytes = exact(count(plan.offload.residentMemoryItems) * count(evidence.estimatedResidentMemoryItemBytes));
  const miniTrainingMasterBytes = plan.nativeArchitecture?.formatVersion === 8 ? plan.nativeArchitecture.sizing.trainingMasterBytes : 0;
  const ramEstimate = sum(resources.residentFoundationBytes, evidence.selectedContextResidentBytes,
    selectedMemoryActivityBytes, evidence.reservedTrainingTransferBytes, miniTrainingMasterBytes);
  const storageEstimate = exact(count(resources.requiredStoragePoolBytes));
  const primaryEstimate = sum(plan.diskSpace.modelBytes, plan.diskSpace.checkpointBytes,
    plan.diskSpace.maximumWorkingMemorySpillBytes, plan.diskSpace.futureGrowthBytes, plan.diskSpace.operationWriteBytes);
  const requiredStorage = newBuildRequiredCapacity(storageEstimate);
  const maximumStorage = exact(count(resources.maximumStoragePoolBytes));
  let selectedStorage = exact(count(resources.sharedStoragePoolBytes));
  if (options.allowAutoStorageIncrease !== false && resources.storagePoolMode === "auto" && requiredStorage <= maximumStorage)
    selectedStorage = Math.max(selectedStorage, requiredStorage);
  // Existing ordinary fit checks still reject any selected quota beyond the
  // physical/authorized maximum. Do not relabel those bytes as extra capacity.
  selectedStorage = Math.min(selectedStorage, maximumStorage);
  const primaryFree = count(plan.diskSpace.diskFreeBytes), primaryReserve = count(plan.diskSpace.mandatoryReserveBytes);
  const primaryCapacity = exact(primaryFree > primaryReserve ? primaryFree - primaryReserve : 0n);
  const make = (kind: NewBrainBuildHeadroomPool["kind"], estimate: number, capacity: number): NewBrainBuildHeadroomPool => {
    const required = newBuildRequiredCapacity(estimate);
    return { kind, estimatedBytes: estimate, requiredCapacityBytes: required,
      selectedCapacityBytes: exact(count(capacity)), fits: capacity >= required };
  };
  // A configured allocation is not presently available RAM. Preserve both
  // values and the selected model; only new-build admission waits on pressure.
  const ramCapacity = Math.min(exact(count(resources.systemRamBudgetBytes)), exact(count(resources.currentOmniAvailableBytes)));
  const pools = [make("ram", ramEstimate, ramCapacity),
    make("storage", storageEstimate, selectedStorage), make("primary-storage", primaryEstimate, primaryCapacity)];
  const label = { ram: "RAM allocation", storage: "Storage allocation", "primary-storage": "Free space on the primary drive" };
  const blockers = pools.filter(pool => !pool.fits).map(pool => `${label[pool.kind]} needs at least 10% headroom above the complete build estimate.`);
  return { policy: "new-brain-build-headroom-v1", numerator: 11, denominator: 10,
    allowed: blockers.length === 0, pools, blockers };
}

/** Apply only to an actual new-build plan. Preserve its identity: Main's
 * accelerator declarations are bound to that same object in ResourcePlanner.
 * Raw required costs never change, so repeated application cannot compound 10%.
 */
export function applyNewBrainBuildHeadroom<T extends MutableHeadroomPlan>(plan: T): T {
  const report = evaluateNewBrainBuildHeadroom(plan);
  const storage = report.pools.find(pool => pool.kind === "storage")!;
  if (plan.resources.storagePoolMode === "auto" && storage.fits && storage.selectedCapacityBytes > plan.resources.sharedStoragePoolBytes) {
    plan.resources.sharedStoragePoolBytes = storage.selectedCapacityBytes;
    if (plan.deviceResources?.appliedStorage) {
      plan.deviceResources.appliedStorage.largestSharedPoolBytes = Math.max(
        plan.deviceResources.appliedStorage.largestSharedPoolBytes, storage.selectedCapacityBytes);
    }
  }
  plan.buildHeadroom = report;
  plan.allowed = plan.allowed && report.allowed;
  plan.blockers = [...new Set([...plan.blockers, ...report.blockers])];
  return plan;
}

/** Defense immediately before persistence: inspect the actual selected quota,
 * not a preview report or a proposed-but-unapplied automatic increase.
 */
export function requireNewBrainBuildHeadroom(plan: HeadroomPlan): void {
  const report = evaluateNewBrainBuildHeadroom(plan, { allowAutoStorageIncrease: false });
  if (!report.allowed) throw new Error(`This mind cannot be built safely: ${report.blockers.join(" ")}`);
}
