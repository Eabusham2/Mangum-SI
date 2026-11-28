export type ResourceDeviceKind = "ram" | "gpu" | "tpu" | "lpu" | "npu" | "storage";
export type NativeComputeArchitecture = "basic3" | "standard16" | "ultra26";

export function isAcceleratorKind(kind: ResourceDeviceKind): kind is "gpu" | "tpu" | "lpu" | "npu" {
  return kind === "gpu" || kind === "tpu" || kind === "lpu" || kind === "npu";
}

export interface ResourceRateMeasurement {
  bytesPerSecond: number;
  sampleBytes: number;
  runs: number;
  medianNanoseconds: number;
  measuredAt: string;
  scope: "memory-copy" | "device-transfer" | "durable-file-write" | "file-read";
}

export interface ResourceDevice {
  id: string;
  label: string;
  kind: ResourceDeviceKind;
  backend: "cpu" | "cuda" | "mps" | "xpu" | "npu" | "tpu" | "lpu" | "vulkan" | "directml" | "filesystem";
  /** Runtime index/name may change; preferences bind to id and current topology. */
  executionDevice?: string;
  /** Devices in one group share the same physical bytes. Never sum them. */
  memoryGroupId: string;
  totalBytes: number | null;
  availableBytes: number | null;
  allocatedBytes: number | null;
  reservedBytes: number | null;
  recommendedLimitBytes?: number | null;
  unifiedMemory: boolean | null;
  measurement?: ResourceRateMeasurement;
  /** Bounded file-read service observation; may include the OS page cache. */
  readMeasurement?: ResourceRateMeasurement;
  nativeComputeSupported: boolean;
  /** Implemented packed consumers with a current device-bound numeric receipt.
   * Basic denotes projection/adjoint offload; its canonical owners stay on CPU.
   * This is not a full-brain integration or performance claim. */
  nativeComputeArchitectures?: NativeComputeArchitecture[];
  /** Stateless co-processor only: canonical brain/state and gradients stay on CPU. */
  projectionOnly?: boolean;
  projectionRuntime?: "openvino" | "vitisai" | "qnn";
  /** Runtime-observed tensor interface, separate from a native packed math kernel. */
  tensorStorageSupported?: boolean;
  allocatorLimitSupported?: boolean;
  /** Standalone Mini kernel and NVML memory observation; not Torch tensor transport. */
  miniCudaDirect?: true;
  /** Matched Windows-on-Arm CUDA adapter with a live WDDM local-memory budget. */
  miniCudaWindowsUma?: true;
  /** Standalone Vulkan projection for Mini; not placement or a speed receipt. */
  miniVulkanDirect?: true;
  /** Torch reports HIP and a verified physical identity for this GPU. */
  miniRocmProjection?: true;
  /** Intel-only direct Metal driver binding for Mini; never generic Torch storage. */
  nativeMiniMetal?: { id: string; recommendedLimitBytes: number; allocatedBytes: number; unifiedMemory: boolean };
  storageUnavailableReason?: string;
  unavailableReason?: string;
  /** Present only for an explicitly supplied storage-pool directory. */
  poolDirectory?: string;
  /** Exact OS device identity observed with the selected directory. */
  filesystemDeviceId?: string;
  readOnly?: boolean;
}

export function isMiniVulkanPhysicalId(value: unknown): value is string {
  return typeof value === "string" && /^vulkan:(?!0{32}$)[a-f0-9]{32}$/.test(value);
}

/** A Standard receipt cannot enable Ultra, nor a vendor label enable either. */
export function nativeDeviceComputeSupported(device: ResourceDevice, architecture: NativeComputeArchitecture = "standard16"): boolean {
  if (device.projectionOnly || device.backend === "vulkan") return false;
  if (!device.nativeComputeSupported) return false;
  if (device.nativeComputeArchitectures !== undefined) return device.nativeComputeArchitectures.includes(architecture);
  if (["xpu", "npu", "tpu", "lpu"].includes(device.backend)) return false;
  // Preserve established CPU/Metal and explicitly reported legacy GPU paths.
  return architecture !== "basic3" || device.backend === "cpu";
}

/** A qualified projection add-on never authorizes whole-brain placement. */
export function deviceProjectionSupported(device: ResourceDevice): boolean {
  const vendor = /^graphnpu:(intel|amd|qualcomm):[0-9]+$/.exec(device.executionDevice ?? "")?.[1];
  const runtime = vendor === "intel" ? "openvino" : vendor === "amd" ? "vitisai" : vendor === "qualcomm" ? "qnn" : undefined;
  return device.projectionOnly === true && device.kind === "npu" && device.backend === "npu"
    && device.nativeComputeSupported && device.unifiedMemory === true && device.memoryGroupId === "ram:system"
    && runtime !== undefined && device.projectionRuntime === runtime
    && device.nativeComputeArchitectures?.includes("standard16") === true;
}

/** Verified tensor storage is distinct from a native packed math kernel. */
export function retainedDeviceStorageSupported(device: ResourceDevice): boolean {
  return !device.miniCudaDirect && isAcceleratorKind(device.kind) && device.unifiedMemory === false && device.memoryGroupId !== "ram:system"
    && typeof device.executionDevice === "string"
    && (device.kind === "gpu" && (device.backend === "cuda" && /^cuda:[0-9]+$/.test(device.executionDevice)
      || device.backend === "mps" && device.executionDevice === "mps"
      || device.backend === "xpu" && device.tensorStorageSupported === true && /^xpu:[0-9]+$/.test(device.executionDevice))
      || ["npu", "tpu", "lpu"].includes(device.backend) && device.kind === device.backend
        && device.tensorStorageSupported === true && new RegExp(`^${device.backend}:[0-9]+$`).test(device.executionDevice))
    && Number.isSafeInteger(device.totalBytes) && Number(device.totalBytes) > 0
    && Number.isSafeInteger(device.availableBytes) && Number(device.availableBytes) >= 0;
}

/** Byte transport may qualify a co-processor operation later; it is not a
 * whole-brain arithmetic receipt or additional shared-RAM capacity. */
export function deviceTensorTransportSupported(device: ResourceDevice): boolean {
  const execution = device.executionDevice ?? "";
  const identity = device.backend === "mps" ? device.kind === "gpu" && execution === "mps"
    : (["cuda", "xpu"].includes(device.backend) && device.kind === "gpu"
      || ["npu", "tpu", "lpu"].includes(device.backend) && device.kind === device.backend)
      && new RegExp(`^${device.backend}:[0-9]+$`).test(execution);
  const capacity = device.totalBytes ?? (device.backend === "mps" ? device.recommendedLimitBytes : null);
  return isAcceleratorKind(device.kind) && !device.projectionOnly && identity
    && (device.unifiedMemory === true && device.memoryGroupId === "ram:system"
      || device.unifiedMemory === false && device.memoryGroupId !== "ram:system")
    && device.tensorStorageSupported === true
    && Number.isSafeInteger(capacity) && Number(capacity) > 0
    && [device.availableBytes, device.allocatedBytes, device.reservedBytes].every(value => Number.isSafeInteger(value) && Number(value) >= 0);
}

/** Defaults expose verified transports to law-specific Auto trials, never
 * whole-model placement. Explicit saved selections always override this. */
export function defaultDeviceAllocationEnabled(device: ResourceDevice): boolean {
  return device.kind === "ram" || device.kind === "storage" || device.nativeComputeSupported || deviceTensorTransportSupported(device);
}

export interface ResourceTransferLink {
  from: string;
  to: string;
  peerAccess: boolean | null;
  measurement?: ResourceRateMeasurement;
  unavailableReason?: string;
}

export interface DeviceResourceTopology {
  format: "omni-device-resource-topology";
  version: 1;
  measuredAt: string;
  platform: string;
  architecture: string;
  devices: ResourceDevice[];
  links: ResourceTransferLink[];
  measurementRequested: boolean;
  neuralModelConstructed: false;
  warnings: string[];
}

export interface DeviceResourceAllocation {
  deviceId: string;
  enabled: boolean;
  mode: "auto" | "manual";
  /** Percentage of this physical device after its reserve; automatic ceilings retain headroom. */
  percent: number;
  autoIncrease: boolean;
}

export interface DeviceResourceSettings {
  version: 1;
  allocations: DeviceResourceAllocation[];
  allowStorageSpill: boolean;
  autoIncreaseStorage: boolean;
  /** Paths come from the user's storage selection, never from neural tool arguments. */
  storageDirectories: string[];
  /** Portable preferences only. Load/import never arms the process-local lease. */
  regionalExecution?: RegionalExecutionSettings;
}

export interface RegionalExecutionRoute {
  /** Exact registered DecoderBlock path, including connected parent namespaces. */
  regionId: string;
  deviceId: string;
  executionMode: "native" | "packed-cpu-tile-fallback";
  acknowledgePackedCpuFallback?: true;
}

export interface RegionalExecutionSettings {
  version: 1;
  enabled: boolean;
  mode: "manual";
  routes: RegionalExecutionRoute[];
}

export interface RegionalExecutionRegion {
  regionId: string;
  dimensions: number;
  heads: number;
  feedForward: number;
  packedOwners: number;
  packedOwnerBytes: number;
  maximumPackedOwnerBytes: number;
  /** Repeated-contact pages stay CPU/paged; this is the accelerator owner bound. */
  maximumDevicePackedOwnerBytes: number;
}

export interface RegionalExecutionStatus {
  format: "omni-manual-regional-execution-status";
  version: 1;
  ownerId: string;
  active: boolean;
  /** An armed but invalidated lease refuses dispatch; it never silently falls back. */
  leaseValid: boolean;
  epoch: string | null;
  reason: string;
  registeredRegions: number;
  activeCalls: number;
  routes: Array<RegionalExecutionRoute & { executionDevice: string; memoryGroupId: string; nativeComputeSupported: boolean }>;
  completedRegionDispatches: number;
  actualActivationTransfers: number;
  actualActivationTransferBytes: number;
  trainingInapplicableCalls: number;
  estimatedKnownTransferSeconds: number;
  unknownTransferCosts: number;
  trainingSupported: false;
  automaticDefault: false;
  contextGpuCapacityCredited: false;
  wholePathPerformanceMeasured: false;
  trace: Array<{ regionId: string; executionDevice: string; callerDevice: string;
    executionMode: RegionalExecutionRoute["executionMode"]; completed: boolean; actualTransferBytes: number; elapsedSeconds: number;
    estimatedTransferSeconds: number | null; unknownTransferCosts: number }>;
}

export interface RegionalExecutionReview {
  format: "omni-manual-regional-execution-review";
  version: 1;
  ownerId: string;
  policySha256: string;
  topologyIdentitySha256: string;
  registrySha256: string;
  topology: DeviceResourceTopology;
  settings: RegionalExecutionSettings;
  start: number;
  total: number;
  regions: RegionalExecutionRegion[];
  status: RegionalExecutionStatus;
}

/** Main observes/validates topology; renderer never supplies it as authority. */
export type RegionalExecutionActivationReview = Pick<RegionalExecutionReview,
  "policySha256" | "topologyIdentitySha256" | "registrySha256" | "topology">;

export const DEFAULT_DEVICE_RESOURCE_SETTINGS: Readonly<DeviceResourceSettings> = Object.freeze({
  version: 1,
  allocations: [],
  allowStorageSpill: true,
  autoIncreaseStorage: false,
  storageDirectories: []
});

export interface DeviceResourceBudget {
  deviceId: string;
  memoryGroupId: string;
  kind: ResourceDeviceKind;
  enabled: boolean;
  capacityBytes: number | null;
  ceilingBytes: number;
  currentlyAvailableBytes: number | null;
  reserveBytes: number;
  selection: "auto" | "manual";
  autoIncrease: boolean;
  /** Effective operating selection; saved preferences remain unchanged. */
  effectivePercent?: number | null;
  baselineCeilingBytes?: number;
  /** Main-reviewed opt-in maximum, not a renderer-issued grant. */
  authorizedMaximumBytes?: number;
  demandAutoIncrease?: {
    policy: string; ceilingBytes: number; baselineCeilingBytes: number; requiredBytes: number;
    authorizedMaximumBytes: number; safeCapacityBytes: number; effectivePercent: number | null;
    raised: boolean; grantBelowRememberedSelection: boolean; fitsSelectedMargin: boolean;
    recommendedCeilingBytes: number | null; recommendedCeilingExceedsSafeInteger: boolean;
    requiresReviewedGrant: boolean; capacityInsufficient: boolean; preferencesMutated: false;
  };
  reason?: string;
}

export interface DeviceResourcePlan {
  version: 1;
  topologyMeasuredAt: string;
  budgets: DeviceResourceBudget[];
  /** Ordered by measured effective copy/transfer cost; unknown speeds sort last. */
  placementOrder: string[];
  /** Measured primitive migration costs; never a neural speed guarantee or allocation grant. */
  tiering?: import("./memoryTiering").MemoryTieringPlan;
  memoryGroupCeilings: Record<string, number>;
  physicalMemoryCapacityBytes: number;
  selectedMemoryCapacityBytes: number;
  selectedStorageCapacityBytes: number;
  projectedContextMaximumTokens: number;
  /** Current running pager limit; expansion requires its concrete placement consumer. */
  admittedContextMaximumTokens?: number;
  maximumBasis: "weighted-state-and-reserves-deduplicated-physical-pools";
  automaticContextTokens: number;
  fits: boolean;
  blockers: string[];
  /** Availability/selection errors, separate from the non-authoritative capacity projection. */
  executionBlockers: string[];
  /** Real selected-drive quotas. Diagnostic raw hardware projections above do not replace these. */
  appliedStorage?: { largestSharedPoolBytes: number; chargedBytes: number; pendingBytes: number;
    groups: Array<{ memoryGroupId: string; ceilingBytes: number; availableAfterReserveBytes: number;
      chargedBytes: number; pendingBytes: number; unmaterializedPromiseBytes: number }> };
}

export interface DeviceResourceDemand {
  modelBytes: number;
  fixedRuntimeBytes: number;
  contextBytesPerToken: number;
  requestedContextTokens: number;
  /** Existing process-wide safe RAM ceiling, retained across resource pressure. */
  systemRamBudgetBytes: number;
  diskReserveBytes: number;
  /** Main-selected codec, not renderer-provided compute authority. */
  nativeComputeArchitecture?: NativeComputeArchitecture;
  /** Trusted Main-only per-device total demand, after placement accounting. */
  deviceDemandBytes?: Record<string, number>;
  /** Physical RAM after its OS/container reserve, not the starting share. */
  systemRamMaximumBytes?: number;
}

/** Main-owned authority/ledger observations, never accepted as renderer input. */
export interface AuthorizedSpillStorageSnapshot {
  groups: Array<{
    physicalGroup: string; ceilingBytes: number; availableBytes: number; allocatedBytes: number;
    pendingBytes: number; unmaterializedPromiseBytes: number; ownerBytes: number;
    primaryVolume: boolean; allocationUnitBytes: number;
  }>;
  largestSharedPoolBytes: number;
  sharedUsedBytes: number;
  sharedPendingBytes: number;
  ownerBytes: number;
  authorized: true;
}
/** Legacy and per-device RAM controls describe one ceiling, never two budgets. */
export function synchronizeDeviceRam(settings: DeviceResourceSettings | undefined, mode: "auto" | "manual", percent: number): DeviceResourceSettings | undefined {
  if (!settings) return undefined;
  return { ...settings, allocations: settings.allocations.map((entry) => entry.deviceId === "ram:system"
    ? { ...entry, mode, percent: mode === "manual" ? Math.max(30, Math.min(100, percent)) : entry.percent } : entry) };
}
