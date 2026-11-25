import { randomUUID } from "node:crypto";
import { execFile as execFileCallback } from "node:child_process";
import { open, readFile, rm, stat, statfs, writeFile } from "node:fs/promises";
import { freemem, platform, totalmem } from "node:os";
import { join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { promisify } from "node:util";
import type {
  BrainConfig,
  ArchitectureChoice,
  StandardHardwareTier as HardwareTier,
  HardwareTier as PublicHardwareTier,
  WorkingMemoryPlanRequest,
  WorkingMemoryResourcePlan
} from "../shared/types";
import { requireUltraWorkstationReady } from "../shared/ultraReadiness";
import { standardArchitecturePublicReady } from "../shared/standardReadiness";
import { basicArchitecturePublicReady } from "../shared/basicReadiness";
import {
  defaultGroundUpWorkingMemoryItems,
  capacityDerivedNativeArchitectureProfile,
  ramFirstNativeArchitectureProfile,
  standardRamFirstNativeArchitectureProfile,
  basicRamFirstNativeArchitectureProfile,
  balancedMeasuredNativeArchitectureProfile,
  groundUpArchitectureProfile,
  type GroundUpArchitectureProfile, type NewStandardArchitectureProfile, type NewBasicArchitectureProfile
} from "./omniArchitectureProfile";
import { makeBasicNativeArchitecture, validateBasicNativeArchitectureDescriptor } from "./basicNativeArchitecture";
import { validateBasicConnectedArchitectureDescriptor } from "./basicConnectedArchitecture";
import { basicSizingInventory } from "./basicSizingInventory";
import type { BasicConnectedSavedResourceProfile } from "./basicConnectedSavedInventory";
import { readBasicPersistedResourceCensus, requireIssuedBasicPersistedCensus, assertBasicPersistedCensusCurrent,
  basicSavedResourceProfile, BasicCensusSourceChangedError, type BasicPersistedResourceCensus } from "./basicPersistedResourceCensus";
import { validateStandardNativeArchitectureDescriptor } from "./standardNativeArchitecture";
import { standardRegionalActivityEnvelope } from "./standardRegionalInventory";
import { nativeCoreInventory, packedOwnerMetadataReserve, packedLearningScratchBytes } from "./nativeCoreInventory";
import { ultraArchitectureProfile, ultraContextGeometry, type UltraArchitectureProfile } from "./ultraArchitectureProfile";
import { initialLearningMaterialsSummary } from "./initialLearningMaterialInventory";
import { validateUltraNativeArchitectureDescriptor, type UltraNativeArchitectureDescriptor } from "./ultraNativeArchitecture";
import { ultraConnectedArchitectureProfile, ultraSavedArchitectureProfile, requireIssuedUltraConnectedProfile,
  type UltraConnectedArchitectureProfile, type UltraConnectedSizingParent } from "./ultraConnectedArchitectureProfile";
import { makeUltraConnectedNativeArchitecture, ultraConnectedArchitectureParents, validateUltraConnectedNativeArchitectureDescriptor,
  type UltraConnectedNativeArchitectureDescriptor } from "./ultraConnectedArchitecture";
import { readUltraPersistedForestCensus, requireIssuedUltraPersistedCensus, ultraPersistedCensusSource,
  assertUltraForestCensusCurrent, UltraCensusSourceChangedError, type UltraPersistedResourceCensus } from "./ultraPersistedResourceCensus";
import type { NativeArchitectureShape } from "./nativeCoreInventory";
import { readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { nativeCheckpointMemory, type SavedTensorShape } from "./nativeCheckpointMemory";
import { connectedResourceProfile, type NativeContextGeometry } from "./connectedResourceProfile";
import { authorizedSpillCapacity } from "./authorizedSpillCapacity";
import { planDeviceResources, validateDeviceResourceSettings } from "./deviceResourcePlan";
import { demandAllocationIncrease } from "./demandAllocation";
import { applyNewBrainBuildHeadroom } from "./newBrainBuildHeadroom";
import { retainedContextPools, checkpointPackedOwnerMinimum, checkpointNonpackedControls, contextCapacity, contextSnapshotBytes, contextColdSpillBytes,
  type RetainedContextPool, type RetainedContextMinimum } from "./retainedContextCapacity";
import type { AuthorizedSpillStorageSnapshot, DeviceResourceSettings, DeviceResourceTopology } from "../shared/deviceResources";
import { isAcceleratorKind, retainedDeviceStorageSupported, nativeDeviceComputeSupported, deviceProjectionSupported, deviceTensorTransportSupported } from "../shared/deviceResources";
import { requireRepositoryAgentDataPreparation, type RepositoryAgentDataPreparation,
  type RepositoryAgentDataStorageDemand, type RuntimeDeviceDeclaration } from "./sharedResourceRegistry";
import {
  validateNativeProjectionComputeProfile,
  type NativeComputeMeasurementCollector,
  type NativeComputeMeasurementRequest,
  type NativeProjectionComputeProfile
} from "./nativeComputeMeasurement";
import {
  adaptiveDiskReserve,
  calculateDiskSpaceReport
} from "./diskSpace";

export { MANDATORY_FREE_DISK_BYTES } from "./diskSpace";

export const GIB = 1024 ** 3;
export const MIB = 1024 ** 2;
export const MODEL_CHECKPOINT_HEADROOM_RATIO = 0.2;
export const MODEL_WORKING_SET_RATIO = 1.2;

// One recurrent/paged memory item is not a dense-attention token. The RAM
// estimate includes an active vector, routing/index metadata, and nearby hot
// synapses. Its colder disk form is packed/compressed independently.
export const RAM_BYTES_PER_MEMORY_ITEM = 4 * 1024;
export const DISK_BYTES_PER_MEMORY_ITEM = 768;

const BENCHMARK_SCHEMA = "omni-storage-benchmark-2";
const BENCHMARK_BYTES = 16 * 1024 * 1024;
const BENCHMARK_RUNS = 3;
const BENCHMARK_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000;
const execFile = promisify(execFileCallback);
// Constructor/sizing DATA is not runtime authority. Source-owned availability
// is product policy, independent of verification or saved descriptor flags.
const BASIC_ARCHITECTURE_BLOCKER = "Basic is disabled by this app's availability policy.";

export interface ResourceSnapshot {
  totalMemoryBytes: number;
  availableMemoryBytes: number;
  diskTotalBytes: number;
  diskFreeBytes: number;
  diskBlockSizeBytes?: number;
}

export interface StorageBenchmark {
  measuredAt: string;
  sampleBytes: number;
  memoryBytesPerSecond: number;
  storageBytesPerSecond: number;
  cacheHit: boolean;
  volumeId?: string;
  storageMetric?: "durable-sequential-write-fsync-median";
}

export interface ResourcePlannerDependencies {
  readResources?: () => Promise<ResourceSnapshot>;
  benchmark?: () => Promise<StorageBenchmark>;
  now?: () => Date;
  /** Explicit main hardware-profiling dependency; never a renderer override. */
  measurementCollector?: NativeComputeMeasurementCollector;
  deviceTopology?: (settings: DeviceResourceSettings) => Promise<DeviceResourceTopology>;
  spillCapacity?: (settings: DeviceResourceSettings, topology: DeviceResourceTopology,
    context: { brainId?: string; selectionId?: string }) => Promise<AuthorizedSpillStorageSnapshot>;
}

/** Private preparation-bound storage review, never a model-fit or executable
 * import grant. Serializing these data fields cannot reproduce its issuer. */
export interface ReviewedStorageEnvelope {
  readonly format: "omni-reviewed-destination-storage-envelope"; readonly version: 1;
  readonly storagePoolMode: "auto" | "manual"; readonly sharedStoragePoolBytes: number;
  readonly maximumStoragePoolBytes: number; readonly requiredStoragePoolBytes: number;
  readonly mandatoryFreeDiskBytes: number; readonly diskFreeBytes: number; readonly diskTotalBytes: number;
  readonly allowed: boolean; readonly blockers: readonly string[]; readonly modelFitEvaluated: false;
}
const reviewedStorageEnvelopes = new WeakMap<object, { preparation: RepositoryAgentDataPreparation;
  demand: Readonly<RepositoryAgentDataStorageDemand> }>();
export function requireReviewedStorageEnvelope(value: unknown, preparation: RepositoryAgentDataPreparation):
  asserts value is ReviewedStorageEnvelope {
  requireRepositoryAgentDataPreparation(preparation);
  if (!value || typeof value !== "object" || reviewedStorageEnvelopes.get(value)?.preparation !== preparation ||
      reviewedStorageEnvelopes.get(value)?.demand !== preparation.storageDemand())
    throw new Error("Destination storage review needs its exact private preparation/planner receipt.");
}

export function parseLinuxMemoryInfo(text: string): {
  totalMemoryBytes: number;
  availableMemoryBytes: number;
} | undefined {
  const values = new Map<string, number>();
  for (const line of text.split(/\r?\n/)) {
    const match = /^([^:]+):\s*(\d+)\s*kB\s*$/i.exec(line.trim());
    if (!match) continue;
    values.set(match[1]!, Number(match[2]!) * 1024);
  }
  const total = values.get("MemTotal");
  const available = values.get("MemAvailable") ?? [
    "MemFree",
    "Buffers",
    "Cached",
    "SReclaimable"
  ].reduce((sum, key) => sum + (values.get(key) ?? 0), 0);
  return total && available
    ? { totalMemoryBytes: total, availableMemoryBytes: available }
    : undefined;
}

/** Apply a Linux cgroup/app memory ceiling to the host memory reading. */
export function applyMemoryLimit(
  host: { totalMemoryBytes: number; availableMemoryBytes: number },
  limitBytes: number | undefined,
  currentBytes: number | undefined
): { totalMemoryBytes: number; availableMemoryBytes: number } {
  if (
    !Number.isFinite(limitBytes) ||
    !Number.isFinite(currentBytes) ||
    (limitBytes as number) <= 0 ||
    (currentBytes as number) < 0 ||
    (limitBytes as number) >= host.totalMemoryBytes
  ) {
    return host;
  }
  const effectiveTotal = Math.floor(limitBytes as number);
  const effectiveAvailable = Math.max(
    0,
    Math.min(
      host.availableMemoryBytes,
      effectiveTotal - Math.floor(currentBytes as number)
    )
  );
  return {
    totalMemoryBytes: effectiveTotal,
    availableMemoryBytes: effectiveAvailable
  };
}

/** OS/app headroom scales down on constrained and mobile-class memory limits. */
export function adaptiveRamReserve(totalMemoryBytes: number): number {
  const total = Math.max(0, safeWhole(totalMemoryBytes));
  if (total <= 0) return 384 * MIB;
  if (total <= 4 * GIB) {
    return Math.min(384 * MIB, Math.max(128 * MIB, Math.ceil(total * 0.09375)));
  }
  if (total <= 8 * GIB) return 512 * MIB;
  if (total <= 16 * GIB) return GIB;
  return Math.min(2 * GIB, Math.max(GIB, Math.ceil(total * 0.0625)));
}

export function parseMacMemory(
  vmStat: string,
  totalMemoryBytes: number
): { totalMemoryBytes: number; availableMemoryBytes: number } | undefined {
  const pageMatch = /page size of\s+(\d+)\s+bytes/i.exec(vmStat);
  if (!pageMatch || !Number.isFinite(totalMemoryBytes) || totalMemoryBytes <= 0) {
    return undefined;
  }
  const pages = new Map<string, number>();
  for (const line of vmStat.split(/\r?\n/).slice(1)) {
    const match = /^([^:]+):\s*(\d+)\.?\s*$/.exec(line.trim());
    if (match) pages.set(match[1]!, Number(match[2]!));
  }
  const reclaimablePages = [
    "Pages free",
    "Pages inactive",
    "Pages purgeable"
  ].reduce((sum, key) => sum + (pages.get(key) ?? 0), 0);
  if (reclaimablePages <= 0) return undefined;
  return {
    totalMemoryBytes,
    availableMemoryBytes: reclaimablePages * Number(pageMatch[1])
  };
}

/**
 * macOS's `vm_stat` buckets are intentionally conservative and can
 * substantially understate memory that the kernel can reclaim without
 * swapping. `memory_pressure -Q` reports that reclaimable system-wide pool.
 * Keep the two probes independent and use the larger *measured* value; neither
 * is allowed to exceed physical memory.
 */
export function parseMacMemoryPressure(
  text: string,
  totalMemoryBytes: number
): number | undefined {
  const match = /System-wide memory free percentage:\s*(\d+(?:\.\d+)?)%/i.exec(
    text
  );
  if (!match || !Number.isFinite(totalMemoryBytes) || totalMemoryBytes <= 0) {
    return undefined;
  }
  const percent = Number(match[1]);
  if (!Number.isFinite(percent) || percent < 0 || percent > 100) {
    return undefined;
  }
  return Math.min(
    Math.floor(totalMemoryBytes),
    Math.max(0, Math.floor((totalMemoryBytes * percent) / 100))
  );
}

export async function measuredSystemMemory(): Promise<{
  totalMemoryBytes: number;
  availableMemoryBytes: number;
}> {
  try {
    if (platform() === "darwin") {
      const [{ stdout: totalText }, { stdout: vmStat }, pressure] = await Promise.all([
        execFile("sysctl", ["-n", "hw.memsize"], { timeout: 2_000 }),
        execFile("vm_stat", [], { timeout: 2_000 }),
        execFile("memory_pressure", ["-Q"], { timeout: 2_000 }).catch(() => ({
          stdout: ""
        }))
      ]);
      const total = Number(totalText.trim());
      const parsed = parseMacMemory(vmStat, total);
      const pressureAvailable = parseMacMemoryPressure(pressure.stdout, total);
      if (parsed) {
        return {
          ...parsed,
          availableMemoryBytes: Math.max(
            parsed.availableMemoryBytes,
            pressureAvailable ?? 0
          )
        };
      }
    } else if (platform() === "linux") {
      const parsed = parseLinuxMemoryInfo(await readFile("/proc/meminfo", "utf8"));
      if (parsed) {
        // cgroup v2 first, then v1. Containers may report host RAM through
        // /proc/meminfo even though the process is allowed much less.
        for (const [limitPath, currentPath] of [
          ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"],
          [
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes"
          ]
        ] as const) {
          try {
            const [limitText, currentText] = await Promise.all([
              readFile(limitPath, "utf8"),
              readFile(currentPath, "utf8")
            ]);
            const limit = limitText.trim() === "max" ? undefined : Number(limitText.trim());
            const current = Number(currentText.trim());
            const constrained = applyMemoryLimit(parsed, limit, current);
            if (constrained.totalMemoryBytes < parsed.totalMemoryBytes) return constrained;
          } catch {
            // This cgroup layout is not active; try the other known layout.
          }
        }
        return parsed;
      }
    } else if (platform() === "win32") {
      // libuv implements Node's totalmem/freemem on Windows with
      // GlobalMemoryStatusEx, which is the native physical-memory source.
      return {
        totalMemoryBytes: totalmem(),
        availableMemoryBytes: freemem()
      };
    }
  } catch {
    // Fall through to the portable Node probe.
  }
  return {
    totalMemoryBytes: totalmem(),
    availableMemoryBytes: freemem()
  };
}

/** Physical transfer room from the OS availability probe, after its existing
 * system reserve. On Darwin/Linux, raw free pages exclude reclaimable cache;
 * min(verified availability, freemem()) would discard that measured capacity.
 * This number is not an owner/global RAM grant or pending-allocation credit. */
export function systemTransferHeadroomBytes(memory: {
  totalMemoryBytes: number; availableMemoryBytes: number;
}): number {
  const total = memory.totalMemoryBytes, available = memory.availableMemoryBytes;
  if (!Number.isSafeInteger(total) || total <= 0 || !Number.isSafeInteger(available) || available < 0 || available > total)
    throw new Error("Output receive awaits a verified physical memory capacity reading.");
  return Math.max(0, available - adaptiveRamReserve(total));
}

/** Adjustable allocation policy, not an architecture or intelligence score.
 * Smaller physical RAM pools need a larger relative share; larger machines
 * retain more headroom. Current free RAM never changes the saved ceiling.
 * Keep ResourcePolicy._adaptive_system_ram_share numerically identical.
 */
export function automaticSystemRamSharePercent(totalMemoryBytes: number, storageBytesPerSecond: number): number {
  const physicalRamBytes = safeWhole(totalMemoryBytes);
  const capacityProgress = Math.max(0, Math.min(1,
    Math.log2(Math.max(8 * GIB, physicalRamBytes) / (8 * GIB)) / 3));
  const storageRate = roundedStorageBytesPerSecond(storageBytesPerSecond);
  const slowDriveRelief = (storageRate > 0 && storageRate < 100 * MIB ? 5
    : storageRate > 0 && storageRate < 500 * MIB ? 2.5 : 0) * (1 - capacityProgress);
  return Math.round(Math.max(30, Math.min(75, 75 - 45 * capacityProgress + slowDriveRelief)));
}

// All new architecture choices share the same minimum. Auto and Extended
// remain derived from the measured model/device envelope, without a product
// maximum. Authenticated smaller saved windows use enforceContextFloor:false.
export const CONTEXT_FLOOR_TOKENS_BY_TIER: Record<HardwareTier, number> = {
  micro: 2_048,
  personal: 2_048,
  gpu: 2_048,
  workstation: 2_048
};

// Native rotary positions and streamed attention have no product window cap.
// JSON/token indexes remain exact safe integers; physical admission is lower.
export const DEFAULT_MODEL_CONTEXT_LIMIT_TOKENS = Number.MAX_SAFE_INTEGER;
const CONTEXT_TOKEN_QUANTUM = 256;

const CONTEXT_MODEL_SHAPE_BY_TIER: Record<
  HardwareTier,
  { hiddenSize: number; layers: number }
> = {
  // Conservative fallback for standalone planning without a verified native
  // architecture or checkpoint shape. Product Builds pass their exact profile.
  micro: { hiddenSize: 2_048, layers: 24 },
  personal: { hiddenSize: 2_048, layers: 24 },
  gpu: { hiddenSize: 2_048, layers: 32 },
  workstation: { hiddenSize: 2_048, layers: 32 }
};

// Electron, the supervised worker, tokenizer state, and routing metadata are
// resident alongside the native core. Auto accounts for that baseline instead
// of pretending raw tensor bytes are the entire process working set.
const BASE_RUNTIME_MEMORY_BYTES = 256 * MIB;

const TRAINING_WINDOW_BY_TIER: Record<HardwareTier, number> = {
  micro: 256,
  personal: 1024,
  gpu: 2048,
  workstation: 4096
};

function positiveIntegerText(value: unknown): string | undefined {
  if (typeof value !== "string" && typeof value !== "number") return undefined;
  const text = String(value).trim();
  if (!/^\d+$/.test(text)) return undefined;
  const normalized = text.replace(/^0+(?=\d)/, "");
  return normalized === "0" ? undefined : normalized;
}

function compareIntegerText(left: string, right: string): number {
  const a = left.replace(/^0+(?=\d)/, "");
  const b = right.replace(/^0+(?=\d)/, "");
  if (a.length !== b.length) return a.length < b.length ? -1 : 1;
  return a === b ? 0 : a < b ? -1 : 1;
}

function boundedPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(95, Math.round(value)));
}

function safeWhole(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.floor(value)));
}

/** The existing Auto/manual reservation law, shared without changing model,
 * context or runtime planning. This arithmetic alone issues no allocation. */
function selectSharedStoragePool(input: {
  storagePoolMode: "auto" | "manual"; requestedStoragePoolText?: string;
  requiredStoragePoolBytes: number; minimumStoragePoolBytes: number; maximumStoragePoolBytes: number;
  admissionScope: "capacity" | "existing-runtime";
}) {
  const { storagePoolMode, requestedStoragePoolText, requiredStoragePoolBytes,
    minimumStoragePoolBytes, maximumStoragePoolBytes, admissionScope } = input;
  const manualStoragePoolValid = storagePoolMode !== "manual" || requestedStoragePoolText !== undefined;
  const requestedStoragePoolFits = requestedStoragePoolText !== undefined &&
    compareIntegerText(requestedStoragePoolText, String(maximumStoragePoolBytes)) <= 0;
  const staleAutoReservationRightSized = admissionScope === "capacity" && storagePoolMode === "auto" &&
    minimumStoragePoolBytes > maximumStoragePoolBytes && requiredStoragePoolBytes <= maximumStoragePoolBytes;
  const retainedAutoMinimumStoragePoolBytes = storagePoolMode === "auto" &&
    (admissionScope === "existing-runtime" || minimumStoragePoolBytes <= maximumStoragePoolBytes) ? minimumStoragePoolBytes : 0;
  const sharedStoragePoolBytes = storagePoolMode === "manual"
    ? requestedStoragePoolFits || admissionScope === "existing-runtime" && requestedStoragePoolText !== undefined
      ? Number(requestedStoragePoolText) : 0
    : Math.max(requiredStoragePoolBytes, retainedAutoMinimumStoragePoolBytes);
  return { manualStoragePoolValid, requestedStoragePoolFits, staleAutoReservationRightSized, sharedStoragePoolBytes };
}

/** Persist measured byte rates without leaking fractional timing noise. */
export function roundedStorageBytesPerSecond(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0;
  return Math.max(
    1,
    Math.min(Number.MAX_SAFE_INTEGER, Math.round(value))
  );
}

function tierForConfig(config?: BrainConfig, fallback: HardwareTier = "personal"): HardwareTier {
  const mode = config?.workingMemoryMode;
  void mode;
  return fallback;
}

function prospectiveGroundUpWorkingMemoryItems(
  request: WorkingMemoryPlanRequest,
  hardwareTier: HardwareTier,
  config?: BrainConfig
): number {
  const requested = positiveIntegerText(request.requestedItems);
  if (request.mode === "manual" && requested !== undefined) {
    const numeric = Number(requested);
    if (Number.isSafeInteger(numeric) && numeric > 0) return numeric;
  }
  if (
    request.mode === "manual" &&
    Number.isSafeInteger(config?.workingMemorySlots) &&
    (config?.workingMemorySlots ?? 0) > 0
  ) {
    return config!.workingMemorySlots;
  }
  return defaultGroundUpWorkingMemoryItems(hardwareTier, request.mode);
}

export interface PlanWorkingMemoryInput {
  /** Main-only workload admission; never a renderer-requested model resize. */
  autoIncreaseSystemRam?: boolean;
  /** Internal re-evaluation of the same exact model/context at a safe ceiling. */
  effectiveSystemRamBudgetBytes?: number;
  /** Main-derived resident source/history custody beyond ordinary KV/index. */
  sourceActivityEnvelope?: { fixedBytes: number; perTokenBytes: number };
  /** Main-derived current tensor-storage pools; never renderer capacity authority. */
  retainedContextPools?: RetainedContextPool[];
  spillStorage?: AuthorizedSpillStorageSnapshot;
  allowStorageSpill?: boolean;
  request: WorkingMemoryPlanRequest;
  resources: ResourceSnapshot;
  benchmark: StorageBenchmark;
  hardwareTier: HardwareTier;
  modelBytes: number;
  /** Host-only module/registry/cache allowance; it is not checkpoint payload. */
  runtimeMetadataReserveBytes?: number;
  /** Exact project-owned architecture accounting for a new native build. */
  architectureProfile?: GroundUpArchitectureProfile | NewStandardArchitectureProfile | NewBasicArchitectureProfile | BasicConnectedSavedResourceProfile;
  acceleratorAvailable?: boolean;
  modelContextLimitTokens?: number;
  modelHiddenSize?: number;
  modelLayers?: number;
  modelContextGeometry?: NativeContextGeometry;
  maximumNativeBufferBytes?: number;
  maximumPackedOwnerBytes?: number;
  nonpackedControlBytes?: number;
  modelUpdateScratchBytes?: number;
  /** Saved learned latent geometry, independent of runtime context mode. */
  modelWorkspaceSlots?: number;
  fixedWorkingMemoryItems?: number;
  /**
   * Existing device-wide Auto reservation. Auto may grow this ceiling but
   * must not silently shrink it when a later settings preflight does not have
   * the original dataset byte count available.
   */
  minimumStoragePoolBytes?: number;
  /** Existing checkpoint admission does not reserve future growth again. */
  admissionScope?: "capacity" | "existing-runtime";
  /** Existing checkpoints may retain a smaller recorded context. */
  enforceContextFloor?: boolean;
}

type UltraPolicyPlanInput = Omit<PlanWorkingMemoryInput, "architectureProfile" | "hardwareTier"> & {
  hardwareTier: "workstation";
  architectureProfile: UltraArchitectureProfile;
};
type UltraPolicyResourcePlan = Omit<WorkingMemoryResourcePlan, "architecture" | "nativeArchitecture"> & {
  architecture?: UltraArchitectureProfile;
  nativeArchitecture?: UltraNativeArchitectureDescriptor;
};
type UltraConnectedPolicyPlanInput = Omit<PlanWorkingMemoryInput, "architectureProfile" | "hardwareTier"> & {
  hardwareTier: "workstation";
  architectureProfile: UltraConnectedArchitectureProfile;
};
type UltraConnectedPolicyResourcePlan = Omit<WorkingMemoryResourcePlan, "architecture" | "nativeArchitecture"> & {
  architecture?: UltraConnectedArchitectureProfile;
};
type PolicyResourcePlan = Omit<WorkingMemoryResourcePlan, "architecture" | "nativeArchitecture"> & {
  architecture?: WorkingMemoryResourcePlan["architecture"] | UltraArchitectureProfile | UltraConnectedArchitectureProfile;
  nativeArchitecture?: WorkingMemoryResourcePlan["nativeArchitecture"] | UltraNativeArchitectureDescriptor;
};

export function planWorkingMemory(input: UltraPolicyPlanInput): UltraPolicyResourcePlan;
export function planWorkingMemory(input: UltraConnectedPolicyPlanInput): UltraConnectedPolicyResourcePlan;
export function planWorkingMemory(input: PlanWorkingMemoryInput): WorkingMemoryResourcePlan;
export function planWorkingMemory(input: PlanWorkingMemoryInput | UltraPolicyPlanInput | UltraConnectedPolicyPlanInput): PolicyResourcePlan {
  const evaluate = (selected: typeof input): PolicyResourcePlan => {
    const balanced = planWorkingMemoryCandidate(selected, "balanced");
    if (selected.request.mode !== "manual" || balanced.allowed) return balanced;
    // Keep the existing cold-core candidate; raising an opted-in allocation
    // must not replace paging, manufacture fit, or change learned geometry.
    const minimum = planWorkingMemoryCandidate(selected, "minimum-core");
    if (minimum.allowed) return minimum;
    return minimum.context.maximumTokens > balanced.context.maximumTokens ? minimum : balanced;
  };
  const baseline = evaluate(input);
  const profile = input.architectureProfile;
  const format = profile && "nativeArchitecture" in profile ? profile.nativeArchitecture?.formatVersion : undefined;
  if (!input.autoIncreaseSystemRam || baseline.allowed || input.effectiveSystemRamBudgetBytes !== undefined
      || format === 6 || format === 7) return baseline;
  const maximum = baseline.resources.safeRamPoolBytes, current = baseline.resources.systemRamBudgetBytes;
  if (maximum <= current) return baseline;
  // Probe only this already-selected profile/checkpoint. Re-entering a fresh
  // width/depth search here could turn more RCC into a different brain.
  const fixedInput = { ...input, autoIncreaseSystemRam: false,
    ...(baseline.selectedItems > 0 ? { fixedWorkingMemoryItems: baseline.selectedItems } : {}) };
  const at = (bytes: number) => evaluate({ ...fixedInput, effectiveSystemRamBudgetBytes: bytes });
  if (!at(maximum).allowed) return baseline;
  let lower = current, upper = maximum;
  for (let step = 0; step < 32 && upper - lower > MIB; step += 1) {
    const middle = lower + Math.floor((upper - lower) / 2);
    if (at(middle).allowed) upper = middle; else lower = middle;
  }
  const raised = demandAllocationIncrease({ currentCeilingBytes: current, capacityBytes: maximum,
    authorizedMaximumBytes: maximum, requiredBytes: upper, enabled: true, autoIncrease: true });
  const result = at(raised.ceilingBytes);
  if (!result.allowed) return baseline;
  return { ...result, resources: { ...result.resources, systemRamBaselineBudgetBytes: current,
    systemRamEffectivePercent: raised.effectivePercent ?? undefined, systemRamPlannedDemandBytes: upper }, warnings: [...result.warnings,
      "RAM auto-increase raised the effective allocation for this selected workload without changing the saved percentage or neural geometry. Actual runtime usage and the current Main grant still gate each operation."] };
}

function planWorkingMemoryCandidate(input: PlanWorkingMemoryInput | UltraPolicyPlanInput | UltraConnectedPolicyPlanInput,
  corePlacement: "balanced" | "minimum-core"): PolicyResourcePlan {
  const { request, resources, hardwareTier } = input;
  const architectureProfile = input.architectureProfile;
  const ultraProfile = architectureProfile?.hardwareTier === "ultra-workstation" ? architectureProfile : undefined;
  const legacyProfile = architectureProfile?.hardwareTier !== "ultra-workstation" ? architectureProfile : undefined;
  const basicBirth = legacyProfile?.nativeArchitecture?.formatVersion === 6 || legacyProfile?.nativeArchitecture?.formatVersion === 7
    ? legacyProfile.nativeArchitecture : undefined;
  const standardBirth = legacyProfile?.nativeArchitecture?.formatVersion === 5 ? legacyProfile.nativeArchitecture : undefined;
  const sourceActivity = input.sourceActivityEnvelope ?? (standardBirth ? standardRegionalActivityEnvelope(
    standardBirth.shape.dModel, standardBirth.regional.regions, standardBirth.regional.revisits) : undefined);
  if (sourceActivity && ![sourceActivity.fixedBytes, sourceActivity.perTokenBytes].every(value => Number.isSafeInteger(value) && value >= 0)) {
    throw new Error("Native source/history activity needs exact nonnegative RAM accounting.");
  }
  if (ultraProfile?.format === "omni-ultra-connected-resource-profile") requireIssuedUltraConnectedProfile(ultraProfile);
  const benchmark: StorageBenchmark = {
    ...input.benchmark,
    storageBytesPerSecond: roundedStorageBytesPerSecond(
      input.benchmark.storageBytesPerSecond
    )
  };
  const modelBytes = safeWhole(input.modelBytes);
  const runtimeMetadataReserveBytes = safeWhole(input.runtimeMetadataReserveBytes ?? 0);
  const admissionScope = input.admissionScope ?? "capacity";
  const allowStorageSpill = input.allowStorageSpill !== false;
  const selectedDrives = input.spillStorage;
  const diskReserveBytes = adaptiveDiskReserve({
    platform: platform(),
    diskTotalBytes: resources.diskTotalBytes,
    diskFreeBytes: resources.diskFreeBytes
  });
  const checkpointHeadroomBytes = Math.ceil(
    modelBytes * MODEL_CHECKPOINT_HEADROOM_RATIO
  );
  const initialModelWriteBytes = architectureProfile ? modelBytes : 0;
  const immutableOriginWriteBytes = architectureProfile ? modelBytes : 0;
  const checkpointWriteBytes = safeWhole(
    immutableOriginWriteBytes + checkpointHeadroomBytes
  );
  const fixedBuildWriteBytes = safeWhole(
    initialModelWriteBytes + checkpointWriteBytes
  );
  // A native checkpoint includes non-weight metaplastic/router metadata.
  // Runtime residency is based on packed ternary learned weights plus a
  // conservative metadata reserve, never a full-precision learned mirror.
  const modelWorkingSetBytes = Math.ceil(
    (architectureProfile?.residentInferenceStateBytes ?? (modelBytes + runtimeMetadataReserveBytes)) *
      MODEL_WORKING_SET_RATIO
  );
  const ramReserveBytes = adaptiveRamReserve(resources.totalMemoryBytes);
  // Capacity is a persisted commitment derived from physical RAM, not a
  // snapshot of whatever happens to be free while Build is open. Current
  // pressure is reported separately below so another application can make the
  // cortex wait/retry, but can never silently shrink its configured brain.
  const safeRamPoolBytes = Math.max(
    0,
    safeWhole(resources.totalMemoryBytes) - ramReserveBytes
  );
  const availableSafeRamBytes = Math.max(
    0,
    Math.min(safeWhole(resources.availableMemoryBytes), safeWhole(resources.totalMemoryBytes)) -
      ramReserveBytes
  );
  const requestedSystemShare = request.systemRamSharePercent;
  const storageClass = benchmark.storageBytesPerSecond < 100 * 1024 * 1024
    ? "slow-storage" as const
    : benchmark.storageBytesPerSecond < 500 * 1024 * 1024
      ? "moderate-storage" as const
      : "fast-storage" as const;
  const contextShape = CONTEXT_MODEL_SHAPE_BY_TIER[hardwareTier];
  const modelHiddenSize = Math.max(
    1,
    safeWhole(input.modelHiddenSize ?? contextShape.hiddenSize)
  );
  const modelLayers = input.modelContextGeometry?.attentionLayers ?? Math.max(
    1,
    safeWhole(input.modelLayers ?? contextShape.layers)
  );
  // Ultra retains an additional cortical readout stream. Reserve one extra
  // pair of metadata/page envelopes without inventing an attention layer.
  const contextAccountingLayers = modelLayers + (ultraProfile ? 1 : 0);
  // Packed learned weights are ternary; attention activations are float32.
  // Two K/V arrays per layer are paged independently from transient tiles.
  const estimatedKvActivationBytesPerToken = input.modelContextGeometry?.kvBytesPerToken ?? modelLayers * modelHiddenSize * 8;
  const residentTokenBytesPerToken = 96;
  // Conservative Python descriptor/path/checksum allowance, not tensor bytes.
  // The worker coalesces incremental tails into bounded 256-token pages.
  let pageTokens = 256;
  let contextMetadataBytesPerToken = Math.ceil(2048 * 2 * contextAccountingLayers / pageTokens);
  let residentIndexBytesPerToken = residentTokenBytesPerToken + contextMetadataBytesPerToken + (sourceActivity?.perTokenBytes ?? 0);
  const workspaceSlots = input.modelWorkspaceSlots ?? architectureProfile?.workspaceLatents ?? 8;
  let workspaceResidentBytes = input.modelContextGeometry
    ? input.modelContextGeometry.workspaceStateBytes + input.modelContextGeometry.connectedActivityBytes
    : Math.ceil(4 * workspaceSlots * (2 * modelHiddenSize + 1));
  workspaceResidentBytes += sourceActivity?.fixedBytes ?? 0;
  const modelContextLimitTokens = Math.max(
    8,
    safeWhole(
      input.modelContextLimitTokens ?? DEFAULT_MODEL_CONTEXT_LIMIT_TOKENS
    )
  );
  const contextFloorTokens = CONTEXT_FLOOR_TOKENS_BY_TIER[hardwareTier];
  const acceleratorAvailable =
    basicBirth ? false : input.acceleratorAvailable ?? request.acceleratorAvailable ??
      (hardwareTier === "gpu" || hardwareTier === "workstation");
  const estimatedResidentModelBytes = architectureProfile
    ? Math.max(
        8 * MIB,
        architectureProfile.residentInferenceStateBytes +
          architectureProfile.packedUpdateScratchBytes + (architectureProfile.packedForwardTensorReserveBytes ?? 0),
        architectureProfile.minimumTrainingStateBytes
      )
    : Math.max(512 * MIB, Math.ceil(modelBytes * 1.5) + 128 * MIB,
        modelBytes + (input.modelUpdateScratchBytes ?? 0) + 128 * MIB) + runtimeMetadataReserveBytes;
  const fullFoundationRuntimeBytes =
    Math.max(modelWorkingSetBytes, estimatedResidentModelBytes) +
    BASE_RUNTIME_MEMORY_BYTES;
  const maximumPackedOwnerBytes = input.maximumPackedOwnerBytes ?? architectureProfile?.maximumProjectionBytes;
  const descriptor = legacyProfile?.nativeArchitecture;
  const inventory = descriptor?.formatVersion === 6
    ? basicSizingInventory(descriptor.shape, descriptor.constructorPlan.nonModuleLearnedMemory.seed).inventory
    : descriptor?.formatVersion === 7 ? undefined : descriptor?.inventory;
  const nonpackedControlBytes = input.nonpackedControlBytes ?? ultraProfile?.nonpackedControlBytes ?? (inventory
    ? inventory.routerNonweightTensorBytes + inventory.freshRouteControlBytes + inventory.liquidStateBytes : undefined);
  const actualManualCoreMinimum = request.mode === "manual" && maximumPackedOwnerBytes !== undefined && nonpackedControlBytes !== undefined
    ? ultraProfile?.minimumReadTileResidencyBytes ?? Math.max(8 * MIB, maximumPackedOwnerBytes + nonpackedControlBytes + (architectureProfile?.pythonOwnerMetadataReserveBytes ?? runtimeMetadataReserveBytes))
    : undefined;
  const minimumLayerResidencyBytes = ultraProfile?.minimumReadTileResidencyBytes ?? actualManualCoreMinimum ?? (legacyProfile
    ? Math.max(
        8 * MIB,
        legacyProfile.fixedControlBufferReserveBytes +
          legacyProfile.pythonOwnerMetadataReserveBytes +
          legacyProfile.packedMetaplasticityReserveBytes +
          legacyProfile.packedWorkspaceTableBytes +
          legacyProfile.workspaceConnectionStateBytes +
          legacyProfile.packedUpdateScratchBytes +
          (legacyProfile.packedForwardTensorReserveBytes ?? 0) +
          Math.ceil(
            (legacyProfile.packedLearnedStateBytes -
              legacyProfile.packedWorkspaceTableBytes - legacyProfile.workspaceConnectionStateBytes) /
              Math.max(1, legacyProfile.layers)
          ),
        legacyProfile.maximumProjectionBytes + legacyProfile.packedUpdateScratchBytes +
          (legacyProfile.packedForwardTensorReserveBytes ?? 0) +
          legacyProfile.fixedControlBufferReserveBytes + legacyProfile.pythonOwnerMetadataReserveBytes
      )
    : Math.max(input.modelUpdateScratchBytes ?? 0,
        192 * MIB,
        Math.min(512 * MIB, Math.floor((estimatedResidentModelBytes - runtimeMetadataReserveBytes) / 4))
      ) + runtimeMetadataReserveBytes);
  const minimumFoundationContextTokens = Math.min(
    256,
    modelContextLimitTokens
  );
  const minimumContextWorkspaceBytes = Math.max(8 * MIB,
    workspaceResidentBytes + minimumFoundationContextTokens *
      (estimatedKvActivationBytesPerToken + residentIndexBytesPerToken));
  // Model size and architecture cannot silently increase the selected RAM
  // ceiling. Use admitted paging or an explicit revised allocation instead.
  const autoSystemRamSharePercent = automaticSystemRamSharePercent(
    resources.totalMemoryBytes, benchmark.storageBytesPerSecond);
  const manualSystemShareValid =
    request.systemRamMode !== "manual" ||
    (typeof requestedSystemShare === "number" &&
      Number.isFinite(requestedSystemShare) &&
      requestedSystemShare >= 30 &&
      requestedSystemShare <= 100);
  const systemRamMode = request.systemRamMode ?? "auto";
  const systemRamSharePercent =
    systemRamMode === "manual" && manualSystemShareValid
      ? Math.round(requestedSystemShare as number)
      : autoSystemRamSharePercent;
  const baselineSystemRamBudgetBytes = Math.floor(
    safeRamPoolBytes * systemRamSharePercent / 100
  );
  const override = input.effectiveSystemRamBudgetBytes;
  if (override !== undefined && (!Number.isSafeInteger(override) || override < baselineSystemRamBudgetBytes || override > safeRamPoolBytes)) {
    throw new Error("Effective RAM admission must stay between the selected baseline and measured safe capacity.");
  }
  const systemRamBudgetBytes = override ?? baselineSystemRamBudgetBytes;
  const safeRamBytes = Math.min(safeRamPoolBytes, systemRamBudgetBytes);
  const currentOmniAvailableBytes = Math.min(
    systemRamBudgetBytes,
    availableSafeRamBytes
  );
  const currentOmniShortfallBytes = Math.max(
    0,
    systemRamBudgetBytes - currentOmniAvailableBytes
  );
  const usableDiskAfterReserveBytes = Math.max(
    0,
    resources.diskFreeBytes - diskReserveBytes - fixedBuildWriteBytes
  );
  const minimumResidentFoundationBytes =
    BASE_RUNTIME_MEMORY_BYTES + minimumLayerResidencyBytes;
  // Match the worker's one shared post-baseline 55/30/15 envelope. Full packed
  // core residency is preferred; cold core and K/V can spill independently.
  const residualRamBytes = Math.max(0, safeRamBytes - BASE_RUNTIME_MEMORY_BYTES);
  const transferBudgetBytes = Math.floor(residualRamBytes * 0.15);
  const attentionWidths = input.modelContextGeometry?.leaves.map(leaf => leaf.width) ?? [modelHiddenSize];
  const maximumAttentionWidth = Math.max(modelHiddenSize, ...attentionWidths);
  pageTokens = Math.max(1, Math.min(256, Math.floor(transferBudgetBytes / Math.max(1, 16 * maximumAttentionWidth))));
  const retainedContextPageBytes = Math.max(...attentionWidths.map(width =>
    Math.max(1, Math.min(256, Math.floor(transferBudgetBytes / Math.max(1, 16 * width)))) * width * 4));
  contextMetadataBytesPerToken = Math.ceil(2048 * 2 * contextAccountingLayers / pageTokens);
  residentIndexBytesPerToken = residentTokenBytesPerToken + contextMetadataBytesPerToken + (sourceActivity?.perTokenBytes ?? 0);
  const querySlotsPerChunk = Math.max(1, Math.min(256, workspaceSlots,
    Math.floor(transferBudgetBytes / Math.max(1, 64 * modelHiddenSize))));
  const queryChunks = input.modelContextGeometry ? input.modelContextGeometry.leaves.reduce((sum, leaf) => sum
    + Math.ceil(leaf.workspaceSlots / Math.max(1, Math.min(256, leaf.workspaceSlots, Math.floor(transferBudgetBytes / Math.max(1, 64 * leaf.width))))), 0)
    : Math.ceil(workspaceSlots / querySlotsPerChunk);
  workspaceResidentBytes += queryChunks * 8192 + 4096 * modelLayers;
  const defaultDiskUnit = Math.max(platform() === "win32" ? 65536 : 4096, safeWhole(resources.diskBlockSizeBytes ?? 16384));
  const diskBlockSizeBytes = selectedDrives?.groups.reduce((largest, group) => Math.max(largest, group.allocationUnitBytes), defaultDiskUnit) ?? defaultDiskUnit;
  const pagedKvBytesPerToken = estimatedKvActivationBytesPerToken + Math.ceil(2 * contextAccountingLayers * diskBlockSizeBytes / pageTokens);
  const manualCoreRebalance = corePlacement === "minimum-core" && request.mode === "manual"
    && maximumPackedOwnerBytes !== undefined && maximumPackedOwnerBytes > 0;
  const plannedResidentModelBytes = Math.min(estimatedResidentModelBytes, manualCoreRebalance
    ? minimumLayerResidencyBytes : Math.max(minimumLayerResidencyBytes, Math.floor(residualRamBytes * 0.55)));
  const planningFoundationResidentBytes = BASE_RUNTIME_MEMORY_BYTES + plannedResidentModelBytes;
  const safeRamAfterModelBytes = Math.max(
    0,
    safeRamBytes - planningFoundationResidentBytes
  );
  const contextResidentBudgetBytes = Math.max(0, manualCoreRebalance
    ? safeRamAfterModelBytes - transferBudgetBytes
    : Math.min(safeRamAfterModelBytes - Math.floor(residualRamBytes * 0.15), Math.floor(residualRamBytes * 0.30)));
  const trainingSourceBytes = safeWhole(request.trainingSourceBytes ?? 0);
  const trainingScratchBytes = Math.max(512 * MIB,
    Math.ceil(trainingSourceBytes * 0.1), Math.ceil(modelBytes * 0.5));
  const requestedItemReserve = safeWhole(Number(positiveIntegerText(request.requestedItems) ?? 0));
  const baseGrowthHeadroomBytes = Math.max(2 * GIB, Math.ceil(modelBytes * 1.2),
    Math.ceil(requestedItemReserve * DISK_BYTES_PER_MEMORY_ITEM * 0.5));
  const plannedModelSpillBytes = Math.max(0, estimatedResidentModelBytes - plannedResidentModelBytes);
  const plannedCoreScratchBytes = plannedModelSpillBytes > 0
    ? Math.max(64 * MIB, Math.ceil(plannedModelSpillBytes * 1.25) + 8 * MIB) : 0;
  const primaryPoolCapacityBytes = Math.max(0, resources.diskFreeBytes - diskReserveBytes);
  // Only locally authorized, physically distinct groups add placement capacity.
  // The primary drive still owns all checkpoints, origins and persistent data.
  const maximumStoragePoolBytes = safeWhole(primaryPoolCapacityBytes + (selectedDrives?.groups
    .filter((group) => !group.primaryVolume).reduce((total, group) => total + group.ceilingBytes, 0) ?? 0));
  const storagePoolMode = request.storagePoolMode ?? "auto";
  const requestedStoragePoolText = positiveIntegerText(request.storagePoolBytes);
  const boundedStoragePoolCapacity = storagePoolMode === "manual"
    ? Math.min(maximumStoragePoolBytes, safeWhole(Number(requestedStoragePoolText ?? 0)))
    : maximumStoragePoolBytes;
  const primaryRequiredBytes = admissionScope === "existing-runtime" ? checkpointHeadroomBytes
    : fixedBuildWriteBytes + trainingScratchBytes + baseGrowthHeadroomBytes;
  const selectedDriveCapacity = selectedDrives ? authorizedSpillCapacity(selectedDrives, {
    selectedPoolBytes: boundedStoragePoolCapacity, primaryRequiredBytes
  }) : undefined;
  const contextSpillCapacityBytes = allowStorageSpill ? Math.max(0,
    (selectedDriveCapacity?.capacityBytes ?? (boundedStoragePoolCapacity - primaryRequiredBytes)) - plannedCoreScratchBytes) : 0;
  const contextResidentWorkingBytes = Math.max(0, contextResidentBudgetBytes - workspaceResidentBytes);
  const retainedDeviceContextBytes = safeWhole((input.retainedContextPools ?? []).reduce((sum, pool) => sum + pool.budgetBytes, 0));
  // Every selected window must remain serializable on the checkpoint volume,
  // independently of whether optional *runtime* disk spill is enabled.
  const contextCheckpointCapacityBytes = Math.max(0, Math.min(primaryPoolCapacityBytes, boundedStoragePoolCapacity)
    - primaryRequiredBytes - plannedCoreScratchBytes - workspaceResidentBytes);
  const contextSharedStorageCapacityBytes = Math.max(0,
    boundedStoragePoolCapacity - primaryRequiredBytes - plannedCoreScratchBytes - workspaceResidentBytes);
  // Selected-drive capacity constrains runtime cold spill, NOT snapshots.
  // Checkpoints stay on primary even when only extra drives were authorized
  // for spill. The bounded shared pool already caps the deduplicated physical
  // union (primary once + nonprimary groups), while the two independent
  // capacity predicates above constrain primary snapshot and cold placement.
  const capacity = contextCapacity({ ramWorkingBytes: safeWhole(contextResidentWorkingBytes), deviceContextBytes: retainedDeviceContextBytes,
    kvBytesPerToken: safeWhole(estimatedKvActivationBytesPerToken), indexBytesPerToken: safeWhole(residentIndexBytesPerToken),
    modelLimitTokens: modelContextLimitTokens, spillCapacityBytes: safeWhole(contextSpillCapacityBytes),
    pagedKvBytesPerToken: safeWhole(pagedKvBytesPerToken), checkpointCapacityBytes: safeWhole(contextCheckpointCapacityBytes), pageTokens, layers: contextAccountingLayers,
    sharedStorageCapacityBytes: safeWhole(contextSharedStorageCapacityBytes) });
  const residentContextMaximumTokens = capacity.residentMaximumTokens;
  const contextMaximumTokens = capacity.maximumTokens;
  // Auto favors RAM on slow drives. Extended may use the explicitly budgeted
  // attention spill, but storage bandwidth never masquerades as RAM capacity.
  const autoContextRamFraction = Math.min(
    0.82,
    Math.max(
      0.5,
      (storageClass === "fast-storage"
        ? 0.7
        : storageClass === "moderate-storage"
          ? 0.64
          : 0.58) + (acceleratorAvailable ? 0.08 : 0)
    )
  );
  const quantizeContext = (tokens: number): number => {
    const bounded = Math.max(0, Math.min(contextMaximumTokens, safeWhole(tokens)));
    if (bounded < CONTEXT_TOKEN_QUANTUM) return bounded;
    return Math.floor(bounded / CONTEXT_TOKEN_QUANTUM) * CONTEXT_TOKEN_QUANTUM;
  };
  const measuredAutoContext = quantizeContext(
    (contextResidentWorkingBytes + retainedDeviceContextBytes) * autoContextRamFraction /
      (estimatedKvActivationBytesPerToken + residentIndexBytesPerToken)
  );
  const declaredResidentBaseline = architectureProfile?.nativeArchitecture?.sizing.selectionMode === "ram-first-headroom-default"
    ? safeWhole(Number(architectureProfile.nativeArchitecture.sizing.baselineContextTokens)) : 0;
  const developmentalContextBaseline = architectureProfile?.nativeArchitecture?.sizing.selectionMode === "initial-learning-developmental-seed"
    ? safeWhole(Number(architectureProfile.nativeArchitecture.sizing.baselineContextTokens)) : 0;
  // A modest material-derived seed is not permission to consume all freed
  // RAM with a giant text window. Preserve the existing device-derived Auto
  // starting target and leave physical capacity available for growth/manual
  // context. Basic/legacy Auto and the manual maximum remain unchanged.
  const autoContextTarget = developmentalContextBaseline > 0
    ? Math.min(measuredAutoContext, developmentalContextBaseline)
    : Math.max(measuredAutoContext, declaredResidentBaseline);
  const autoContextTokens = residentContextMaximumTokens < contextFloorTokens
    ? residentContextMaximumTokens
    : Math.max(contextFloorTokens, Math.min(residentContextMaximumTokens,
        autoContextTarget));
  const extendedContextTokens = quantizeContext(
    Math.max(
      autoContextTokens,
      autoContextTokens * 1.5,
      autoContextTokens + Math.floor(contextFloorTokens / 2)
    )
  );
  const requestedContextText = positiveIntegerText(
    request.requestedContextTokens
  );
  const requestedContextFits =
    requestedContextText !== undefined &&
    compareIntegerText(
      requestedContextText,
      String(contextMaximumTokens)
    ) <= 0;
  const selectedContextTokens =
    request.mode === "manual" && request.requestedContextTokens !== undefined
      ? requestedContextFits
        ? Number(requestedContextText)
        : 0
      : request.mode === "extended"
        ? extendedContextTokens
        : autoContextTokens;
  const selectedContextIndexBytes = selectedContextTokens * residentIndexBytesPerToken;
  const selectedContextKvBytes = selectedContextTokens * estimatedKvActivationBytesPerToken;
  const selectedContextKvResidentBytes = Math.min(selectedContextKvBytes,
    Math.max(0, contextResidentWorkingBytes - selectedContextIndexBytes));
  const selectedContextDeviceBytes = Math.min(retainedDeviceContextBytes, Math.max(0, selectedContextKvBytes - selectedContextKvResidentBytes));
  const selectedContextSpillBytes = Math.max(0, selectedContextKvBytes - selectedContextKvResidentBytes - selectedContextDeviceBytes);
  const contextCheckpointReserveBytes = contextSnapshotBytes(selectedContextTokens, {
    kvBytesPerToken: estimatedKvActivationBytesPerToken, indexBytesPerToken: residentIndexBytesPerToken, pageTokens, layers: contextAccountingLayers
  }) + workspaceResidentBytes;
  // The full paused snapshot is reserved separately. Runtime spill covers the
  // allocation-rounded cold remainder, not an artificial choose-one tier or
  // a second copy of every hot RAM/VRAM page. New pressure pauses, never crops.
  const contextOffloadBudgetBytes = allowStorageSpill ? contextColdSpillBytes(selectedContextTokens, {
    ramWorkingBytes: contextResidentWorkingBytes, deviceContextBytes: retainedDeviceContextBytes,
    kvBytesPerToken: estimatedKvActivationBytesPerToken, indexBytesPerToken: residentIndexBytesPerToken,
    pagedKvBytesPerToken, pageTokens
  }) : 0;
  const selectedContextResidentBytes = workspaceResidentBytes + selectedContextIndexBytes + selectedContextKvResidentBytes;
  // Maximum-context capacity can borrow cold core cache, but a smaller
  // selected window should retain a fitting model and avoid needless spill.
  const residentModelBytes = manualCoreRebalance ? Math.min(estimatedResidentModelBytes,
    Math.max(minimumLayerResidencyBytes, Math.min(Math.max(minimumLayerResidencyBytes, Math.floor(residualRamBytes * 0.55)),
      safeRamBytes - BASE_RUNTIME_MEMORY_BYTES - selectedContextResidentBytes - transferBudgetBytes))) : plannedResidentModelBytes;
  const residentFoundationBytes =
    BASE_RUNTIME_MEMORY_BYTES + residentModelBytes;
  const modelSpillBytes = Math.max(
    0,
    estimatedResidentModelBytes - residentModelBytes
  );
  const modelOffloadScratchBytes = modelSpillBytes > 0
    ? architectureProfile
      ? Math.max(64 * MIB, Math.ceil(modelSpillBytes * 1.25) + 8 * MIB)
      : Math.max(
          256 * MIB,
          Math.ceil(modelBytes * 1.25) + 64 * MIB
        )
    : 0;
  const ramBytesPerMemoryItem = Math.max(RAM_BYTES_PER_MEMORY_ITEM, 4 * modelHiddenSize + 512);
  const diskBytesPerMemoryItem = Math.max(DISK_BYTES_PER_MEMORY_ITEM, 4 * modelHiddenSize + 512);
  const residentMemoryBytes = Math.max(
    0,
    safeRamBytes - residentFoundationBytes - selectedContextResidentBytes - transferBudgetBytes
  );
  const primaryEphemeralBytes = !selectedDrives || selectedDrives.groups.some((group) => group.primaryVolume)
    ? modelOffloadScratchBytes + contextOffloadBudgetBytes : 0;
  const diskForPagedMemoryBytes = allowStorageSpill ? Math.max(
    0,
    Math.min(usableDiskAfterReserveBytes, boundedStoragePoolCapacity - fixedBuildWriteBytes)
      - primaryEphemeralBytes - contextCheckpointReserveBytes - trainingScratchBytes - baseGrowthHeadroomBytes
  ) : 0;
  const residentItems = safeWhole(
    residentMemoryBytes / ramBytesPerMemoryItem
  );
  const pagedItems = safeWhole(
    diskForPagedMemoryBytes / diskBytesPerMemoryItem
  );
  const sliderMaximumItems = safeWhole(residentItems + pagedItems);

  const autoFastActivityBytes = Math.floor(contextResidentBudgetBytes * 0.20);
  const autoTarget = Math.min(residentItems, Math.max(1,
    safeWhole(autoFastActivityBytes / (ramBytesPerMemoryItem + 2 * modelHiddenSize + 1))));
  const extendedTarget = Math.min(
    sliderMaximumItems,
    Math.max(autoTarget, Math.floor(autoTarget * 1.5))
  );
  const requestedText = positiveIntegerText(request.requestedItems);
  const requestedFits =
    requestedText !== undefined &&
    compareIntegerText(requestedText, String(sliderMaximumItems)) <= 0;
  const fixedItems = input.fixedWorkingMemoryItems;
  if (fixedItems !== undefined && (!Number.isSafeInteger(fixedItems) || fixedItems < 1)) {
    throw new Error("Saved learned workspace capacity is invalid.");
  }
  const selectedItems = fixedItems ?? (
    request.mode === "manual"
      ? request.requestedItems === undefined
        // Context-only edits do not request a new learned workspace size.
        // Keep its Auto baseline instead of scaling by a possibly invalid
        // selectedContext/autoContext ratio and collapsing the feedback to1.
        ? autoTarget
        : requestedFits
          ? Number(requestedText)
          : 0
      : request.mode === "extended"
        ? extendedTarget
        : autoTarget);
  const memorySpillItems = Math.max(0, selectedItems - residentItems);
  const memorySpillBytes = memorySpillItems * diskBytesPerMemoryItem;
  const configuredMemorySpillBytes =
    modelOffloadScratchBytes + memorySpillBytes + selectedContextSpillBytes;
  const offloadRequired = modelSpillBytes > 0 || memorySpillItems > 0 || selectedContextSpillBytes > 0;
  // Source datasets remain referenced in place; this is transactional replay,
  // staging, and recovery space sized from the selected corpus rather than a
  // duplicate of every source byte.
  const futureGrowthHeadroomBytes = Math.max(
    baseGrowthHeadroomBytes,
    Math.ceil(selectedItems * DISK_BYTES_PER_MEMORY_ITEM * 0.5)
  );
  const requiredStoragePoolBytes = safeWhole(
    fixedBuildWriteBytes +
      modelOffloadScratchBytes +
      memorySpillBytes +
      contextOffloadBudgetBytes +
      contextCheckpointReserveBytes +
      trainingScratchBytes +
      futureGrowthHeadroomBytes
  );
  const diskSpace = calculateDiskSpaceReport({
    diskTotalBytes: resources.diskTotalBytes,
    diskFreeBytes: resources.diskFreeBytes,
    mandatoryReserveBytes: diskReserveBytes,
    components: {
      selectedDatasetBytes: trainingSourceBytes,
      modelBytes: initialModelWriteBytes,
      checkpointBytes: checkpointWriteBytes + contextCheckpointReserveBytes,
      maximumWorkingMemorySpillBytes:
        admissionScope === "existing-runtime" ? 0 : memorySpillBytes + (primaryEphemeralBytes > 0 ? contextOffloadBudgetBytes : 0),
      futureGrowthBytes:
        admissionScope === "existing-runtime" ? 0 : futureGrowthHeadroomBytes,
      operationWriteBytes: admissionScope === "existing-runtime"
        ? 0
        : (primaryEphemeralBytes > 0 ? modelOffloadScratchBytes : 0) + trainingScratchBytes
    }
  });
  const minimumStoragePoolBytes = safeWhole(input.minimumStoragePoolBytes ?? 0);
  // Auto reservations are reusable capacity hints, not irrevocable disk
  // allocations. Preserve an existing reservation while it still fits behind
  // the mandatory free-space reserve, but do not let an old/high-water value
  // permanently lock a brain out after available disk changes. The current
  // workload still has to fit in full; manual reservations remain strict.
  const { manualStoragePoolValid, staleAutoReservationRightSized, sharedStoragePoolBytes } = selectSharedStoragePool({
    storagePoolMode, requestedStoragePoolText, requiredStoragePoolBytes, minimumStoragePoolBytes, maximumStoragePoolBytes, admissionScope
  });
  const minimumLiveFoundationFits =
    minimumResidentFoundationBytes + selectedContextResidentBytes <= safeRamBytes;
  const diskFitsBase =
    resources.diskFreeBytes >=
    diskReserveBytes + (
      admissionScope === "existing-runtime"
        ? checkpointHeadroomBytes + contextCheckpointReserveBytes
        : fixedBuildWriteBytes + contextCheckpointReserveBytes + (primaryEphemeralBytes > 0 ? modelOffloadScratchBytes : 0)
    );
  const diskFitsSelection =
    !diskSpace.paused;
  const storagePoolFits = admissionScope === "existing-runtime" || (
    Math.max(sharedStoragePoolBytes, selectedDrives?.largestSharedPoolBytes ?? 0) >= requiredStoragePoolBytes &&
    sharedStoragePoolBytes <= maximumStoragePoolBytes
  );
  const manualItemsValid =
    request.requestedItems === undefined || requestedText !== undefined;
  const manualContextValid =
    request.requestedContextTokens === undefined ||
    requestedContextText !== undefined;
  const manualValid =
    request.mode !== "manual" ||
    (manualItemsValid &&
      manualContextValid &&
      (request.requestedItems !== undefined ||
        request.requestedContextTokens !== undefined));
  const itemSelectionFits =
    fixedItems !== undefined ? fixedItems <= sliderMaximumItems :
    request.mode !== "manual" ||
    request.requestedItems === undefined ||
    (requestedFits && selectedItems > 0 && selectedItems <= sliderMaximumItems);
  const contextSelectionFits =
    request.mode !== "manual" ||
    request.requestedContextTokens === undefined ||
    (requestedContextFits &&
      selectedContextTokens > 0 &&
      selectedContextTokens <= contextMaximumTokens);
  const enforceContextFloor = input.enforceContextFloor !== false;
  const blockers: string[] = [];
  const warnings: string[] = [];
  if (basicBirth && !basicArchitecturePublicReady()) blockers.push(BASIC_ARCHITECTURE_BLOCKER);
  if (!Number.isSafeInteger(resources.totalMemoryBytes) || resources.totalMemoryBytes <= 0) {
    blockers.push("Physical RAM capacity measurement is unavailable. Retry measurement before selecting the RAM allocation.");
  }
  if (!allowStorageSpill && offloadRequired) blockers.push("Storage spill is off. Increase the RAM allocation or enable storage spill before loading this selection.");
  if (selectedDriveCapacity) {
    const ephemeralBytes = modelOffloadScratchBytes + contextOffloadBudgetBytes;
    if (ephemeralBytes > selectedDriveCapacity.currentlyAvailableBytes) blockers.push("Selected spill drives are temporarily occupied or have pending writes. The selected context is retained; free space or wait for those operations to finish.");
    const largestFile = Math.max(retainedContextPageBytes, modelSpillBytes > 0 ? input.maximumNativeBufferBytes ?? architectureProfile?.maximumProjectionBytes ?? 0 : 0);
    if (largestFile > selectedDriveCapacity.largestSingleAllocationBytes) blockers.push("No selected drive can hold the largest native page. Increase one drive's allocation; several drives cannot split one mapped page.");
  }
  if (!manualSystemShareValid) {
    blockers.push(
      "The Omni RAM cap must be between 30% and 100% of safely available memory."
    );
  }
  if (!manualStoragePoolValid) {
    blockers.push("Enter a positive whole-number shared storage-pool size.");
  } else if (!storagePoolFits) {
    blockers.push(
      sharedStoragePoolBytes < requiredStoragePoolBytes
        ? `The shared storage pool must be at least ${requiredStoragePoolBytes.toLocaleString()} bytes for the selected model, training scratch, and future neural growth.`
        : "The shared storage pool exceeds the measured free storage after the selected write requirements."
    );
  }
  if (!diskFitsBase) {
    blockers.push(
      (architectureProfile
        ? "Not enough free storage for the native model, immutable origin, candidate headroom, and required state-offload scratch."
        : "Not enough free storage for checkpoint headroom and required state-offload scratch.") +
        (diskReserveBytes > 0 ? ` The selected free-space reserve is ${diskReserveBytes.toLocaleString()} bytes.` : "")
    );
  }
  if (!minimumLiveFoundationFits) {
    blockers.push(
      "The Omni RAM envelope cannot keep the live neural tile, context indexes and runtime resident. Increase the RAM cap or reduce context; cold attention and packed core pages may use the designated storage pool."
    );
  }
  if (enforceContextFloor && contextMaximumTokens < contextFloorTokens) {
    blockers.push(
      `The RAM and designated storage pool cannot fit the ${contextFloorTokens.toLocaleString()}-token device baseline (physical maximum ${contextMaximumTokens.toLocaleString()} tokens).`
    );
  }
  if (!manualValid) {
    blockers.push("Enter a positive whole-number active-context or memory size.");
  } else if (!itemSelectionFits) {
    blockers.push(
      `The requested memory needs more physical RAM and storage than this device can safely provide (safe maximum ${sliderMaximumItems.toLocaleString()} items).`
    );
  }
  if (!contextSelectionFits) {
    blockers.push(
      `The requested active context cannot fit RAM plus the designated storage pool (physical/model maximum ${contextMaximumTokens.toLocaleString()} tokens).`
    );
  } else if (selectedContextTokens < contextFloorTokens) {
    const message =
      `This context is below the ${contextFloorTokens.toLocaleString()}-token device baseline.`;
    if (enforceContextFloor) blockers.push(message);
    else warnings.push(`${message} It is retained only for checkpoint compatibility.`);
  }
  if (!diskFitsSelection && diskFitsBase) {
    blockers.push(
      admissionScope === "existing-runtime"
        ? "The next checkpoint headroom would cross the device-adaptive free-space reserve. Existing neural data remains intact and readable."
        : "The selected working memory would consume storage reserved for checkpoints or cross the device-adaptive free-space boundary."
    );
  }
  if (sliderMaximumItems < 1 && blockers.length === 0) {
    blockers.push("No safe working-memory capacity remains after the model and device reserves.");
  }

  const storageRatio = Math.max(
    0.001,
    Math.min(1, benchmark.storageBytesPerSecond / benchmark.memoryBytesPerSecond)
  );
  const offloadedFraction = offloadRequired
    ? (modelSpillBytes + memorySpillBytes + selectedContextSpillBytes) /
      Math.max(
        1,
        fullFoundationRuntimeBytes +
          selectedContextResidentBytes +
          selectedItems * RAM_BYTES_PER_MEMORY_ITEM
      )
    : 0;
  const estimatedSlowdownPercent = boundedPercent(
    offloadedFraction * (1 - storageRatio) * 100
  );
  if (offloadRequired && minimumLiveFoundationFits && diskFitsSelection) {
    warnings.push(
      `Storage offload is required and is estimated to reduce memory-heavy speed by about ${estimatedSlowdownPercent}%.`
    );
  }
  const minimumCurrentLiveBytes =
    minimumResidentFoundationBytes + minimumContextWorkspaceBytes;
  if (currentOmniAvailableBytes < minimumCurrentLiveBytes) {
    warnings.push(
      `Other applications currently occupy ${currentOmniShortfallBytes.toLocaleString()} bytes of Omni's saved RAM envelope. Close memory-heavy applications; the cortex keeps its configured capacity and waits/retries instead of shrinking it.`
    );
  } else if (currentOmniShortfallBytes > 0) {
    warnings.push(
      `Only ${currentOmniAvailableBytes.toLocaleString()} of ${systemRamBudgetBytes.toLocaleString()} committed RAM bytes are free right now. Close memory-heavy applications for full speed; the saved capacity remains locked and grows into the allocation as the OS releases memory.`
    );
  }
  if (systemRamMode === "manual") {
    if (systemRamSharePercent <= 40) {
      warnings.push(
        "This RAM cap is very low; training will use smaller batches and windows than Auto while still visiting the full dataset."
      );
    } else if (systemRamSharePercent < autoSystemRamSharePercent) {
      warnings.push(
        `This cap is below Auto's ${autoSystemRamSharePercent}% recommendation and will usually train more slowly.`
      );
    }
    if (systemRamSharePercent >= 90) {
      warnings.push(
        "This cap is near the safe-pool boundary; the OS reserve remains protected, but background applications may force training to pause."
      );
    }
  }
  if (admissionScope === "existing-runtime" && diskFitsSelection) {
    warnings.push(
      "Runtime admission reused the existing checkpoint and did not reserve future growth, training scratch, or spill capacity again. Every actual checkpoint and mutation write remains live reserve-gated."
    );
  }
  if (
    storagePoolMode === "auto" &&
    minimumStoragePoolBytes > requiredStoragePoolBytes &&
    minimumStoragePoolBytes <= maximumStoragePoolBytes &&
    sharedStoragePoolBytes <= maximumStoragePoolBytes
  ) {
    warnings.push(
      "The existing shared storage reservation is retained so another brain or a previous training selection does not lose its reusable scratch and growth capacity."
    );
  }
  if (staleAutoReservationRightSized) {
    warnings.push(
      `The previous Auto storage reservation no longer fits behind the device-adaptive free-space reserve. Auto safely right-sized reusable scratch and growth capacity to ${sharedStoragePoolBytes.toLocaleString()} bytes; neural data was not deleted.`
    );
  }
  if (
    storageClass === "slow-storage" &&
    configuredMemorySpillBytes > Math.max(GIB, systemRamBudgetBytes * 0.2)
  ) {
    warnings.push(
      "Heavy spill is projected on slow storage; Auto favors RAM and pauses instead of using storage as per-step virtual memory."
    );
  }
  if (benchmark.memoryBytesPerSecond < 2 * GIB) {
    warnings.push(
      `The bounded RAM-copy check measured ${Math.round(benchmark.memoryBytesPerSecond / MIB)} MiB/s; memory-heavy training may be slower even without storage spill.`
    );
  }
  const suitableMinimum = Math.max(1, Math.floor(autoTarget * 0.6));
  const suitableMaximum = Math.max(
    suitableMinimum,
    Math.min(sliderMaximumItems, Math.ceil(autoTarget * 1.75))
  );
  const suitableContextMaximum = quantizeContext(
    Math.max(
      autoContextTokens,
      autoContextTokens * 1.2,
      autoContextTokens + Math.floor(contextFloorTokens / 4)
    )
  );
  if (request.mode === "manual" && selectedItems > suitableMaximum) {
    warnings.push(
      "This working-context selection is above the device's suitable range and is likely to be slower than Auto."
    );
  }
  if (
    request.mode === "manual" &&
    selectedContextTokens > suitableContextMaximum
  ) {
    warnings.push(
      "This context is above the resource-derived green range. Cold attention may use storage and leave less capacity for training, media and hot neural patterns."
    );
  }
  // The bounded packed-update block needs real training RAM. Activation
  // tensors and temporary gradients are budgeted separately below; none is
  // counted as a resident learned FP32 master or optimizer copy.
  const additionalTrainingStateBytes = architectureProfile
    ? Math.max(
        0,
        architectureProfile.minimumTrainingStateBytes -
          architectureProfile.residentInferenceStateBytes
      )
    : 0;
  const trainingHeadroomBytes = Math.max(
    0,
    safeRamBytes -
      residentFoundationBytes -
      selectedContextResidentBytes -
      Math.min(selectedItems, residentItems) * ramBytesPerMemoryItem -
      additionalTrainingStateBytes
  );
  const requestedWindowTokens = TRAINING_WINDOW_BY_TIER[hardwareTier];
  const requestedPhysicalBatch = hardwareTier === "workstation"
    ? 4
    : hardwareTier === "gpu"
      ? 2
      : 1;
  // A conservative cross-backend activation allowance. The worker performs a
  // second live RAM/VRAM measurement using the exact mutable parameter count.
  const activationBytesPerSample = 512 * 1024 * 1024;
  const physicalBatchSize = Math.max(
    1,
    Math.min(
      requestedPhysicalBatch,
      Math.floor(trainingHeadroomBytes / activationBytesPerSample) || 1
    )
  );
  const windowScale = Math.max(
    0.125,
    Math.min(1, trainingHeadroomBytes / Math.max(1, 2 * activationBytesPerSample))
  );
  const windowTokens = Math.max(
    64,
    Math.min(requestedWindowTokens, Math.floor(requestedWindowTokens * windowScale))
  );
  const gradientAccumulation = Math.max(
    1,
    Math.ceil((requestedPhysicalBatch * 8) / physicalBatchSize)
  );
  const minimumScratchIntervalSeconds =
    storageClass === "slow-storage"
      ? 3600
      : storageClass === "moderate-storage"
        ? 900
        : 300;

  return {
    schemaVersion: 1,
    diskSpace,
    ...(architectureProfile
      ? {
          architecture: {
            ...architectureProfile
          }
        }
      : {}),
    mode: request.mode,
    allowed: blockers.length === 0,
    blockers,
    warnings,
    hardwareTier,
    selectedItems,
    selectedItemsText: String(selectedItems),
    sliderMaximumItems,
    sliderMaximumItemsText: String(sliderMaximumItems),
    suitableRange: {
      minimumItems: suitableMinimum,
      autoItems: autoTarget,
      maximumItems: suitableMaximum,
      extendedItems: extendedTarget
    },
    context: {
      selectedTokens: selectedContextTokens,
      floorTokens: contextFloorTokens,
      autoTokens: autoContextTokens,
      extendedTokens: extendedContextTokens,
      maximumTokens: contextMaximumTokens,
      suitableMinimumTokens: contextFloorTokens,
      suitableMaximumTokens: suitableContextMaximum,
      evidence: {
        source: "measured-device-theoretical-allocation",
        modelHiddenSize,
        modelLayers,
        estimatedResidentMemoryItemBytes: ramBytesPerMemoryItem,
        estimatedPagedMemoryItemBytes: diskBytesPerMemoryItem,
        reservedTrainingTransferBytes: transferBudgetBytes,
        modelContextLimitTokens,
        safeRamAfterModelBytes,
        contextResidentBudgetBytes,
        estimatedKvActivationBytesPerToken,
        contextWorkspaceMultiplier: 1,
        minimumContextWorkspaceBytes,
        selectedContextResidentBytes,
        selectedContextSpillBytes,
        contextOffloadBudgetBytes,
        retainedDeviceContextBytes,
        selectedContextDeviceBytes,
        contextCheckpointReserveBytes,
        contextCheckpointCapacityBytes,
        maximumPackedOwnerBytes,
        nonpackedControlBytes,
        manualCoreRebalance,
        retainedContextPageBytes,
        residentContextMaximumTokens,
        contextSpillCapacityBytes,
        ...(selectedDriveCapacity ? { selectedDriveCapacityBytes: selectedDriveCapacity.capacityBytes,
          selectedDriveAvailableBytes: selectedDriveCapacity.currentlyAvailableBytes } : {}),
        residentTokenBytesPerToken,
        contextMetadataBytesPerToken,
        workspaceResidentBytes,
        pageTokens,
        pagedKvBytesPerToken,
        diskBlockSizeBytes,
        acceleratorAvailable,
        storageClass,
        measuredStorageBytesPerSecond: benchmark.storageBytesPerSecond,
        autoContextRamFraction
      }
    },
    resources: {
      ...resources,
      ramReserveBytes,
      mandatoryFreeDiskBytes: diskReserveBytes,
      checkpointHeadroomBytes,
      usableDiskAfterReserveBytes,
      modelBytes,
      ...(architectureProfile && "exactLogicalParameterCount" in architectureProfile
        ? {
            modelParameterCount:
              architectureProfile.exactLogicalParameterCount,
            modelParameterCountBasis:
              architectureProfile.parameterCountBasis,
            modelStorageBasis: architectureProfile.checkpointByteBasis
          }
        : {}),
      modelWorkingSetBytes,
      modelMetadataReserveBytes: architectureProfile?.pythonOwnerMetadataReserveBytes ?? runtimeMetadataReserveBytes,
      estimatedResidentModelBytes,
      fullFoundationRuntimeBytes,
      minimumLayerResidencyBytes,
      residentFoundationBytes,
      runtimeOverheadBytes: BASE_RUNTIME_MEMORY_BYTES,
      configuredMemorySpillBytes,
      safeRamPoolBytes,
      availableSafeRamBytes,
      systemRamBudgetBytes,
      currentOmniAvailableBytes,
      currentOmniShortfallBytes,
      systemRamMode,
      systemRamSharePercent,
      autoSystemRamSharePercent,
      storagePoolMode,
      sharedStoragePoolBytes,
      requiredStoragePoolBytes,
      maximumStoragePoolBytes,
      trainingSourceBytes,
      trainingScratchBytes,
      futureGrowthHeadroomBytes
    },
    offload: {
      required: offloadRequired,
      residentMemoryItems: Math.min(selectedItems, residentItems),
      pagedMemoryItems: memorySpillItems,
      modelSpillBytes,
      modelOffloadScratchBytes,
      memorySpillBytes,
      contextSpillBytes: selectedContextSpillBytes,
      estimatedSlowdownPercent,
      benchmark: {
        measuredAt: benchmark.measuredAt,
        sampleBytes: benchmark.sampleBytes,
        memoryBytesPerSecond: benchmark.memoryBytesPerSecond,
        storageBytesPerSecond: benchmark.storageBytesPerSecond,
        cacheHit: benchmark.cacheHit
      }
    },
    semantics: {
      unit: "recurrent-paged-memory-item",
      denseAttentionClaim: false,
      contextFloorTokens,
      contextPagedToStorage: selectedContextSpillBytes > 0,
      capacityPersistsAcrossPressure: true,
      storagePoolShareRule: "largest-brain-not-sum",
      hotRamPriority: [
        "currently firing",
        "frequently used",
        "stable or rooted",
        "unfinished activity"
      ],
      spillOrder: [
        "cold scratch trail",
        "replay batches",
        "cold metaplasticity metadata",
        "inactive working patterns",
        "cold attention K/V pages"
      ]
    },
    training: {
      policy: "ram-first-adaptive-streaming",
      physicalBatchSize,
      gradientAccumulation,
      windowTokens,
      allSourceBytesVisited: true,
      scratchMode: "emergency-checkpoint-only",
      scratchUsedAsVirtualRam: false,
      sequentialScratchWrites: true,
      minimumScratchIntervalSeconds,
      storageClass,
      measuredStorageBytesPerSecond: benchmark.storageBytesPerSecond
    }
  };
}

async function defaultResourceSnapshot(path: string): Promise<ResourceSnapshot> {
  const disk = await statfs(path);
  const memory = await measuredSystemMemory();
  return {
    ...memory,
    diskTotalBytes: disk.blocks * disk.bsize,
    diskFreeBytes: disk.bavail * disk.bsize,
    diskBlockSizeBytes: disk.bsize
  };
}

function validBenchmark(
  value: unknown,
  now: Date,
  volumeId: string
): value is StorageBenchmark {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  const measured = Date.parse(String(record.measuredAt ?? ""));
  return (
    Number.isFinite(measured) &&
    measured <= now.getTime() + 5 * 60 * 1000 &&
    now.getTime() - measured <= BENCHMARK_MAX_AGE_MS &&
    record.schema === BENCHMARK_SCHEMA &&
    record.volumeId === volumeId &&
    record.storageMetric === "durable-sequential-write-fsync-median" &&
    record.sampleBytes === BENCHMARK_BYTES &&
    typeof record.memoryBytesPerSecond === "number" &&
    Number.isFinite(record.memoryBytesPerSecond) &&
    record.memoryBytesPerSecond > 0 &&
    typeof record.storageBytesPerSecond === "number" &&
    Number.isFinite(record.storageBytesPerSecond) &&
    record.storageBytesPerSecond > 0
  );
}

async function boundedStorageBenchmark(root: string, now: Date): Promise<StorageBenchmark> {
  const volumeId = String((await stat(root)).dev);
  const cachePath = join(root, ".resource-benchmark-v2.json");
  try {
    const cached = JSON.parse(await readFile(cachePath, "utf8")) as unknown;
    if (validBenchmark(cached, now, volumeId)) return { ...cached, cacheHit: true };
  } catch {
    // A cache miss or corrupt diagnostic cache is safe to replace.
  }

  const sample = Buffer.alloc(BENCHMARK_BYTES, 0xa5);
  const memoryTarget = Buffer.allocUnsafe(BENCHMARK_BYTES);
  const median = (values: number[]): number =>
    [...values].sort((left, right) => left - right)[Math.floor(values.length / 2)] ?? 1;
  const memoryRates: number[] = [];
  for (let run = 0; run < BENCHMARK_RUNS; run += 1) {
    const memoryStart = performance.now();
    for (let index = 0; index < 8; index += 1) sample.copy(memoryTarget);
    const elapsed = Math.max(0.1, performance.now() - memoryStart);
    memoryRates.push((BENCHMARK_BYTES * 8 * 1000) / elapsed);
  }
  // This is a bounded buffer-copy comparison used only by the slowdown
  // estimate; it is not presented as a full DRAM bandwidth benchmark.
  const memoryBytesPerSecond = median(memoryRates);
  const storageRates: number[] = [];
  for (let run = 0; run < BENCHMARK_RUNS; run += 1) {
    const probePath = join(root, `.resource-probe-${randomUUID()}.tmp`);
    try {
      const handle = await open(probePath, "wx", 0o600);
      const storageStart = performance.now();
      try {
        await handle.writeFile(sample);
        await handle.sync();
      } finally {
        await handle.close();
      }
      const elapsed = Math.max(0.1, performance.now() - storageStart);
      storageRates.push((BENCHMARK_BYTES * 1000) / elapsed);
    } finally {
      await rm(probePath, { force: true }).catch(() => undefined);
    }
  }
  const storageBytesPerSecond = median(storageRates);
  const result: StorageBenchmark = {
    measuredAt: now.toISOString(),
    sampleBytes: BENCHMARK_BYTES,
    memoryBytesPerSecond,
    storageBytesPerSecond,
    cacheHit: false,
    volumeId,
    storageMetric: "durable-sequential-write-fsync-median"
  };
  await writeFile(
    cachePath,
    JSON.stringify({ schema: BENCHMARK_SCHEMA, ...result, cacheHit: false }, null, 2),
    { encoding: "utf8", mode: 0o600 }
  ).catch(() => undefined);
  return result;
}

interface CheckpointModelProfile {
  modelBytes?: number;
  runtimeMetadataReserveBytes?: number;
  hardwareTier?: HardwareTier;
  modelHiddenSize?: number;
  modelLayers?: number;
  modelWorkspaceSlots?: number;
  workingMemoryItems?: number;
  modelContextGeometry?: NativeContextGeometry;
  maximumNativeBufferBytes?: number;
  maximumPackedOwnerBytes?: number;
  nonpackedControlBytes?: number;
  modelUpdateScratchBytes?: number;
}

async function checkpointModelProfile(
  brainDirectory: string
): Promise<CheckpointModelProfile> {
  const metadataPath = join(brainDirectory, "engine", "brain.json");
  let metadataRead = false;
  try {
    const metadata = JSON.parse(await readFile(metadataPath, "utf8")) as {
      connected_regions?: unknown;
      config?: {
        native_architecture?: { formatVersion?: unknown };
        hardware_tier?: unknown;
        d_model?: unknown;
        n_layers?: unknown;
        working_memory_slots?: unknown;
      };
    };
    metadataRead = true;
    if (metadata.config?.native_architecture?.formatVersion === 6 || metadata.config?.native_architecture?.formatVersion === 7) {
      throw new Error("Saved Basic requires its actual selected-MSS census; legacy strengthened checkpoint bytes cannot size plain Basic owners.");
    }
    const recordedTier = String(metadata.config?.hardware_tier ?? "");
    const hardwareTier = ["micro", "personal", "gpu", "workstation"].includes(
      recordedTier
    )
      ? recordedTier as HardwareTier
      : undefined;
    const paths = [
      join(brainDirectory, "engine", "core.safetensors"),
      join(brainDirectory, "engine", "plasticity.safetensors")
    ];
    let tensors: ReadonlyMap<string, SavedTensorShape> = new Map();
    const memory = await nativeCheckpointMemory(paths, (inventory) => { tensors = inventory; });
    const modelContextGeometry = metadata.connected_regions === undefined ? undefined
      : await connectedResourceProfile(join(brainDirectory, "engine"), tensors);
    const total = memory.projectedCheckpointBytes;
    const hidden = Number(metadata.config?.d_model);
    const layers = Number(metadata.config?.n_layers);
    const items = Number(metadata.config?.working_memory_slots);
    let maximumNativeBufferBytes = 0, modelUpdateScratchBytes = 0;
    for (const [name, tensor] of tensors) if (/^(decoder|memory_bridge|idea_adapter|liquid|modalities|router)\./.test(name)) {
      maximumNativeBufferBytes = Math.max(maximumNativeBufferBytes, tensor.bytes);
      const packed = /(_packed_forward_weight|_packed_forward_bias|_packed_weights)$/.exec(name);
      if (packed) {
        const prefix = name.slice(0, -packed[1]!.length);
        const state = tensors.get(prefix + (packed[1] === "_packed_forward_bias" ? "_bias_connection_state" : "_connection_state"));
        const rows = tensor.shape[0]!, width = state?.shape[1] ?? tensor.shape[1]! * 4;
        if (state && (state.shape.length !== 2 || state.shape[0] !== rows || Math.ceil(width / 4) !== tensor.shape[1])) throw new Error("Saved native connection dimensions disagree with packed signs.");
        modelUpdateScratchBytes = Math.max(modelUpdateScratchBytes, packedLearningScratchBytes(rows, width));
      }
    }
    return {
      ...(total > 0 ? { modelBytes: total } : {}),
      runtimeMetadataReserveBytes: memory.runtimeMetadataReserveBytes,
      modelContextGeometry,
      maximumNativeBufferBytes,
      maximumPackedOwnerBytes: checkpointPackedOwnerMinimum(tensors),
      nonpackedControlBytes: checkpointNonpackedControls(tensors),
      modelUpdateScratchBytes,
      ...(hardwareTier ? { hardwareTier } : {}),
      ...(Number.isSafeInteger(hidden) && hidden > 0
        ? { modelHiddenSize: hidden }
        : {}),
      ...(Number.isSafeInteger(layers) && layers > 0
        ? { modelLayers: layers }
        : {}),
      ...(Number.isSafeInteger(items) && items > 0
        ? { workingMemoryItems: items, modelWorkspaceSlots: Math.max(8, Math.floor(items / 4)) }
        : {})
    };
  } catch (error) {
    if (metadataRead || (error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    return {};
  }
}

interface ResourcePlannerOptions {
  /** Explicit selection only; never inferred from hardware or RAM pressure. */
  architectureChoice?: ArchitectureChoice;
  newBasic?: { seed: number; liquidSteps: number; liquidMode: "cfc" | "ltc" };
  /** Private Main-issued actual selected MSS census, never renderer DATA. */
  basicSavedCensus?: BasicPersistedResourceCensus;
  /** Main-only explicit new design; never read from a renderer config/shape. */
  newStandardRegional?: { regions: number; revisits: number };
  retainedContextPools?: RetainedContextPool[];
  spillStorage?: AuthorizedSpillStorageSnapshot;
  allowStorageSpill?: boolean;
  hardwareTier?: PublicHardwareTier;
  modelBytes?: number;
  brainDirectory?: string;
  config?: BrainConfig;
  acceleratorAvailable?: boolean;
  modelContextLimitTokens?: number;
  modelHiddenSize?: number;
  modelLayers?: number;
  modelContextGeometry?: NativeContextGeometry;
  maximumNativeBufferBytes?: number;
  maximumPackedOwnerBytes?: number;
  nonpackedControlBytes?: number;
  modelUpdateScratchBytes?: number;
  modelWorkspaceSlots?: number;
  fixedWorkingMemoryItems?: number;
  minimumStoragePoolBytes?: number;
  admissionScope?: "capacity" | "existing-runtime";
  enforceContextFloor?: boolean;
  nativeSizingMode?: "ram-first" | "physical-capacity" | "balanced-measured";
  nativeComputeDevice?: string;
  nativePrimitiveWorkBudgetMicroseconds?: number;
}

/** Choice is an explicit architecture identity, never a hardware/RAM hint.
 * Missing choice preserves old callers; a saved legacy descriptor is not
 * silently upgraded to any of the three new architectures.
 */
function resolveArchitectureChoice(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions): ArchitectureChoice | undefined {
  const supplied = [request.architectureChoice, options.architectureChoice, options.config?.architectureChoice];
  for (const value of supplied) if (value !== undefined && !["basic", "standard", "ultra"].includes(value)) {
    throw new Error("Invalid explicit architecture choice.");
  }
  const choices = new Set(supplied.filter((value): value is ArchitectureChoice => value !== undefined));
  if (choices.size > 1) throw new Error("Requested architecture choices conflict; resource settings cannot convert a brain.");
  const descriptor = options.config?.nativeArchitecture;
  const savedChoice = descriptor?.formatVersion === 6 || descriptor?.formatVersion === 7 ? "basic" : descriptor?.formatVersion === 5 ? "standard"
    : descriptor?.formatVersion === 3 || descriptor?.formatVersion === 4 ? "ultra" : undefined;
  const explicit = choices.values().next().value as ArchitectureChoice | undefined;
  if (explicit && descriptor && explicit !== savedChoice
      || explicit && (request.brainId !== undefined || options.brainDirectory !== undefined) && explicit !== savedChoice) {
    throw new Error("The saved architecture cannot be changed by a resource-plan request.");
  }
  const selected = explicit ?? savedChoice ?? (options.newBasic ? "basic" : options.newStandardRegional ? "standard" : undefined);
  if (options.newBasic && selected !== "basic" || options.newStandardRegional && selected !== "standard") {
    throw new Error("New architecture sizing options conflict with the explicit selected architecture.");
  }
  return selected;
}

function sealFreshResourcePlan(plan: WorkingMemoryResourcePlan): WorkingMemoryResourcePlan {
  const descriptor = plan.nativeArchitecture;
  if (descriptor?.formatVersion === 6) {
    // This is still cold constructor DATA: adopt the context this exact plan
    // selected before any neural object is born. Later RCC keeps that born
    // geometry separately and never resizes learned owners to change context.
    const sealed = makeBasicNativeArchitecture({ ...descriptor.shape, maxSequenceLength: plan.context.selectedTokens },
      descriptor.hardwareTier, descriptor.sizing, descriptor.constructorPlan.nonModuleLearnedMemory.seed);
    const profile = plan.architecture;
    return { ...plan, nativeArchitecture: sealed,
      ...(profile?.format === "omni-ground-up-architecture-profile" && "architectureChoice" in profile && profile.architectureChoice === "basic"
        ? { architecture: { ...profile, nativeArchitecture: sealed } } : {}),
      ...(!basicArchitecturePublicReady() ? { allowed: false, blockers: plan.blockers.includes(BASIC_ARCHITECTURE_BLOCKER)
        ? plan.blockers : [...plan.blockers, BASIC_ARCHITECTURE_BLOCKER] } : {}) };
  }
  if (descriptor?.formatVersion === 5 && !standardArchitecturePublicReady()) {
    return { ...plan, allowed: false, blockers: [...plan.blockers,
      "New Standard is disabled by this app's availability policy."] };
  }
  return plan;
}

/** Internal main-only entry until the public tier/config guard is promoted. */
export interface UltraWorkingMemoryPlanRequest extends Omit<WorkingMemoryPlanRequest, "hardwareTier"> {
  hardwareTier: "ultra-workstation";
}
export interface UltraResourcePlannerOptions {
  /** An existing authenticated descriptor is preserved, never resized/resealed. */
  nativeArchitecture?: UltraNativeArchitectureDescriptor;
  acceleratorAvailable?: boolean;
  modelContextLimitTokens?: number;
  minimumStoragePoolBytes?: number;
  admissionScope?: "capacity" | "existing-runtime";
  enforceContextFloor?: boolean;
}
export interface UltraWorkingMemoryResourcePlan extends Omit<UltraPolicyResourcePlan, "hardwareTier" | "architecture" | "nativeArchitecture"> {
  hardwareTier: "ultra-workstation";
  architecture: UltraArchitectureProfile;
  nativeArchitecture: UltraNativeArchitectureDescriptor;
  /** Device operators alone do not qualify the complete native host. */
  runtimeQualificationIncomplete: boolean;
}
export type UltraConnectedResourcePlannerOptions = Pick<UltraResourcePlannerOptions, "acceleratorAvailable" | "modelContextLimitTokens" |
  "minimumStoragePoolBytes" | "admissionScope" | "enforceContextFloor"> & { sourceReadOptions?: WholeBrainCatalogReadOptions } & (
  { currentCensus: UltraPersistedResourceCensus; parents?: never; shape?: never } |
  { currentCensus?: never; parents: readonly UltraConnectedSizingParent[]; shape: NativeArchitectureShape }
);
export interface UltraConnectedWorkingMemoryResourcePlan extends Omit<UltraConnectedPolicyResourcePlan, "hardwareTier" | "architecture" | "nativeArchitecture"> {
  hardwareTier: "ultra-workstation";
  architecture: UltraConnectedArchitectureProfile;
  nativeArchitecture?: UltraNativeArchitectureDescriptor | UltraConnectedNativeArchitectureDescriptor;
  runtimeQualificationIncomplete: boolean;
}
type RuntimeDevicePlanIdentity = Pick<WorkingMemoryResourcePlan, "allowed" | "deviceResources">;

export class ResourcePlanner {
  readonly root: string;
  private readonly dependencies: ResourcePlannerDependencies;
  private readonly runtimeDevicePlans = new WeakMap<RuntimeDevicePlanIdentity, {
    signature: string; declarations: readonly RuntimeDeviceDeclaration[];
  }>();

  /** Only the exact plan measured in this main process can issue device grants. */
  runtimeDeviceDeclarations(plan: RuntimeDevicePlanIdentity): readonly RuntimeDeviceDeclaration[] {
    if (!plan.allowed) throw new Error("A blocked runtime plan cannot authorize accelerator allocations.");
    if (plan.deviceResources === undefined) return [];
    const owned = this.runtimeDevicePlans.get(plan);
    if (!owned || owned.signature !== JSON.stringify(plan.deviceResources)) {
      throw new Error("Accelerator selection requires its unchanged main-measured runtime plan.");
    }
    return owned.declarations.map(entry => ({ ...entry }));
  }

  constructor(root: string, dependencies: ResourcePlannerDependencies = {}) {
    this.root = resolve(root);
    this.dependencies = dependencies;
  }

  private async resources(): Promise<ResourceSnapshot> {
    return this.dependencies.readResources
      ? this.dependencies.readResources()
      : defaultResourceSnapshot(this.root);
  }

  private async benchmark(): Promise<StorageBenchmark> {
    const now = this.dependencies.now?.() ?? new Date();
    return this.dependencies.benchmark
      ? this.dependencies.benchmark()
      : boundedStorageBenchmark(this.root, now);
  }

  async measureNativeCompute(request: NativeComputeMeasurementRequest): Promise<NativeProjectionComputeProfile | undefined> {
    try {
      const profile = await this.dependencies.measurementCollector?.(request);
      return profile ? validateNativeProjectionComputeProfile(profile) : undefined;
    } catch {
      return undefined;
    }
  }

  /** Select a reviewed RAM ceiling without constructing a hypothetical model.
   * Connected merges use this before native allocation; it is not a fit proof.
   */
  async reviewedRamEnvelope(config: BrainConfig, hardwareTier?: PublicHardwareTier): Promise<{
    systemRamBudgetBytes: number; systemRamMode: "auto" | "manual"; systemRamSharePercent: number;
    totalMemoryBytes: number; ramReserveBytes: number; safeRamPoolBytes: number; availableSafeRamBytes: number;
    hardwareTier: PublicHardwareTier; modelFitEvaluated: false;
  }> {
    const resources = await this.resources();
    if (!Number.isSafeInteger(resources.totalMemoryBytes) || resources.totalMemoryBytes <= 0
      || !Number.isSafeInteger(resources.availableMemoryBytes) || resources.availableMemoryBytes < 0) throw new Error("RAM capacity measurement is unavailable.");
    const tier = hardwareTier ?? config.nativeArchitecture?.hardwareTier ?? tierForConfig(config);
    if (tier !== "ultra-workstation" && !(tier in CONTEXT_FLOOR_TOKENS_BY_TIER)) throw new Error("Invalid reviewed hardware tier.");
    const selected = config.deviceResources === undefined ? undefined : validateDeviceResourceSettings(config.deviceResources);
    const ram = selected?.allocations.find((entry) => entry.deviceId === "ram:system");
    const mode = ram?.mode ?? config.systemRamMode;
    if (mode !== "auto" && mode !== "manual") throw new Error("Invalid reviewed RAM mode.");
    const manual = ram?.percent ?? config.systemRamSharePercent;
    if (mode === "manual" && (!Number.isFinite(manual) || manual < 30 || manual > 100)) throw new Error("Reviewed RAM share must be 30–100 percent.");
    const speed = roundedStorageBytesPerSecond(config.storageBytesPerSecond);
    const auto = automaticSystemRamSharePercent(resources.totalMemoryBytes, speed);
    const share = mode === "manual" ? manual : auto;
    const reserve = adaptiveRamReserve(resources.totalMemoryBytes);
    const safe = Math.max(0, resources.totalMemoryBytes - reserve);
    return { systemRamBudgetBytes: Math.floor(safe * share / 100), systemRamMode: mode, systemRamSharePercent: share,
      totalMemoryBytes: resources.totalMemoryBytes, ramReserveBytes: reserve, safeRamPoolBytes: safe,
      availableSafeRamBytes: Math.max(0, Math.min(resources.totalMemoryBytes, resources.availableMemoryBytes) - reserve),
      hardwareTier: tier, modelFitEvaluated: false };
  }

  /** Existing local storage-selection law over an actual prepared destination,
   * without selecting neural geometry, context, RAM or imported drive routes. */
  async reviewedStorageEnvelope(preparation: RepositoryAgentDataPreparation): Promise<ReviewedStorageEnvelope> {
    requireRepositoryAgentDataPreparation(preparation); preparation.requireCurrent();
    const demand = preparation.storageDemand();
    if (!Object.isFrozen(demand) || demand.repositoryRoot !== this.root ||
        !["import", "clone"].includes(demand.kind) || !["auto", "manual"].includes(demand.storagePoolMode) ||
        ![demand.minimumStoragePoolBytes, demand.currentLargestPoolBytes, demand.accountedUsedBytes, demand.pendingBytes,
          demand.newInodeBytes, demand.accountedPhysicalBytes, demand.newInodePhysicalBytes]
          .every(value => Number.isSafeInteger(value) && value >= 0) ||
        demand.kind === "import" && demand.storagePoolMode !== "auto")
      throw new Error("Destination storage planning lost its exact current local accounting/policy binding.");
    const resources = await this.resources();
    preparation.requireCurrent();
    if (preparation.storageDemand() !== demand ||
        !Number.isSafeInteger(resources.diskTotalBytes) || resources.diskTotalBytes <= 0 ||
        !Number.isSafeInteger(resources.diskFreeBytes) || resources.diskFreeBytes < 0 || resources.diskFreeBytes > resources.diskTotalBytes)
      throw new Error("Destination storage capacity measurement or preparation changed.");
    const exactSum = (...values: number[]): number => {
      const value = values.reduce((sum, part) => sum + part, 0);
      if (!Number.isSafeInteger(value) || value < 0) throw new Error("Destination storage accounting exceeds exact byte arithmetic.");
      return value;
    };
    const mandatoryFreeDiskBytes = adaptiveDiskReserve({ platform: platform(),
      diskTotalBytes: resources.diskTotalBytes, diskFreeBytes: resources.diskFreeBytes });
    // Copying already reduced actual free space. Restore only freshly proved
    // materialized physical credits to obtain a TOTAL pool ceiling; never
    // count sparse promises as physical bytes or charge hardlinks twice.
    const maximumStoragePoolBytes = exactSum(Math.max(0, resources.diskFreeBytes - mandatoryFreeDiskBytes),
      demand.accountedPhysicalBytes, demand.newInodePhysicalBytes);
    const requiredStoragePoolBytes = exactSum(demand.accountedUsedBytes, demand.pendingBytes, demand.newInodeBytes);
    const selected = selectSharedStoragePool({ storagePoolMode: demand.storagePoolMode,
      requestedStoragePoolText: demand.storagePoolMode === "manual" ? positiveIntegerText(demand.minimumStoragePoolBytes) : undefined,
      requiredStoragePoolBytes, minimumStoragePoolBytes: demand.minimumStoragePoolBytes,
      maximumStoragePoolBytes, admissionScope: "capacity" });
    const blockers: string[] = [];
    if (resources.diskFreeBytes < mandatoryFreeDiskBytes) blockers.push("Destination storage does not fit its selected free-space reserve.");
    if (!selected.manualStoragePoolValid) blockers.push("The current local Manual storage pool has no positive reviewed byte size.");
    if (demand.storagePoolMode === "manual" && !selected.requestedStoragePoolFits)
      blockers.push("The current local Manual storage pool exceeds measured capacity; it was not enlarged or replaced.");
    if (requiredStoragePoolBytes > Math.max(selected.sharedStoragePoolBytes, demand.currentLargestPoolBytes))
      blockers.push("The destination files exceed the current reviewed shared storage pool; review the local allocation.");
    if (requiredStoragePoolBytes > maximumStoragePoolBytes || selected.sharedStoragePoolBytes > maximumStoragePoolBytes)
      blockers.push("The destination storage reservation does not fit behind the actual free-disk reserve.");
    const result: ReviewedStorageEnvelope = Object.freeze({ format: "omni-reviewed-destination-storage-envelope", version: 1,
      storagePoolMode: demand.storagePoolMode, sharedStoragePoolBytes: selected.sharedStoragePoolBytes,
      maximumStoragePoolBytes, requiredStoragePoolBytes, mandatoryFreeDiskBytes,
      diskFreeBytes: resources.diskFreeBytes, diskTotalBytes: resources.diskTotalBytes,
      allowed: blockers.length === 0, blockers: Object.freeze(blockers), modelFitEvaluated: false });
    preparation.requireCurrent();
    reviewedStorageEnvelopes.set(result, { preparation, demand }); return result;
  }

  /** Internal explicit Ultra preflight. It does not promote a public tier or
   * turn inventory estimates into a construction, throughput or quality proof.
   */
  async planUltra(request: UltraWorkingMemoryPlanRequest, options: UltraResourcePlannerOptions = {}): Promise<UltraWorkingMemoryResourcePlan> {
    if (request.hardwareTier !== "ultra-workstation") throw new Error("Ultra preflight requires its explicit tier.");
    const existing = options.nativeArchitecture === undefined ? undefined : validateUltraNativeArchitectureDescriptor(options.nativeArchitecture);
    const settings = request.deviceResources === undefined ? undefined : validateDeviceResourceSettings(request.deviceResources);
    const ram = settings?.allocations.find(entry => entry.deviceId === "ram:system");
    // Reuse only the established Workstation RAM/context envelope. This value
    // never selects or impersonates a legacy architecture/descriptor.
    const policyRequest: WorkingMemoryPlanRequest = { ...request, hardwareTier: "workstation",
      ...(ram ? { systemRamMode: ram.mode, systemRamSharePercent: ram.mode === "manual" ? ram.percent : undefined } : {}) };
    const resources = await this.resources(), benchmark = await this.benchmark();
    let topology: DeviceResourceTopology | undefined, spillStorage: AuthorizedSpillStorageSnapshot | undefined;
    let measurementError: unknown;
    if (settings) {
      try {
        if (!this.dependencies.deviceTopology) throw new Error("Selected device allocations await hardware discovery.");
        topology = await this.dependencies.deviceTopology(settings);
        if (settings.allowStorageSpill && settings.storageDirectories.length) {
          if (!this.dependencies.spillCapacity) throw new Error("Selected drives await local spill authorization.");
          spillStorage = await this.dependencies.spillCapacity(settings, topology, { brainId: request.brainId, selectionId: request.spillPoolSelectionId });
        }
      } catch (error) { measurementError = error; }
    }
    const shared = { request: policyRequest, resources, benchmark, hardwareTier: "workstation" as const,
      autoIncreaseSystemRam: ram?.enabled === true && ram.autoIncrease === true,
      acceleratorAvailable: request.acceleratorAvailable ?? options.acceleratorAvailable ?? false,
      minimumStoragePoolBytes: options.minimumStoragePoolBytes, modelContextLimitTokens: options.modelContextLimitTokens,
      admissionScope: options.admissionScope, enforceContextFloor: options.enforceContextFloor,
      allowStorageSpill: settings?.allowStorageSpill, spillStorage };
    // No speculative legacy weights: only the shared physical envelope and
    // storage-source/growth commitments are read from this bootstrap.
    const bootstrap = planWorkingMemory({ ...shared, modelBytes: 0 });
    const residual = Math.max(0, bootstrap.resources.systemRamBudgetBytes - bootstrap.resources.runtimeOverheadBytes);
    const activity = Math.floor(residual * .30), reference = CONTEXT_MODEL_SHAPE_BY_TIER.workstation;
    const baselineContextTokens = Math.max(CONTEXT_FLOOR_TOKENS_BY_TIER.workstation,
      Math.floor(activity * .70 / (8 * reference.hiddenSize * reference.layers + 96 + 16 * reference.layers) / 256) * 256);
    const baselineItems = Math.max(1, Math.floor(activity * .20 /
      (Math.max(4096, 4 * reference.hiddenSize + 512) + 2 * reference.hiddenSize + 1)));
    const requested = Number(positiveIntegerText(request.requestedItems));
    const initialItems = existing?.shape.workingMemoryItems ?? (request.mode === "manual" && Number.isSafeInteger(requested) && requested > 0
      ? requested : defaultGroundUpWorkingMemoryItems("workstation", request.mode));
    // Learning material selects a fresh developmental seed independently of
    // this machine's allocation. Saved brains retain their actual geometry.
    // Selected-source bytes can include a rolling web estimate, so do not
    // represent this volume evidence as complete token/semantic coverage.
    const initialLearningMaterials = existing ? undefined
      : initialLearningMaterialsSummary(bootstrap.resources.trainingSourceBytes, true);
    const freshProfile = (items: number) => ultraArchitectureProfile({ hardwareTier: "ultra-workstation", workingMemoryItems: items,
      initialLearningMaterials,
      selectedSystemRamBudgetBytes: shared.autoIncreaseSystemRam ? bootstrap.resources.safeRamPoolBytes : bootstrap.resources.systemRamBudgetBytes,
      runtimeBaselineReserveBytes: bootstrap.resources.runtimeOverheadBytes, selectedStoragePoolBytes: bootstrap.resources.sharedStoragePoolBytes,
      measuredStorageBytesPerSecond: roundedStorageBytesPerSecond(benchmark.storageBytesPerSecond),
      estimatedTrainingSourceBytes: bootstrap.resources.trainingSourceBytes, acceleratorAvailable: shared.acceleratorAvailable,
      estimatedNeuralGrowthReserveBytes: bootstrap.resources.futureGrowthHeadroomBytes,
      trainingScratchReserveBytes: bootstrap.resources.trainingScratchBytes, storagePoolMayGrow: policyRequest.storagePoolMode !== "manual",
      baselineContextTokens, baselineResidentWorkingMemoryItems: request.mode === "auto"
        || request.mode === "manual" && request.requestedItems === undefined ? items : Math.min(items, baselineItems)
    }, existing);
    const calculate = (pools?: RetainedContextPool[]): UltraWorkingMemoryResourcePlan => {
      let items = initialItems, planned: UltraWorkingMemoryResourcePlan | undefined;
      const seen: number[] = [];
      const evaluate = (profile: UltraArchitectureProfile, selectedRequest = policyRequest) => {
        const core = planWorkingMemory({ ...shared, request: selectedRequest, retainedContextPools: pools,
          architectureProfile: profile, modelBytes: profile.checkpointTensorBytes, modelHiddenSize: profile.dModel,
          modelLayers: profile.layers, modelContextGeometry: ultraContextGeometry(profile.nativeArchitecture.shape),
          modelWorkspaceSlots: profile.workspaceLatents, fixedWorkingMemoryItems: profile.workingMemoryItems,
          maximumNativeBufferBytes: 65536, maximumPackedOwnerBytes: profile.maximumProjectionBytes,
          nonpackedControlBytes: profile.nonpackedControlBytes, modelUpdateScratchBytes: profile.packedUpdateScratchBytes });
        return { ...core, hardwareTier: "ultra-workstation" as const, architecture: profile, nativeArchitecture: profile.nativeArchitecture,
          runtimeQualificationIncomplete: false,
          allowed: core.allowed && profile.allocationFits,
          blockers: profile.allocationFits ? core.blockers : [...core.blockers, "The preserved Ultra learning-material target does not fit this RCC allocation. Increase the allocation; its model size was not reduced."],
          warnings: [...core.warnings, "Ultra counts cover the actual fresh packed26, regional and cortical owners. Fresh seed geometry follows baked and selected learning-material volume, not RCC. This is an engineering estimate, not an exact human or learned-capability measure. Page/host reserves are estimates; variable contacts, history and queues still require live admission."] };
      };
      for (let pass = 0; pass < 8; pass += 1) {
        seen.push(items); planned = evaluate(freshProfile(items));
        if (existing || planned.selectedItems < 1 || planned.selectedItems === items) return planned;
        items = planned.selectedItems;
      }
      const stable = Math.max(1, Math.min(...seen, planned!.selectedItems));
      const result = evaluate(freshProfile(stable), { ...policyRequest, mode: "manual", requestedItems: String(stable) });
      return { ...result, mode: request.mode, warnings: [...result.warnings, "Auto item rounding was stabilized before sealing the exact Ultra shape."] };
    };
    let base = calculate();
    if (measurementError !== undefined) return { ...base, allowed: false, blockers: [...base.blockers,
      `Device resource measurement is unavailable: ${measurementError instanceof Error ? measurementError.message : String(measurementError)}`] };
    if (!settings || !topology) return base;
    try {
      const placement = (plan: UltraWorkingMemoryResourcePlan) => planDeviceResources(topology!, settings, {
        nativeComputeArchitecture: "ultra26",
        modelBytes: plan.resources.modelBytes,
        fixedRuntimeBytes: plan.resources.runtimeOverheadBytes + plan.architecture.pythonOwnerMetadataReserveBytes
          + (plan.context.evidence.workspaceResidentBytes ?? 0) + plan.architecture.packedUpdateScratchBytes
          + (plan.architecture.packedForwardTensorReserveBytes ?? 0),
        contextBytesPerToken: plan.context.evidence.estimatedKvActivationBytesPerToken
          + (plan.context.evidence.residentTokenBytesPerToken ?? 0) + (plan.context.evidence.contextMetadataBytesPerToken ?? 0),
        requestedContextTokens: plan.context.selectedTokens, systemRamBudgetBytes: plan.resources.systemRamBudgetBytes,
        systemRamMaximumBytes: plan.resources.safeRamPoolBytes,
        ...(plan.resources.systemRamPlannedDemandBytes === undefined ? {} : {
          deviceDemandBytes: { "ram:system": plan.resources.systemRamPlannedDemandBytes } }),
        diskReserveBytes: plan.resources.mandatoryFreeDiskBytes
      });
      let selected = placement(base);
      const minimums: Record<string, RetainedContextMinimum> = {};
      for (const device of topology.devices) if (device.executionDevice) {
        const byteStorage = ["xpu", "npu", "tpu", "lpu"].includes(device.backend) && retainedDeviceStorageSupported(device);
        minimums[device.executionDevice] = {
          packedOwnerBytes: byteStorage ? 0 : base.nativeArchitecture.inventory.minimumPackedTileBytes,
          controlBytes: byteStorage ? 0 : base.architecture.nonpackedControlBytes,
          transferBytes: byteStorage ? (base.context.evidence.retainedContextPageBytes ?? 0) * 4 : base.context.evidence.reservedTrainingTransferBytes
        };
      }
      // CUDA is operation-only transport, never Ultra's native home or
      // retained-context capacity. Its exact law qualifies at operation use.
      const cuda = selected.budgets.filter(budget => budget.enabled && topology!.devices.some(device =>
        device.id === budget.deviceId && device.backend === "cuda"));
      const pools = retainedContextPools(topology, selected.budgets.filter(budget => !cuda.includes(budget)), {
        manual: request.mode === "manual", minimums, pageBytes: base.context.evidence.retainedContextPageBytes });
      if (pools.length) { base = calculate(pools); selected = placement(base); }
      selected.admittedContextMaximumTokens = base.context.maximumTokens;
      if (cuda.length) {
        selected.projectedContextMaximumTokens = Math.min(selected.projectedContextMaximumTokens, base.context.maximumTokens);
        selected.automaticContextTokens = Math.min(selected.automaticContextTokens, base.context.maximumTokens);
      }
      if (spillStorage) selected.appliedStorage = {
        largestSharedPoolBytes: Math.max(spillStorage.largestSharedPoolBytes, base.resources.sharedStoragePoolBytes),
        chargedBytes: spillStorage.sharedUsedBytes, pendingBytes: spillStorage.sharedPendingBytes,
        groups: spillStorage.groups.map(group => ({ memoryGroupId: group.physicalGroup, ceilingBytes: group.ceilingBytes,
          availableAfterReserveBytes: group.availableBytes, chargedBytes: group.allocatedBytes,
          pendingBytes: group.pendingBytes, unmaterializedPromiseBytes: group.unmaterializedPromiseBytes })) };
      const otherAccelerators = selected.budgets.filter(budget => budget.enabled && isAcceleratorKind(budget.kind)
        && topology!.devices.some(device => device.id === budget.deviceId && device.backend !== "mps"
          && !deviceTensorTransportSupported(device)
          && !(device.backend !== "cuda" && retainedDeviceStorageSupported(device))));
      const qualification = [
        ...(otherAccelerators.length ? ["The selected accelerator has no verified Ultra operation transport or native backend; disable that allocation."] : [])
      ];
      const planned: UltraWorkingMemoryResourcePlan = { ...base, deviceResources: selected,
        runtimeQualificationIncomplete: qualification.length > 0,
        allowed: base.allowed && !selected.executionBlockers.length && !qualification.length,
        blockers: [...base.blockers, ...selected.executionBlockers, ...qualification] };
      const declarations: RuntimeDeviceDeclaration[] = [];
      for (const budget of selected.budgets) {
        if (!budget.enabled || !isAcceleratorKind(budget.kind)) continue;
        const device = topology.devices.find(entry => entry.id === budget.deviceId);
        if (!device || device.memoryGroupId !== budget.memoryGroupId) throw new Error("Selected accelerator lost its measured physical identity.");
        if (!(deviceTensorTransportSupported(device) || device.backend === "mps" && device.executionDevice === "mps"
          || ["xpu", "npu", "tpu", "lpu"].includes(device.backend) && retainedDeviceStorageSupported(device))) continue;
        const capacity = device.totalBytes ?? device.recommendedLimitBytes;
        if (!Number.isSafeInteger(capacity) || Number(capacity) < 1 || !Number.isSafeInteger(device.availableBytes)
          || Number(device.availableBytes) < 0 || !Number.isSafeInteger(budget.ceilingBytes) || budget.ceilingBytes < 0) {
          throw new Error("Selected accelerator requires measured capacity before native admission.");
        }
        declarations.push({ deviceId: device.id, executionDevice: device.executionDevice!, memoryGroupId: device.memoryGroupId,
          ceilingBytes: Math.min(Number(capacity), budget.authorizedMaximumBytes ?? budget.ceilingBytes), sharedWithRam: device.memoryGroupId === "ram:system" });
      }
      this.runtimeDevicePlans.set(planned, { signature: JSON.stringify(selected), declarations });
      return planned;
    } catch (error) {
      return { ...base, allowed: false, blockers: [...base.blockers,
        `Device resource measurement is unavailable: ${error instanceof Error ? error.message : String(error)}`] };
    }
  }

  /** Actual saved forests / prospective preserved connection. No parent gets
   * an independent full RAM allowance and no summed-width decoder is sized.
   */
  async planUltraConnected(request: UltraWorkingMemoryPlanRequest, options: UltraConnectedResourcePlannerOptions): Promise<UltraConnectedWorkingMemoryResourcePlan> {
    if (request.hardwareTier !== "ultra-workstation") throw new Error("Connected Ultra preflight requires its explicit tier.");
    const current = options.currentCensus === undefined ? undefined : requireIssuedUltraPersistedCensus(options.currentCensus);
    const parents = options.parents;
    if (current ? parents !== undefined || options.shape !== undefined : !parents?.length || !options.shape) throw new Error("Connected Ultra preflight needs exactly one actual current source or ordered preserved-parent closure.");
    if (current && !current.completeForest) throw new Error("Ultra saved runtime requires its complete recursive current census.");
    const sourceProof = current ? ultraPersistedCensusSource(current) : undefined;
    const sourceConfig = sourceProof?.metadata.config as Record<string, unknown> | undefined;
    const saved = sourceConfig?.native_architecture;
    const savedDescriptor = saved === undefined ? undefined : (saved as Record<string, unknown>).formatVersion === 4
      ? validateUltraConnectedNativeArchitectureDescriptor(saved) : validateUltraNativeArchitectureDescriptor(saved);
    if (current && savedDescriptor && (savedDescriptor.shape.dModel !== current.dModel || savedDescriptor.shape.vsaDimensions !== current.vsaDimensions ||
        savedDescriptor.shape.routerNeurons !== current.routerNeurons || savedDescriptor.shape.workingMemoryItems !== current.workingMemoryItems ||
        savedDescriptor.shape.feedForward !== current.feedForward)) throw new Error("Ultra saved architecture differs from its current native owner/config geometry.");
    const parentEvidence = parents ? ultraConnectedArchitectureParents(parents) : undefined;
    const checkCurrent = async <T>(plan: T): Promise<T> => {
      for (const census of current ? [current] : parents!.map(parent => parent.census)) await assertUltraForestCensusCurrent(census, options.sourceReadOptions);
      return plan;
    };
    const selectedShape = options.shape;
    const settings = request.deviceResources === undefined ? undefined : validateDeviceResourceSettings(request.deviceResources);
    const ram = settings?.allocations.find(entry => entry.deviceId === "ram:system");
    const policyRequest: WorkingMemoryPlanRequest = { ...request, hardwareTier: "workstation",
      ...(ram ? { systemRamMode: ram.mode, systemRamSharePercent: ram.mode === "manual" ? ram.percent : undefined } : {}) };
    const resources = await this.resources(), benchmark = await this.benchmark();
    let topology: DeviceResourceTopology | undefined, spillStorage: AuthorizedSpillStorageSnapshot | undefined;
    let measurementError: unknown;
    if (settings) {
      try {
        if (!this.dependencies.deviceTopology) throw new Error("Selected device allocations await hardware discovery.");
        topology = await this.dependencies.deviceTopology(settings);
        if (settings.allowStorageSpill && settings.storageDirectories.length) {
          if (!this.dependencies.spillCapacity) throw new Error("Selected drives await local spill authorization.");
          spillStorage = await this.dependencies.spillCapacity(settings, topology, { brainId: request.brainId, selectionId: request.spillPoolSelectionId });
        }
      } catch (error) { measurementError = error; }
    }
    const shared = { request: policyRequest, resources, benchmark, hardwareTier: "workstation" as const,
      autoIncreaseSystemRam: ram?.enabled === true && ram.autoIncrease === true,
      acceleratorAvailable: request.acceleratorAvailable ?? options.acceleratorAvailable ?? false,
      minimumStoragePoolBytes: options.minimumStoragePoolBytes, modelContextLimitTokens: options.modelContextLimitTokens,
      admissionScope: options.admissionScope ?? (current ? "existing-runtime" as const : "capacity" as const),
      enforceContextFloor: options.enforceContextFloor, allowStorageSpill: settings?.allowStorageSpill, spillStorage };
    const recordedBytes = current?.physicalPayloadBytes ?? parents!.reduce((total, parent) => {
      requireIssuedUltraPersistedCensus(parent.census);
      const result = total + parent.census.physicalPayloadBytes;
      if (!Number.isSafeInteger(result)) throw new Error("Ultra parent storage census exceeds exact safe arithmetic.");
      return result;
    }, 0);
    // Only policy ceilings/storage commitments are bootstrapped. No profile,
    // pretrained weights, or hypothetical native decoder enters this call.
    const bootstrap = planWorkingMemory({ ...shared, modelBytes: recordedBytes });
    const items = current?.workingMemoryItems ?? selectedShape!.workingMemoryItems;
    const calculate = (pools?: RetainedContextPool[]): UltraConnectedWorkingMemoryResourcePlan => {
      const sizing = { hardwareTier: "ultra-workstation" as const, workingMemoryItems: items,
        selectedSystemRamBudgetBytes: shared.autoIncreaseSystemRam ? bootstrap.resources.safeRamPoolBytes : bootstrap.resources.systemRamBudgetBytes,
        runtimeBaselineReserveBytes: bootstrap.resources.runtimeOverheadBytes,
        selectedStoragePoolBytes: bootstrap.resources.sharedStoragePoolBytes, measuredStorageBytesPerSecond: roundedStorageBytesPerSecond(benchmark.storageBytesPerSecond),
        estimatedTrainingSourceBytes: bootstrap.resources.trainingSourceBytes, acceleratorAvailable: shared.acceleratorAvailable,
        estimatedNeuralGrowthReserveBytes: current ? 0 : bootstrap.resources.futureGrowthHeadroomBytes,
        trainingScratchReserveBytes: current ? 0 : bootstrap.resources.trainingScratchBytes, baselineContextTokens: 256 };
      const profile = current ? ultraSavedArchitectureProfile(sizing, current) : ultraConnectedArchitectureProfile(sizing, parents!, {
        ideaDimensions: selectedShape!.dModel, vsaDimensions: selectedShape!.vsaDimensions, routerNeurons: selectedShape!.routerNeurons,
        modalityChannels: selectedShape!.modalityChannels, liquidMode: selectedShape!.liquidMode });
      const core = planWorkingMemory({ ...shared, retainedContextPools: pools, architectureProfile: profile,
        modelBytes: profile.checkpointTensorBytes, modelHiddenSize: profile.dModel, modelLayers: profile.layers,
        modelContextGeometry: profile.modelContextGeometry, modelWorkspaceSlots: profile.workspaceLatents, fixedWorkingMemoryItems: items,
        maximumNativeBufferBytes: profile.checkpointReadWindowBytes, maximumPackedOwnerBytes: profile.maximumProjectionBytes,
        nonpackedControlBytes: profile.nonpackedControlBytes, modelUpdateScratchBytes: profile.packedUpdateScratchBytes });
      const descriptor = savedDescriptor ?? (selectedShape ? makeUltraConnectedNativeArchitecture(selectedShape, parentEvidence!, {
        policy: "explicit-ultra26-preserved-forests-shared-envelope-v1", selectionMode: "explicit-preserved-current-native-forests",
        selectedSystemRamBudgetBytes: profile.selectedEnvelope.systemRamBytes, runtimeBaselineReserveBytes: profile.selectedEnvelope.runtimeReserveBytes,
        selectedStoragePoolBytes: profile.selectedEnvelope.storagePoolBytes, corePartitionPercent: 55, workingActivityPartitionPercent: 30,
        trainingTransferPartitionPercent: 15, corePartitionBytes: profile.selectedEnvelope.coreBytes, activityPartitionBytes: profile.selectedEnvelope.activityBytes,
        transferPartitionBytes: profile.selectedEnvelope.transferBytes, minimumReadTileResidencyBytes: profile.minimumReadTileResidencyBytes,
        selectedCheckpointReserveBytes: profile.checkpointTensorBytes, parentCensusIsMainIssued: true, automaticTierRecommendation: false,
        workingSetIsOsRssGuarantee: false, variableActivityRequiresLiveAdmission: true, neuralTokensPerSecondMeasured: false, qualityOptimizationVerified: false
      }) : undefined);
      return { ...core, hardwareTier: "ultra-workstation", architecture: profile, ...(descriptor ? { nativeArchitecture: descriptor } : {}),
        runtimeQualificationIncomplete: false, allowed: core.allowed && profile.allocationFits,
        blockers: profile.allocationFits ? core.blockers : [...core.blockers, "The actual preserved Ultra forest/read window does not fit the one selected RAM/storage envelope."],
        warnings: [...core.warnings, "Ultra sizing uses hash-bound actual current forests, including grown contacts, credits, memory and retained host state. New bridges are counted separately; no fresh summed-width decoder or throughput/quality claim is substituted.",
          "Source census is immutable at the recorded metadata hashes; normal source/CAS checks and actual owner/device admission still apply before publication."] };
    };
    let base = calculate();
    if (measurementError !== undefined) return { ...base, allowed: false, blockers: [...base.blockers,
      `Device resource measurement is unavailable: ${measurementError instanceof Error ? measurementError.message : String(measurementError)}`] };
    if (!settings || !topology) return checkCurrent(base);
    try {
      const placement = (plan: UltraConnectedWorkingMemoryResourcePlan) => planDeviceResources(topology!, settings, {
        nativeComputeArchitecture: "ultra26",
        modelBytes: plan.resources.modelBytes, fixedRuntimeBytes: plan.resources.runtimeOverheadBytes + plan.architecture.pythonOwnerMetadataReserveBytes
          + (plan.context.evidence.workspaceResidentBytes ?? 0) + plan.architecture.packedUpdateScratchBytes + plan.architecture.packedForwardTensorReserveBytes,
        contextBytesPerToken: plan.context.evidence.estimatedKvActivationBytesPerToken + (plan.context.evidence.residentTokenBytesPerToken ?? 0)
          + (plan.context.evidence.contextMetadataBytesPerToken ?? 0), requestedContextTokens: plan.context.selectedTokens,
        systemRamBudgetBytes: plan.resources.systemRamBudgetBytes, systemRamMaximumBytes: plan.resources.safeRamPoolBytes,
        ...(plan.resources.systemRamPlannedDemandBytes === undefined ? {} : {
          deviceDemandBytes: { "ram:system": plan.resources.systemRamPlannedDemandBytes } }),
        diskReserveBytes: plan.resources.mandatoryFreeDiskBytes });
      let selected = placement(base);
      const minimums: Record<string, RetainedContextMinimum> = {};
      const tile = Math.max(...base.architecture.parentActualInventories.map(value => value.minimumPackedTileBytes), base.architecture.newBridgeInventory?.minimumPackedTileBytes ?? 0);
      for (const device of topology.devices) if (device.executionDevice) {
        const byteStorage = ["xpu", "npu", "tpu", "lpu"].includes(device.backend) && retainedDeviceStorageSupported(device);
        minimums[device.executionDevice] = { packedOwnerBytes: byteStorage ? 0 : tile,
          controlBytes: byteStorage ? 0 : base.architecture.nonpackedControlBytes,
          transferBytes: byteStorage ? (base.context.evidence.retainedContextPageBytes ?? 0) * 4 : base.context.evidence.reservedTrainingTransferBytes };
      }
      const cuda = selected.budgets.filter(budget => budget.enabled && topology!.devices.some(device => device.id === budget.deviceId && device.backend === "cuda"));
      const pools = retainedContextPools(topology, selected.budgets.filter(budget => !cuda.includes(budget)), {
        manual: request.mode === "manual", minimums, pageBytes: base.context.evidence.retainedContextPageBytes });
      if (pools.length) { base = calculate(pools); selected = placement(base); }
      selected.admittedContextMaximumTokens = base.context.maximumTokens;
      if (cuda.length) {
        selected.projectedContextMaximumTokens = Math.min(selected.projectedContextMaximumTokens, base.context.maximumTokens);
        selected.automaticContextTokens = Math.min(selected.automaticContextTokens, base.context.maximumTokens);
      }
      if (spillStorage) selected.appliedStorage = { largestSharedPoolBytes: Math.max(spillStorage.largestSharedPoolBytes, base.resources.sharedStoragePoolBytes),
        chargedBytes: spillStorage.sharedUsedBytes, pendingBytes: spillStorage.sharedPendingBytes,
        groups: spillStorage.groups.map(group => ({ memoryGroupId: group.physicalGroup, ceilingBytes: group.ceilingBytes,
          availableAfterReserveBytes: group.availableBytes, chargedBytes: group.allocatedBytes, pendingBytes: group.pendingBytes,
          unmaterializedPromiseBytes: group.unmaterializedPromiseBytes })) };
      const otherAccelerators = selected.budgets.filter(budget => budget.enabled && isAcceleratorKind(budget.kind)
        && topology!.devices.some(device => device.id === budget.deviceId && device.backend !== "mps"
          && !deviceTensorTransportSupported(device)
          && !(device.backend !== "cuda" && retainedDeviceStorageSupported(device))));
      const qualification = [
        ...(otherAccelerators.length ? ["The selected accelerator has no verified connected Ultra operation transport or native backend; disable that allocation."] : [])
      ];
      const planned: UltraConnectedWorkingMemoryResourcePlan = { ...base, deviceResources: selected, runtimeQualificationIncomplete: qualification.length > 0,
        allowed: base.allowed && !selected.executionBlockers.length && !qualification.length,
        blockers: [...base.blockers, ...selected.executionBlockers, ...qualification] };
      // The existing connected MPS coordinator still needs the exact measured
      // Main grant; removing a development-policy refusal is not an allocation.
      const declarations: RuntimeDeviceDeclaration[] = [];
      for (const budget of selected.budgets) {
        if (!budget.enabled || !isAcceleratorKind(budget.kind)) continue;
        const device = topology.devices.find(entry => entry.id === budget.deviceId);
        if (!device || device.memoryGroupId !== budget.memoryGroupId) throw new Error("Selected accelerator lost its measured physical identity.");
        if (!(deviceTensorTransportSupported(device) || device.backend === "mps" && device.executionDevice === "mps"
          || ["xpu", "npu", "tpu", "lpu"].includes(device.backend) && retainedDeviceStorageSupported(device))) continue;
        const capacity = device.totalBytes ?? device.recommendedLimitBytes;
        if (!Number.isSafeInteger(capacity) || Number(capacity) < 1 || !Number.isSafeInteger(device.availableBytes)
          || Number(device.availableBytes) < 0 || !Number.isSafeInteger(budget.ceilingBytes) || budget.ceilingBytes < 0) {
          throw new Error("Selected accelerator requires measured capacity before native admission.");
        }
        declarations.push({ deviceId: device.id, executionDevice: device.executionDevice!, memoryGroupId: device.memoryGroupId,
          ceilingBytes: Math.min(Number(capacity), budget.authorizedMaximumBytes ?? budget.ceilingBytes), sharedWithRam: device.memoryGroupId === "ram:system" });
      }
      this.runtimeDevicePlans.set(planned, { signature: JSON.stringify(selected), declarations });
      return await checkCurrent(planned);
    } catch (error) {
      if (error instanceof UltraCensusSourceChangedError) throw error;
      return { ...base, allowed: false, blockers: [...base.blockers,
        `Device resource measurement is unavailable: ${error instanceof Error ? error.message : String(error)}`] };
    }
  }

  async plan(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions = {}): Promise<WorkingMemoryResourcePlan> {
    const plan = await this.planWithoutBuildHeadroom(request, options);
    if (!request.brainId && !options.config && !options.brainDirectory && options.admissionScope !== "existing-runtime") {
      const owned = this.runtimeDevicePlans.get(plan);
      // Retain the exact Main-issued object and declarations. Only this
      // trusted storage-reservation/report update may refresh its signature.
      const ownsDevices = owned && owned.signature === JSON.stringify(plan.deviceResources);
      applyNewBrainBuildHeadroom(plan);
      if (ownsDevices) this.runtimeDevicePlans.set(plan, { ...owned, signature: JSON.stringify(plan.deviceResources) });
    }
    return plan;
  }

  private async planWithoutBuildHeadroom(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions): Promise<WorkingMemoryResourcePlan> {
    const architectureChoice = resolveArchitectureChoice(request, options);
    if (options.config?.nativeArchitecture?.formatVersion === 6 || options.config?.nativeArchitecture?.formatVersion === 7) {
      const descriptor = options.config.nativeArchitecture.formatVersion === 7
        ? validateBasicConnectedArchitectureDescriptor(options.config.nativeArchitecture)
        : validateBasicNativeArchitectureDescriptor(options.config.nativeArchitecture);
      if (!options.brainDirectory || !request.brainId) throw new Error("Saved Basic planning needs its actual retained Brain directory/identity, not descriptor numbers alone.");
      const census = options.basicSavedCensus === undefined
        ? await readBasicPersistedResourceCensus(join(options.brainDirectory, "engine"), request.brainId)
        : requireIssuedBasicPersistedCensus(options.basicSavedCensus);
      if (census.brainId !== request.brainId || census.descriptor.sha256 !== descriptor.sha256 || census.descriptor.formatVersion !== descriptor.formatVersion)
        throw new Error("Saved Basic RCC source changed its actual original identity/birth architecture.");
      await assertBasicPersistedCensusCurrent(census);
      options = { ...options, basicSavedCensus: census, acceleratorAvailable: false };
    }
    const explicitTier = request.hardwareTier ?? options.hardwareTier ?? options.config?.nativeArchitecture?.hardwareTier;
    if (architectureChoice === "basic" || architectureChoice === "standard") {
      if (explicitTier === "ultra-workstation") throw new Error("The selected architecture conflicts with the Ultra resource path.");
      if (options.brainDirectory !== undefined || request.brainId !== undefined) {
        if (architectureChoice === "basic" ? options.basicSavedCensus === undefined : options.config?.nativeArchitecture?.formatVersion !== 5) {
          throw new Error("A saved brain cannot be replaced by a fresh architecture recommendation.");
        }
      } else if (architectureChoice === "basic") {
        if (options.modelBytes !== undefined || options.nativeSizingMode && options.nativeSizingMode !== "ram-first"
            || options.nativeComputeDevice !== undefined || options.nativePrimitiveWorkBudgetMicroseconds !== undefined) {
          throw new Error("Basic requires its own fresh RAM-first inventory, not recorded legacy bytes or another kernel's benchmark.");
        }
        options = { ...options, hardwareTier: options.hardwareTier ?? request.hardwareTier, architectureChoice, acceleratorAvailable: false,
          newBasic: options.newBasic ?? { seed: 7, liquidSteps: 3, liquidMode: "cfc" } };
      } else {
        options = { ...options, hardwareTier: options.hardwareTier ?? request.hardwareTier, architectureChoice,
          newStandardRegional: options.newStandardRegional ?? { regions: 2, revisits: 2 } };
      }
    } else if (architectureChoice === "ultra" && explicitTier !== "ultra-workstation") {
      throw new Error("Explicit Ultra requires the existing Ultra-workstation resource path; no other architecture is substituted.");
    }
    if (options.config?.nativeArchitecture?.formatVersion === 5) {
      // A saved descriptor records geometry, not permission to bypass the
      // source-owned lifecycle gate through ordinary Load/RCC planning.
      validateStandardNativeArchitectureDescriptor(options.config.nativeArchitecture);
      if (!standardArchitecturePublicReady()) {
        throw new Error("New Standard is disabled by this app's availability policy.");
      }
    }
    if (explicitTier === "ultra-workstation") {
      // Only this explicit branch can reach descriptor3. A renderer boolean
      // or a legacy Workstation profile cannot promote runtime readiness.
      requireUltraWorkstationReady();
      if (options.brainDirectory) {
        const engine = join(options.brainDirectory, "engine");
        const source = await readWholeBrainCatalogMetadata(join(engine, "brain.json"));
        const metadata = source.value as Record<string, unknown>;
        const brainId = request.brainId ?? metadata.brain_id;
        if (typeof brainId !== "string" || !brainId) throw new Error("Ultra saved RCC requires its actual complete source identity.");
        const census = await readUltraPersistedForestCensus(engine, brainId, metadata);
        const actual = (ultraPersistedCensusSource(census).metadata.config as Record<string, unknown>).native_architecture as Record<string, unknown> | undefined;
        if (options.config?.nativeArchitecture && options.config.nativeArchitecture.sha256 !== actual?.sha256) throw new Error("Ultra RCC source changed from its recorded native architecture.");
        return this.planUltraConnected({ ...request, hardwareTier: "ultra-workstation",
          systemRamMode: request.systemRamMode ?? options.config?.systemRamMode,
          systemRamSharePercent: request.systemRamSharePercent ?? options.config?.systemRamSharePercent,
          storagePoolMode: request.storagePoolMode ?? options.config?.storagePoolMode,
          storagePoolBytes: request.storagePoolBytes ?? (options.config?.storagePoolBytes ? String(options.config.storagePoolBytes) : undefined)
        }, { currentCensus: census, acceleratorAvailable: options.acceleratorAvailable,
          modelContextLimitTokens: options.modelContextLimitTokens,
          minimumStoragePoolBytes: options.minimumStoragePoolBytes ?? options.config?.storagePoolBytes,
          admissionScope: options.admissionScope ?? "existing-runtime", enforceContextFloor: options.enforceContextFloor });
      }
      const native = options.config?.nativeArchitecture;
      if (native?.formatVersion === 4) throw new Error("Connected Ultra preflight requires actual main-issued preserved-parent census, not descriptor numbers alone.");
      return this.planUltra({ ...request, hardwareTier: "ultra-workstation" }, {
        nativeArchitecture: native === undefined ? undefined : validateUltraNativeArchitectureDescriptor(native),
        acceleratorAvailable: options.acceleratorAvailable, modelContextLimitTokens: options.modelContextLimitTokens,
        minimumStoragePoolBytes: options.minimumStoragePoolBytes, admissionScope: options.admissionScope,
        enforceContextFloor: options.enforceContextFloor });
    }
    const supplied = request.deviceResources ?? options.config?.deviceResources;
    const settings = supplied === undefined ? undefined : validateDeviceResourceSettings(supplied);
    const ram = settings?.allocations.find((entry) => entry.deviceId === "ram:system");
    const selectedRequest = ram ? { ...request, systemRamMode: ram.mode, systemRamSharePercent: ram.mode === "manual" ? ram.percent : undefined } : request;
    if (!settings) return this.planCore(selectedRequest, options);
    let base: WorkingMemoryResourcePlan | undefined;
    try {
      if (!this.dependencies.deviceTopology) throw new Error("Selected device allocations await hardware discovery.");
      const topology = await this.dependencies.deviceTopology(settings);
      const accelerators = topology.devices.filter(device => isAcceleratorKind(device.kind));
      if (architectureChoice === "basic") {
        if (settings.allocations.some(allocation => allocation.deviceId === "ram:system" && !allocation.enabled))
          throw new Error("Basic keeps its canonical state and activity in CPU RAM; enable its RAM allocation even when using projection offload.");
        if (settings.regionalExecution?.enabled) throw new Error("Basic keeps one canonical CPU activity/learning domain; regional whole-model placement is unavailable.");
        const unsupported = settings.allocations.find(allocation => allocation.enabled && accelerators.some(device =>
          device.id === allocation.deviceId && !deviceProjectionSupported(device) && !deviceTensorTransportSupported(device) && !(retainedDeviceStorageSupported(device)
            && ["xpu", "npu", "tpu", "lpu"].includes(device.backend))));
        if (unsupported) throw new Error("Basic projection offload requires verified tensor transport; its exact operation law is qualified before use.");
      }
      // Basic optional grants admit encoded projection staging. They never
      // move its CPU activity/learning domain or enable a second model.
      const placementSettings = settings;
      let spillStorage: AuthorizedSpillStorageSnapshot | undefined;
      if (settings.allowStorageSpill && settings.storageDirectories.length > 0) {
        if (!this.dependencies.spillCapacity) throw new Error("Selected drives await local spill authorization.");
        spillStorage = await this.dependencies.spillCapacity(settings, topology, { brainId: request.brainId,
          selectionId: request.spillPoolSelectionId });
      }
      base = await this.planCore(selectedRequest, { ...options, spillStorage, allowStorageSpill: settings.allowStorageSpill });
      const workspaceBytes = base.context.evidence.workspaceResidentBytes;
      const tokenIndexBytes = base.context.evidence.residentTokenBytesPerToken;
      const pageMetadataBytes = base.context.evidence.contextMetadataBytesPerToken;
      if (workspaceBytes === undefined || tokenIndexBytes === undefined || pageMetadataBytes === undefined) throw new Error("The saved context geometry is unavailable for device placement.");
      const placement = (plan: WorkingMemoryResourcePlan) => planDeviceResources(topology, placementSettings, {
        nativeComputeArchitecture: architectureChoice === "basic" ? "basic3" : "standard16",
        modelBytes: plan.resources.modelBytes,
        fixedRuntimeBytes: plan.resources.runtimeOverheadBytes + (plan.resources.modelMetadataReserveBytes ?? 0)
          + workspaceBytes + (plan.architecture?.packedUpdateScratchBytes ?? 0)
          + (plan.architecture?.packedForwardTensorReserveBytes ?? 0),
        contextBytesPerToken: plan.context.evidence.estimatedKvActivationBytesPerToken + tokenIndexBytes + pageMetadataBytes,
        requestedContextTokens: plan.context.selectedTokens,
        systemRamBudgetBytes: plan.resources.systemRamBudgetBytes,
        systemRamMaximumBytes: plan.resources.safeRamPoolBytes,
        ...(plan.resources.systemRamPlannedDemandBytes === undefined ? {} : {
          deviceDemandBytes: { "ram:system": plan.resources.systemRamPlannedDemandBytes } }),
        diskReserveBytes: plan.resources.mandatoryFreeDiskBytes
      });
      let selected = placement(base);
      const minimums: Record<string, RetainedContextMinimum> = {};
      for (const device of topology.devices) {
        if (!device.executionDevice) continue;
        const compute = nativeDeviceComputeSupported(device, architectureChoice === "basic" ? "basic3" : "standard16") || settings.regionalExecution?.enabled
          && settings.regionalExecution.routes.some(route => route.deviceId === device.id);
        if (!compute && base.context.evidence.nonpackedControlBytes !== undefined) minimums[device.executionDevice] = {
          packedOwnerBytes: 0, controlBytes: base.context.evidence.nonpackedControlBytes,
          transferBytes: (base.context.evidence.retainedContextPageBytes ?? 0) * 4 };
        else if (base.context.evidence.maximumPackedOwnerBytes !== undefined && base.context.evidence.nonpackedControlBytes !== undefined) {
          minimums[device.executionDevice] = { packedOwnerBytes: base.context.evidence.maximumPackedOwnerBytes,
            controlBytes: base.context.evidence.nonpackedControlBytes,
            transferBytes: base.context.evidence.reservedTrainingTransferBytes };
        }
      }
      const pools = architectureChoice === "basic" ? [] : retainedContextPools(topology, selected.budgets, { manual: request.mode === "manual", minimums,
        pageBytes: base.context.evidence.retainedContextPageBytes });
      if (pools.length) {
        base = await this.planCore(selectedRequest, { ...options, spillStorage, allowStorageSpill: settings.allowStorageSpill,
          retainedContextPools: pools });
        selected = placement(base);
      }
      selected.admittedContextMaximumTokens = base.context.maximumTokens;
      if (architectureChoice === "basic") {
        // Projection scratch is not retained Basic context capacity. Keep
        // its ordinary RAM/disk fit authoritative even when HBM is selected.
        selected.projectedContextMaximumTokens = base.context.maximumTokens;
        selected.automaticContextTokens = Math.min(selected.automaticContextTokens, base.context.maximumTokens);
      }
      if (spillStorage) selected.appliedStorage = {
        largestSharedPoolBytes: Math.max(spillStorage.largestSharedPoolBytes, base.resources.sharedStoragePoolBytes),
        chargedBytes: spillStorage.sharedUsedBytes, pendingBytes: spillStorage.sharedPendingBytes,
        groups: spillStorage.groups.map((group) => ({ memoryGroupId: group.physicalGroup, ceilingBytes: group.ceilingBytes,
          availableAfterReserveBytes: group.availableBytes, chargedBytes: group.allocatedBytes,
          pendingBytes: group.pendingBytes, unmaterializedPromiseBytes: group.unmaterializedPromiseBytes }))
      };
      const planned = { ...base, deviceResources: selected, allowed: base.allowed && selected.executionBlockers.length === 0,
        blockers: [...base.blockers, ...selected.executionBlockers] };
      const declarations: RuntimeDeviceDeclaration[] = [];
      const ultraRequested = String(request.hardwareTier ?? options.hardwareTier ?? options.config?.nativeArchitecture?.hardwareTier ?? "") === "ultra-workstation";
      for (const budget of selected.budgets) {
        if (!budget.enabled || !isAcceleratorKind(budget.kind)) continue;
        const device = topology.devices.find(entry => entry.id === budget.deviceId);
        if (!device || device.memoryGroupId !== budget.memoryGroupId) {
          if (ultraRequested) throw new Error("Selected accelerator lost its measured physical identity.");
          continue;
        }
        if (architectureChoice === "basic" && !deviceTensorTransportSupported(device) && !(retainedDeviceStorageSupported(device)
            && ["xpu", "npu", "tpu", "lpu"].includes(device.backend))) continue;
        if (!(device.backend === "cuda" && /^cuda:[0-9]+$/.test(device.executionDevice ?? "")
            || retainedDeviceStorageSupported(device)
            || deviceTensorTransportSupported(device)
            || device.backend === "mps" && device.executionDevice === "mps")) continue;
        const capacity = device.totalBytes ?? device.recommendedLimitBytes;
        if (!Number.isSafeInteger(capacity) || Number(capacity) < 1 || !Number.isSafeInteger(device.availableBytes)
            || Number(device.availableBytes) < 0 || !Number.isSafeInteger(budget.ceilingBytes) || budget.ceilingBytes < 0) {
          if (ultraRequested) throw new Error("Selected accelerator requires measured capacity before native admission.");
          continue;
        }
        declarations.push({ deviceId: device.id, executionDevice: device.executionDevice!, memoryGroupId: device.memoryGroupId,
          ceilingBytes: Math.min(Number(capacity), budget.authorizedMaximumBytes ?? budget.ceilingBytes), sharedWithRam: device.memoryGroupId === "ram:system" });
      }
      this.runtimeDevicePlans.set(planned, { signature: JSON.stringify(selected), declarations });
      if (options.basicSavedCensus) await assertBasicPersistedCensusCurrent(options.basicSavedCensus);
      return planned;
    } catch (error) {
      if (error instanceof BasicCensusSourceChangedError) throw error;
      base ??= await this.planCore(selectedRequest, { ...options, allowStorageSpill: settings.allowStorageSpill });
      return { ...base, allowed: false, blockers: [...base.blockers,
        `Device resource measurement is unavailable: ${error instanceof Error ? error.message : String(error)}`] };
    }
  }

  /** Explicit main-only new-design preflight; never converts a saved brain.
   * Remains unavailable for Build until all shared/lifecycle gates close.
   */
  async planNewStandard(request: WorkingMemoryPlanRequest, options: {
    hardwareTier?: HardwareTier; acceleratorAvailable?: boolean; minimumStoragePoolBytes?: number;
  } = {}): Promise<WorkingMemoryResourcePlan> {
    if (request.brainId !== undefined || request.hardwareTier === "ultra-workstation"
        || Object.keys(options).some(key => !["hardwareTier", "acceleratorAvailable", "minimumStoragePoolBytes"].includes(key))) {
      throw new Error("New Standard preflight requires a new explicit Standard architecture, not a saved/runtime replacement.");
    }
    const plan = await this.plan(request, { ...options, newStandardRegional: { regions: 2, revisits: 2 }, enforceContextFloor: true });
    if (plan.nativeArchitecture?.formatVersion !== 5) throw new Error("New Standard preflight lost its exact selected birth descriptor.");
    return standardArchitecturePublicReady() ? plan : { ...plan, allowed: false, blockers: [...plan.blockers,
      "New Standard is disabled by this app's availability policy."] };
  }

  private async planCore(
    request: WorkingMemoryPlanRequest,
    options: ResourcePlannerOptions = {}
  ): Promise<WorkingMemoryResourcePlan> {
    if (options.basicSavedCensus !== undefined) return this.planSavedBasicCore(request, options);
    const checkpoint = options.brainDirectory
      ? await checkpointModelProfile(options.brainDirectory)
      : {};
    const hardwareTier =
      options.hardwareTier ??
      checkpoint.hardwareTier ??
      options.config?.nativeArchitecture?.hardwareTier ??
      tierForConfig(options.config);
    if (hardwareTier === "ultra-workstation") throw new Error("Ultra native state requires its explicit descriptor3 resource planner.");
    const systemRamMode = request.systemRamMode ?? options.config?.systemRamMode ?? "auto";
    const systemRamSharePercent = request.systemRamSharePercent ??
      (systemRamMode === "manual" ? options.config?.systemRamSharePercent : undefined);
    const storagePoolMode =
      request.storagePoolMode ?? options.config?.storagePoolMode ?? "auto";
    const storagePoolBytes = request.storagePoolBytes ??
      (storagePoolMode === "manual" && options.config?.storagePoolBytes
        ? String(options.config.storagePoolBytes)
        : undefined);
    const savedStandard = options.config?.nativeArchitecture?.formatVersion === 5
      ? validateStandardNativeArchitectureDescriptor(options.config.nativeArchitecture) : undefined;
    const resourceSettings = request.deviceResources ?? options.config?.deviceResources;
    const selectedRam = resourceSettings === undefined ? undefined : validateDeviceResourceSettings(resourceSettings)
      .allocations.find(allocation => allocation.deviceId === "ram:system");
    const autoIncreaseSystemRam = !options.newBasic && selectedRam?.enabled === true && selectedRam.autoIncrease === true;
    const sharedInput = {
      autoIncreaseSystemRam,
      ...(savedStandard ? { sourceActivityEnvelope: standardRegionalActivityEnvelope(savedStandard.shape.dModel,
        savedStandard.regional.regions, savedStandard.regional.revisits) } : {}),
      retainedContextPools: options.retainedContextPools,
      spillStorage: options.spillStorage,
      allowStorageSpill: options.allowStorageSpill,
      request: {
        ...request,
        systemRamMode,
        ...(systemRamSharePercent !== undefined ? { systemRamSharePercent } : {}),
        storagePoolMode,
        ...(storagePoolBytes !== undefined ? { storagePoolBytes } : {})
      },
      resources: await this.resources(),
      benchmark: await this.benchmark(),
      hardwareTier,
      acceleratorAvailable:
        request.acceleratorAvailable ?? options.acceleratorAvailable,
      modelContextLimitTokens: options.modelContextLimitTokens,
      modelHiddenSize: options.modelHiddenSize ?? checkpoint.modelHiddenSize,
      modelLayers: options.modelLayers ?? checkpoint.modelLayers,
      modelContextGeometry: options.modelContextGeometry ?? checkpoint.modelContextGeometry,
      maximumNativeBufferBytes: options.maximumNativeBufferBytes ?? checkpoint.maximumNativeBufferBytes,
      maximumPackedOwnerBytes: options.maximumPackedOwnerBytes ?? checkpoint.maximumPackedOwnerBytes,
      nonpackedControlBytes: options.nonpackedControlBytes ?? checkpoint.nonpackedControlBytes,
      modelUpdateScratchBytes: options.modelUpdateScratchBytes ?? checkpoint.modelUpdateScratchBytes,
      modelWorkspaceSlots: options.modelWorkspaceSlots ?? checkpoint.modelWorkspaceSlots ??
        (options.brainDirectory && options.config ? (options.config.nativeArchitecture?.formatVersion === 7 ? undefined
          : options.config.nativeArchitecture?.shape.workspaceLatents) ?? Math.max(8, Math.floor(options.config.workingMemorySlots / 4)) : undefined),
      fixedWorkingMemoryItems: options.fixedWorkingMemoryItems ?? checkpoint.workingMemoryItems ??
        (options.brainDirectory ? options.config?.workingMemorySlots : undefined),
      minimumStoragePoolBytes:
        options.minimumStoragePoolBytes ??
        (storagePoolMode === "auto"
          ? options.config?.storagePoolBytes
          : undefined),
      admissionScope: options.admissionScope,
      enforceContextFloor: options.enforceContextFloor
    };
    const recordedModelBytes = options.modelBytes ?? checkpoint.modelBytes;
    if (recordedModelBytes !== undefined) {
      // Explicit bytes and materialized checkpoints are legacy/import/runtime
      // facts. Never relabel them as a fresh ground-up architecture estimate.
      return planWorkingMemory({
        ...sharedInput,
        modelBytes: recordedModelBytes,
        runtimeMetadataReserveBytes: checkpoint.runtimeMetadataReserveBytes
      });
    }

    if (options.brainDirectory && options.config) {
      // A saved identity without materialized size facts is not authorization
      // to size/reseal a fresh recommended-tier cortex. Use its existing
      // explicit descriptor, or its legacy recorded tier/item geometry.
      const descriptor = options.config.nativeArchitecture;
      if (descriptor?.formatVersion === 6 || descriptor?.formatVersion === 7)
        throw new Error("Saved Basic cannot fall through its selected-MSS census into a fresh/legacy sizing path.");
      const legacy = groundUpArchitectureProfile(hardwareTier, options.config.workingMemorySlots);
      // The archived descriptor remains unchanged. Unit-strength migration of
      // a native v1 checkpoint needs the current connection-state allocation.
      const runtimeInventory = descriptor?.formatVersion === 5 ? validateStandardNativeArchitectureDescriptor(descriptor).inventory
        : descriptor ? nativeCoreInventory(descriptor.shape,
          descriptor.sizing.routerStorageLayout as "block-sparse-v1" | undefined) : undefined;
      return planWorkingMemory({
        ...sharedInput,
        modelBytes: runtimeInventory ? runtimeInventory.packedLearnedStateBytes! + runtimeInventory.staticNonweightTensorBytes : legacy.checkpointTensorBytes,
        runtimeMetadataReserveBytes: runtimeInventory ? packedOwnerMetadataReserve(runtimeInventory.packedOwners) : legacy.pythonOwnerMetadataReserveBytes,
        modelHiddenSize: descriptor?.shape.dModel ?? sharedInput.modelHiddenSize ?? legacy.dModel,
        modelLayers: descriptor?.shape.layers ?? sharedInput.modelLayers ?? legacy.layers,
      });
    }

    // Before construction there is no checkpoint to stat. Resolve the exact
    // project-owned parameter inventory from the same tier/workspace contract
    // the worker is required to instantiate. A second pass makes constrained
    // Auto plans exact when the first pass safely lowers the requested items.
    let profileItems = prospectiveGroundUpWorkingMemoryItems(
      request,
      hardwareTier,
      options.config
    );
    // Basic needs only the scalar RAM/storage envelope for this first pass,
    // never the old native16 owner's byte estimate. The selected Basic
    // inventory immediately replaces this envelope in the feedback below.
    const bootstrap = options.newBasic ? planWorkingMemory({ ...sharedInput, acceleratorAvailable: false,
      modelBytes: 0, modelHiddenSize: 1, modelLayers: 1 }) : planWorkingMemory({ ...sharedInput,
      architectureProfile: groundUpArchitectureProfile(hardwareTier, profileItems),
      modelBytes: groundUpArchitectureProfile(hardwareTier, profileItems).checkpointTensorBytes });
    if (request.mode !== "manual" && bootstrap.selectedItems > 0) profileItems = bootstrap.selectedItems;
    const sizingInput = {
      hardwareTier,
      storagePoolMayGrow: sharedInput.request.storagePoolMode !== "manual",
      selectedSystemRamBudgetBytes: options.newStandardRegional && autoIncreaseSystemRam
        ? bootstrap.resources.safeRamPoolBytes : bootstrap.resources.systemRamBudgetBytes,
      runtimeBaselineReserveBytes: bootstrap.resources.runtimeOverheadBytes,
      selectedStoragePoolBytes: bootstrap.resources.sharedStoragePoolBytes,
      measuredStorageBytesPerSecond: sharedInput.benchmark.storageBytesPerSecond,
      estimatedTrainingSourceBytes: bootstrap.resources.trainingSourceBytes,
      acceleratorAvailable: options.newBasic ? false : sharedInput.acceleratorAvailable ?? false,
      liquidMode: options.newBasic?.liquidMode ?? "cfc" as const
    };
    const initialLearningMaterials = options.newStandardRegional
      ? initialLearningMaterialsSummary(bootstrap.resources.trainingSourceBytes, true) : undefined;
    const baselineReferenceShape = CONTEXT_MODEL_SHAPE_BY_TIER[hardwareTier];
    const baselineResidual = Math.max(0, bootstrap.resources.systemRamBudgetBytes - sizingInput.runtimeBaselineReserveBytes);
    const baselineActivityPartition = Math.floor(baselineResidual * 0.30);
    const regionalBaseline = options.newStandardRegional ? standardRegionalActivityEnvelope(baselineReferenceShape.hiddenSize,
      options.newStandardRegional.regions, options.newStandardRegional.revisits) : undefined;
    const baselineActivityAvailable = Math.max(0, baselineActivityPartition - (regionalBaseline?.fixedBytes ?? 0));
    const baselineContextTokens = Math.max(CONTEXT_FLOOR_TOKENS_BY_TIER[hardwareTier],
      Math.floor(baselineActivityAvailable * 0.70 /
        (8 * baselineReferenceShape.hiddenSize * baselineReferenceShape.layers + 96 + 16 * baselineReferenceShape.layers
          + (regionalBaseline?.perTokenBytes ?? 0)) / 256) * 256);
    const baselineResidentItems = Math.max(1, Math.floor(baselineActivityPartition * 0.20 /
      (Math.max(4096, 4 * baselineReferenceShape.hiddenSize + 512) + 2 * baselineReferenceShape.hiddenSize + 1)));
    // User selected RAM-first headroom, not a primitive-time ceiling. Optional
    // experiments remain main-only; they cannot silently become Auto policy.
    const workBudget = options.nativePrimitiveWorkBudgetMicroseconds;
    const hasWorkBudget = Number.isSafeInteger(workBudget) && Number(workBudget) > 0;
    const measured = !options.newBasic && options.nativeSizingMode === "balanced-measured" && hasWorkBudget
      ? await this.measureNativeCompute({ device: options.nativeComputeDevice ?? "cpu",
          ramBudgetBytes: bootstrap.resources.systemRamBudgetBytes, hardwareTier })
      : undefined;
    let measurementWarning = options.nativeSizingMode === "balanced-measured" && (!hasWorkBudget || !measured)
      ? "Optional packed-primitive measurement/work budget is unavailable; the shipped native shape policy remains available. No neural throughput or quality is claimed."
      : undefined;
    const freshProfile = (items: number): GroundUpArchitectureProfile | NewStandardArchitectureProfile | NewBasicArchitectureProfile => {
      const input = { ...sizingInput, workingMemoryItems: items,
        ...(initialLearningMaterials ? { initialLearningMaterials } : {}),
        estimatedNeuralGrowthReserveBytes: bootstrap.resources.futureGrowthHeadroomBytes,
        trainingScratchReserveBytes: bootstrap.resources.trainingScratchBytes };
      if (options.newBasic) return basicRamFirstNativeArchitectureProfile({ ...input, architectureChoice: "basic",
        seed: options.newBasic.seed, liquidSteps: options.newBasic.liquidSteps,
        baselineContextTokens: Math.max(2048, baselineContextTokens),
        baselineResidentWorkingMemoryItems: request.mode === "auto" || request.mode === "manual" && request.requestedItems === undefined
          ? items : Math.min(items, baselineResidentItems) });
      if (options.newStandardRegional) return standardRamFirstNativeArchitectureProfile({ ...input, baselineContextTokens,
        baselineResidentWorkingMemoryItems: request.mode === "auto" || request.mode === "manual" && request.requestedItems === undefined
          ? items : Math.min(items, baselineResidentItems) }, options.newStandardRegional);
      if (options.nativeSizingMode === "physical-capacity") return capacityDerivedNativeArchitectureProfile(input);
      if (options.nativeSizingMode === "balanced-measured" && measured && hasWorkBudget) {
        const candidate = balancedMeasuredNativeArchitectureProfile(input, measured, workBudget!);
        if (candidate.nativeArchitecture?.sizing.fitsPrimitiveWorkProxyBudget !== false) return candidate;
        measurementWarning = "The explicit primitive-work proxy budget does not admit the minimum candidate shape; the shipped native policy is retained, not blocked. This is not a measured neural-latency result.";
      }
      return ramFirstNativeArchitectureProfile({ ...input, baselineContextTokens,
        baselineResidentWorkingMemoryItems: request.mode === "auto" || request.mode === "manual" && request.requestedItems === undefined
          ? items : Math.min(items, baselineResidentItems) });
    };
    let planned: WorkingMemoryResourcePlan | undefined;
    const seenItems: number[] = [];
    for (let pass = 0; pass < 8; pass += 1) {
      seenItems.push(profileItems);
      const architectureProfile = freshProfile(profileItems);
      planned = planWorkingMemory({
        ...sharedInput,
        modelBytes: architectureProfile.checkpointTensorBytes,
        modelHiddenSize: architectureProfile.dModel,
        modelLayers: architectureProfile.layers,
        architectureProfile,
        ...(options.newStandardRegional ? {
          modelWorkspaceSlots: architectureProfile.workspaceLatents,
          fixedWorkingMemoryItems: architectureProfile.workingMemoryItems
        } : {})
      });
      if (architectureProfile.nativeArchitecture) {
        const fits = architectureProfile.nativeArchitecture.sizing.fitsPolicyTarget !== false;
        planned = { ...planned, nativeArchitecture: architectureProfile.nativeArchitecture,
          allowed: planned.allowed && fits,
          blockers: fits ? planned.blockers : [...planned.blockers, options.newStandardRegional
            ? "The Standard learning-material target does not fit this RCC allocation. Increase the allocation; its model size was not reduced."
            : "The minimum native shape does not fit the selected core/storage sizing reserve."],
          warnings: [...planned.warnings,
            "Native counts are exact shape inventory; resource/work reserves and any primitive-to-wide-shape extrapolation are estimates, not neural throughput or quality proof.",
            ...(options.newStandardRegional ? ["Standard's fresh seed geometry follows baked and selected learning-material volume, not RCC. It is an engineering estimate, not an exact human or learned-capability measure."] : []),
            ...(measurementWarning ? [measurementWarning] : [])] };
      }
      if (
        planned.selectedItems < 1 ||
        planned.selectedItems === profileItems
      ) {
        return sealFreshResourcePlan(planned);
      }
      profileItems = planned.selectedItems;
    }
    // Integer Auto feedback can alternate by a few items. Resolve once to
    // the lowest observed safe selection and recompute the *same* exact shape
    // used by the worker, instead of returning a descriptor for another count.
    const stableItems = Math.max(1, Math.min(...seenItems, planned!.selectedItems));
    const architectureProfile = freshProfile(stableItems);
    const stable = planWorkingMemory({ ...sharedInput,
      request: { ...sharedInput.request, mode: "manual", requestedItems: String(stableItems) },
      modelBytes: architectureProfile.checkpointTensorBytes, modelHiddenSize: architectureProfile.dModel,
      modelLayers: architectureProfile.layers, architectureProfile,
      ...(options.newStandardRegional ? { modelWorkspaceSlots: architectureProfile.workspaceLatents,
        fixedWorkingMemoryItems: architectureProfile.workingMemoryItems } : {}) });
    const fits = architectureProfile.nativeArchitecture?.sizing.fitsPolicyTarget !== false;
    return sealFreshResourcePlan({ ...stable, mode: request.mode,
      allowed: stable.allowed && fits,
      blockers: fits ? stable.blockers : [...stable.blockers, options.newStandardRegional
        ? "The Standard learning-material target does not fit this RCC allocation. Increase the allocation; its model size was not reduced."
        : "The minimum native shape does not fit the selected core/storage sizing reserve."],
      nativeArchitecture: architectureProfile.nativeArchitecture,
      warnings: [...stable.warnings, "Auto item rounding was stabilized before sealing the exact native shape.",
        ...(measurementWarning ? [measurementWarning] : [])] });
  }

  private async planSavedBasicCore(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions): Promise<WorkingMemoryResourcePlan> {
    const census = requireIssuedBasicPersistedCensus(options.basicSavedCensus);
    await assertBasicPersistedCensusCurrent(census);
    const config = options.config, systemRamMode = request.systemRamMode ?? config?.systemRamMode ?? "auto";
    const storagePoolMode = request.storagePoolMode ?? config?.storagePoolMode ?? "auto";
    const resources = await this.resources();
    await assertBasicPersistedCensusCurrent(census);
    const benchmark = await this.benchmark();
    await assertBasicPersistedCensusCurrent(census);
    const profile = basicSavedResourceProfile(census);
    const plan = planWorkingMemory({ request: { ...request, acceleratorAvailable: false, systemRamMode, storagePoolMode,
      systemRamSharePercent: request.systemRamSharePercent ?? (systemRamMode === "manual" ? config?.systemRamSharePercent : undefined),
      storagePoolBytes: request.storagePoolBytes ?? (storagePoolMode === "manual" && config?.storagePoolBytes ? String(config.storagePoolBytes) : undefined) },
      resources, benchmark, hardwareTier: census.descriptor.hardwareTier, modelBytes: census.selectedCheckpointBytes,
      architectureProfile: profile, acceleratorAvailable: false,
      modelHiddenSize: census.descriptor.shape.dModel, modelLayers: census.currentLayers,
      modelContextGeometry: census.contextGeometry,
      modelWorkspaceSlots: census.bornWorkspaceLatents, fixedWorkingMemoryItems: census.currentWorkingMemoryItems,
      maximumNativeBufferBytes: census.maximumNativeBufferBytes, maximumPackedOwnerBytes: census.maximumOwnerPayloadBytes,
      nonpackedControlBytes: census.nonweightTensorBytes, modelUpdateScratchBytes: census.updateScratchBytes,
      retainedContextPools: options.retainedContextPools, spillStorage: options.spillStorage, allowStorageSpill: options.allowStorageSpill,
      modelContextLimitTokens: options.modelContextLimitTokens,
      minimumStoragePoolBytes: options.minimumStoragePoolBytes ?? (storagePoolMode === "auto" ? config?.storagePoolBytes : undefined),
      admissionScope: options.admissionScope ?? "existing-runtime", enforceContextFloor: true });
    const retained = plan.context.selectedTokens >= census.minimumContextTokens;
    await assertBasicPersistedCensusCurrent(census);
    return { ...plan, nativeArchitecture: census.descriptor, allowed: false,
      blockers: [...plan.blockers, ...(retained ? [] : ["Selected Basic context is below its actual saved retained-input usage; no learned owner was resized or reinitialized."])],
      warnings: [...plan.warnings,
        "Saved Basic counts come from the actual selected MSS physical headers and current sparse/growth geometry. RCC does not scan/authenticate learned payload hashes or grant Source execution; the neural loader performs byte authentication. The unchanged descriptor records birth; reserves are not an OS RSS, throughput, device-fit or integration proof."] };
  }
}
