import type {
  DeviceResourceAllocation, DeviceResourceBudget, DeviceResourceDemand, DeviceResourcePlan,
  DeviceResourceSettings, DeviceResourceTopology, RegionalExecutionSettings, ResourceDevice, ResourceRateMeasurement
} from "../shared/deviceResources";
import { retainedContextPools } from "./retainedContextCapacity";
import { demandAllocationIncrease } from "./demandAllocation";
import { planMemoryTiering } from "../shared/memoryTiering";
import { defaultDeviceAllocationEnabled, deviceProjectionSupported, nativeDeviceComputeSupported, deviceTensorTransportSupported, isMiniVulkanPhysicalId } from "../shared/deviceResources";

const ID = /^[A-Za-z0-9][A-Za-z0-9:._-]{0,255}$/;
const record = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === "object" && !Array.isArray(value);
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const nullableCount = (value: unknown) => value === null || count(value);

export function validateRegionalExecutionSettings(value: unknown): RegionalExecutionSettings {
  if (!record(value) || value.version !== 1 || typeof value.enabled !== "boolean" || value.mode !== "manual" || !Array.isArray(value.routes)
    || Object.keys(value).some(key => !["version", "enabled", "mode", "routes"].includes(key))) throw new Error("Invalid manual regional execution settings.");
  const seen = new Set<string>();
  const routes = value.routes.map(route => {
    if (!record(route) || typeof route.regionId !== "string" || !route.regionId || route.regionId.includes("\0") || seen.has(route.regionId)
      || typeof route.deviceId !== "string" || !ID.test(route.deviceId) || !["native", "packed-cpu-tile-fallback"].includes(String(route.executionMode))
      || Object.keys(route).some(key => !["regionId", "deviceId", "executionMode", "acknowledgePackedCpuFallback"].includes(key))) throw new Error("Invalid or duplicated regional route.");
    seen.add(route.regionId);
    if (route.executionMode === "packed-cpu-tile-fallback" ? route.acknowledgePackedCpuFallback !== true : "acknowledgePackedCpuFallback" in route) {
      throw new Error("Regional fallback requires its own explicit acknowledgment; native routes must not carry it.");
    }
    return { regionId: route.regionId, deviceId: route.deviceId, executionMode: route.executionMode as "native" | "packed-cpu-tile-fallback",
      ...(route.acknowledgePackedCpuFallback === true ? { acknowledgePackedCpuFallback: true as const } : {}) };
  });
  return { version: 1, enabled: value.enabled, mode: "manual", routes };
}

export function validateDeviceResourceSettings(value: unknown): DeviceResourceSettings {
  if (!record(value) || value.version !== 1 || !Array.isArray(value.allocations) || !Array.isArray(value.storageDirectories)
    || typeof value.allowStorageSpill !== "boolean" || typeof value.autoIncreaseStorage !== "boolean"
    || Object.keys(value).some((key) => !["version", "allocations", "storageDirectories", "allowStorageSpill", "autoIncreaseStorage", "regionalExecution"].includes(key))) throw new Error("Invalid device resource settings.");
  const seen = new Set<string>();
  const allocations: DeviceResourceAllocation[] = value.allocations.map((entry) => {
    if (!record(entry) || typeof entry.deviceId !== "string" || !ID.test(entry.deviceId) || seen.has(entry.deviceId)
      || typeof entry.enabled !== "boolean" || typeof entry.autoIncrease !== "boolean" || (entry.mode !== "auto" && entry.mode !== "manual")
      || typeof entry.percent !== "number" || !Number.isFinite(entry.percent) || entry.percent < (entry.deviceId === "ram:system" ? 30 : 1) || entry.percent > 100
      || Object.keys(entry).some((key) => !["deviceId", "enabled", "mode", "percent", "autoIncrease"].includes(key))) throw new Error("Invalid or duplicated device allocation.");
    seen.add(entry.deviceId);
    return { deviceId: entry.deviceId, enabled: entry.enabled, mode: entry.mode as "auto" | "manual", percent: entry.percent, autoIncrease: entry.autoIncrease };
  });
  const storageDirectories = value.storageDirectories.map((path) => {
    if (typeof path !== "string" || !path || path.includes("\0")) throw new Error("Invalid selected storage directory.");
    return path;
  });
  if (new Set(storageDirectories).size !== storageDirectories.length) throw new Error("Selected storage directories must be unique.");
  const regionalExecution = value.regionalExecution === undefined ? undefined : validateRegionalExecutionSettings(value.regionalExecution);
  if (regionalExecution?.enabled && regionalExecution.routes.some(route => !allocations.some(entry => entry.deviceId === route.deviceId && entry.enabled))) {
    throw new Error("Each regional route requires an explicitly enabled device allocation.");
  }
  return { version: 1, allocations, storageDirectories, allowStorageSpill: value.allowStorageSpill, autoIncreaseStorage: value.autoIncreaseStorage,
    ...(regionalExecution ? { regionalExecution } : {}) };
}

function rate(value: unknown): ResourceRateMeasurement | undefined {
  if (value === undefined) return undefined;
  if (!record(value) || !["bytesPerSecond", "sampleBytes", "runs", "medianNanoseconds"].every((key) => count(value[key]) && value[key] > 0)
    || typeof value.measuredAt !== "string" || !Number.isFinite(Date.parse(value.measuredAt))
    || !["memory-copy", "device-transfer", "durable-file-write", "file-read"].includes(String(value.scope))) throw new Error("Invalid resource rate measurement.");
  return value as unknown as ResourceRateMeasurement;
}

export function validateDeviceResourceTopology(value: unknown): DeviceResourceTopology {
  if (!record(value) || value.format !== "omni-device-resource-topology" || value.version !== 1 || value.neuralModelConstructed !== false
    || typeof value.measurementRequested !== "boolean" || typeof value.measuredAt !== "string" || !Number.isFinite(Date.parse(value.measuredAt))
    || typeof value.platform !== "string" || typeof value.architecture !== "string" || !Array.isArray(value.devices)
    || !Array.isArray(value.links) || !Array.isArray(value.warnings) || value.warnings.some((entry) => typeof entry !== "string")) throw new Error("Invalid device topology.");
  const ids = new Set<string>();
  const devices = value.devices.map((entry): ResourceDevice => {
    if (!record(entry) || typeof entry.id !== "string" || !ID.test(entry.id) || ids.has(entry.id)
      || typeof entry.label !== "string" || typeof entry.memoryGroupId !== "string" || !ID.test(entry.memoryGroupId)
      || !["ram", "gpu", "tpu", "lpu", "npu", "storage"].includes(String(entry.kind))
      || !["cpu", "cuda", "mps", "xpu", "npu", "tpu", "lpu", "vulkan", "directml", "filesystem"].includes(String(entry.backend))
      || !["totalBytes", "availableBytes", "allocatedBytes", "reservedBytes"].every((key) => nullableCount(entry[key]))
      || !(entry.unifiedMemory === null || typeof entry.unifiedMemory === "boolean") || typeof entry.nativeComputeSupported !== "boolean"
      || (entry.executionDevice !== undefined && (typeof entry.executionDevice !== "string" ||
        !/^(cpu|cuda:\d+|mps|xpu:\d+|npu:\d+|tpu:\d+|lpu:\d+|privateuseone(?::\d+)?|graphnpu:(?:intel|amd|qualcomm):\d+)$/.test(entry.executionDevice) && !isMiniVulkanPhysicalId(entry.executionDevice)))
      || ["tensorStorageSupported", "allocatorLimitSupported"].some(key => entry[key] !== undefined && typeof entry[key] !== "boolean")
      || entry.projectionOnly !== undefined && typeof entry.projectionOnly !== "boolean"
      || entry.projectionRuntime !== undefined && !["openvino", "vitisai", "qnn"].includes(String(entry.projectionRuntime))
      || (entry.nativeComputeArchitectures !== undefined && (!Array.isArray(entry.nativeComputeArchitectures)
        || entry.nativeComputeArchitectures.some(value => !["basic3", "standard16", "ultra26"].includes(String(value)))
        || new Set(entry.nativeComputeArchitectures).size !== entry.nativeComputeArchitectures.length
        || entry.nativeComputeArchitectures.length > 0 && entry.nativeComputeSupported !== true))
      || (entry.storageUnavailableReason !== undefined && typeof entry.storageUnavailableReason !== "string")
      || (entry.recommendedLimitBytes !== undefined && !nullableCount(entry.recommendedLimitBytes))
      || (entry.poolDirectory !== undefined && (typeof entry.poolDirectory !== "string" || !entry.poolDirectory || entry.poolDirectory.includes("\0")))
      || (entry.filesystemDeviceId !== undefined && (typeof entry.filesystemDeviceId !== "string" || !/^[0-9]{1,32}$/.test(entry.filesystemDeviceId)))
      || (entry.readOnly !== undefined && typeof entry.readOnly !== "boolean")) throw new Error("Invalid or duplicated resource device.");
    if (entry.projectionOnly === true && (entry.kind !== "npu" || entry.backend !== "npu" || entry.unifiedMemory !== true
        || entry.memoryGroupId !== "ram:system" || entry.tensorStorageSupported !== false
        || typeof entry.executionDevice !== "string" || !/^graphnpu:(?:intel|amd|qualcomm):\d+$/.test(entry.executionDevice)
        || !["openvino", "vitisai", "qnn"].includes(String(entry.projectionRuntime))
        || entry.nativeComputeSupported && !deviceProjectionSupported(entry as unknown as ResourceDevice)))
      throw new Error("Invalid shared-RAM projection co-processor.");
    if (typeof entry.executionDevice === "string" && entry.executionDevice.startsWith("graphnpu:") && entry.projectionOnly !== true)
      throw new Error("A graph co-processor cannot be declared as a whole-brain device.");
    const windowsUma = entry.miniCudaWindowsUma === true && String(value.platform).toLowerCase() === "windows" &&
      entry.miniCudaDirect === true && entry.unifiedMemory === true && count(entry.recommendedLimitBytes) &&
      count(entry.totalBytes) && count(entry.availableBytes) && entry.recommendedLimitBytes > 0 &&
      entry.recommendedLimitBytes <= entry.totalBytes && entry.availableBytes <= entry.recommendedLimitBytes;
    if (entry.miniCudaWindowsUma !== undefined && !windowsUma) throw new Error("Invalid Mini CUDA WDDM budget.");
    if (entry.miniCudaDirect !== undefined && (entry.miniCudaDirect !== true || entry.kind !== "gpu" || entry.backend !== "cuda" ||
        typeof entry.unifiedMemory !== "boolean" || entry.memoryGroupId !== (entry.unifiedMemory ? "ram:system" : entry.id) ||
        entry.unifiedMemory && String(value.platform).toLowerCase() !== "linux" && !windowsUma || entry.tensorStorageSupported !== false ||
        entry.allocatorLimitSupported !== false || entry.nativeComputeSupported !== false || entry.projectionOnly === true ||
        entry.allocatedBytes !== null || entry.reservedBytes !== null || typeof entry.executionDevice !== "string" ||
        !/^cuda:\d+$/.test(entry.executionDevice) || !Number.isSafeInteger(entry.totalBytes) || !Number.isSafeInteger(entry.availableBytes)))
      throw new Error("Invalid Mini-only NVIDIA projection device.");
    if ((entry.backend === "vulkan" || entry.miniVulkanDirect !== undefined || isMiniVulkanPhysicalId(entry.executionDevice)
        || isMiniVulkanPhysicalId(entry.id)) &&
        (entry.backend !== "vulkan" || entry.miniVulkanDirect !== true || entry.kind !== "gpu" ||
          !isMiniVulkanPhysicalId(entry.id) || entry.executionDevice !== entry.id || typeof entry.unifiedMemory !== "boolean" ||
          entry.memoryGroupId !== (entry.unifiedMemory ? "ram:system" : entry.id) || entry.tensorStorageSupported !== false ||
          entry.allocatorLimitSupported !== false || entry.nativeComputeSupported !== false || entry.projectionOnly === true ||
          entry.miniCudaDirect !== undefined || entry.nativeMiniMetal !== undefined || entry.measurement !== undefined ||
          entry.allocatedBytes !== null || entry.reservedBytes !== null ||
          !count(entry.totalBytes) || entry.totalBytes < 1 || !count(entry.availableBytes) || entry.availableBytes > entry.totalBytes ||
          !count(entry.recommendedLimitBytes) || entry.recommendedLimitBytes < 1 || entry.recommendedLimitBytes > entry.totalBytes))
      throw new Error("Invalid Mini-only physical Vulkan projection device.");
    if (entry.miniRocmProjection !== undefined && (entry.miniRocmProjection !== true || entry.kind !== "gpu" || entry.backend !== "cuda" ||
        entry.miniCudaDirect !== undefined || !deviceTensorTransportSupported(entry as unknown as ResourceDevice)))
      throw new Error("Invalid ROCm projection observation.");
    ids.add(entry.id);
    rate(entry.measurement);
    const readMeasurement = rate(entry.readMeasurement);
    if (readMeasurement && (entry.kind !== "storage" || readMeasurement.scope !== "file-read")) throw new Error("Invalid storage read measurement.");
    return structuredClone(entry) as unknown as ResourceDevice;
  });
  const hostRam = devices.find(entry => entry.id === "ram:system" && entry.memoryGroupId === "ram:system" &&
    entry.backend === "cpu" && entry.kind === "ram" && entry.executionDevice === "cpu");
  if (devices.some(entry => entry.miniCudaDirect && entry.unifiedMemory &&
      (hostRam?.availableBytes == null || hostRam.totalBytes !== entry.totalBytes || entry.totalBytes == null || entry.totalBytes < 1 ||
        entry.availableBytes == null || entry.availableBytes > Math.min(entry.totalBytes, hostRam.availableBytes))))
    throw new Error("Mini CUDA must use measured shared host RAM, not an independent memory pool.");
  const links = value.links.map((entry) => {
    if (!record(entry) || typeof entry.from !== "string" || !ids.has(entry.from) || typeof entry.to !== "string" || !ids.has(entry.to)
      || entry.from === entry.to || !(entry.peerAccess === null || typeof entry.peerAccess === "boolean")) throw new Error("Invalid resource transfer link.");
    rate(entry.measurement);
    return structuredClone(entry) as unknown as DeviceResourceTopology["links"][number];
  });
  if (new Set(links.map((link) => `${link.from}>${link.to}`)).size !== links.length) throw new Error("Resource transfer links must be unique.");
  return { format: "omni-device-resource-topology", version: 1, measuredAt: value.measuredAt,
    platform: value.platform, architecture: value.architecture, devices, links,
    measurementRequested: value.measurementRequested, neuralModelConstructed: false, warnings: [...value.warnings] as string[] };
}

export function planDeviceResources(rawTopology: DeviceResourceTopology, rawSettings: DeviceResourceSettings, demand: DeviceResourceDemand): DeviceResourcePlan {
  const topology = validateDeviceResourceTopology(rawTopology);
  const settings = validateDeviceResourceSettings(rawSettings);
  const demandKeys = ["modelBytes", "fixedRuntimeBytes", "contextBytesPerToken", "requestedContextTokens", "systemRamBudgetBytes", "diskReserveBytes"];
  if (!record(demand) || demandKeys.some((key) => !count(demand[key]))
    || Object.keys(demand).some((key) => !demandKeys.includes(key) && !["deviceDemandBytes", "systemRamMaximumBytes", "nativeComputeArchitecture"].includes(key))
    || demand.nativeComputeArchitecture !== undefined && !["basic3", "standard16", "ultra26"].includes(demand.nativeComputeArchitecture)
    || demand.contextBytesPerToken < 1) throw new Error("Device resource demand requires measured nonnegative byte counts.");
  if (demand.systemRamMaximumBytes !== undefined && !count(demand.systemRamMaximumBytes)) throw new Error("RAM demand maximum requires exact measured safe bytes.");
  if (demand.deviceDemandBytes !== undefined && (!record(demand.deviceDemandBytes)
      || Object.entries(demand.deviceDemandBytes).some(([id, value]) => !topology.devices.some(device => device.id === id) || !count(value)))) {
    throw new Error("Device demand must bind exact observed device identities and byte counts.");
  }
  const selections = new Map(settings.allocations.map((entry) => [entry.deviceId, entry]));
  const blockers: string[] = [];
  const budgets = topology.devices.map((device): DeviceResourceBudget => {
    const nativeCompute = nativeDeviceComputeSupported(device, demand.nativeComputeArchitecture);
    const projection = deviceProjectionSupported(device);
    const cooperativeTransport = deviceTensorTransportSupported(device);
    const selected = selections.get(device.id) ?? { deviceId: device.id, enabled: defaultDeviceAllocationEnabled(device),
      mode: "auto" as const, percent: 90, autoIncrease: false };
    let capacity = device.totalBytes, reserve = 0, ceiling = 0;
    if (device.kind === "ram") {
      ceiling = Math.min(capacity ?? 0, demand.systemRamBudgetBytes);
      reserve = Math.max(0, (capacity ?? 0) - ceiling);
      if (selected.mode === "manual") ceiling = Math.min(ceiling, Math.floor((capacity ?? 0) * selected.percent / 100));
    } else if (device.kind === "storage") {
      reserve = demand.diskReserveBytes;
      capacity = device.availableBytes;
      ceiling = Math.floor(Math.max(0, (capacity ?? 0) - reserve) * selected.percent / 100);
    } else {
      capacity ??= device.recommendedLimitBytes ?? null;
      reserve = Math.floor((capacity ?? 0) / 10);
      ceiling = Math.floor(Math.max(0, (capacity ?? 0) - reserve) * selected.percent / 100);
      if (device.memoryGroupId === "ram:system") ceiling = Math.min(ceiling, demand.systemRamBudgetBytes);
      if (device.recommendedLimitBytes !== undefined && device.recommendedLimitBytes !== null) ceiling = Math.min(ceiling, device.recommendedLimitBytes);
    }
    const enabled = selected.enabled && !(device.kind === "storage" && (!settings.allowStorageSpill || device.readOnly));
    if (enabled && capacity === null) blockers.push(`${device.label}: memory capacity is unknown.`);
    const acknowledgedFallback = device.backend === "cuda" && !device.miniCudaDirect && settings.regionalExecution?.enabled
      && settings.regionalExecution.routes.some(route => route.deviceId === device.id && route.executionMode === "packed-cpu-tile-fallback" && route.acknowledgePackedCpuFallback === true);
    const budget: DeviceResourceBudget = { deviceId: device.id, memoryGroupId: device.memoryGroupId, kind: device.kind, enabled,
      capacityBytes: capacity, ceilingBytes: enabled ? ceiling : 0, currentlyAvailableBytes: device.availableBytes,
      reserveBytes: reserve, selection: selected.mode, autoIncrease: selected.autoIncrease,
      ...(capacity === null ? { reason: "capacity-unavailable" } : {}) };
    const demandBytes = demand.deviceDemandBytes?.[device.id];
    const autoIncrease = enabled && selected.autoIncrease && (device.kind !== "storage" || settings.allowStorageSpill && settings.autoIncreaseStorage);
    if (autoIncrease && capacity !== null) {
      let safeCapacity = device.kind === "ram" ? Math.min(capacity, demand.systemRamMaximumBytes ?? demand.systemRamBudgetBytes)
        : Math.max(0, capacity - reserve);
      if (device.kind !== "ram" && device.memoryGroupId === "ram:system") safeCapacity = Math.min(safeCapacity,
        demand.systemRamMaximumBytes ?? demand.systemRamBudgetBytes);
      if (device.recommendedLimitBytes != null) safeCapacity = Math.min(safeCapacity, device.recommendedLimitBytes);
      if (device.kind === "ram") budget.reserveBytes = Math.max(0, (device.totalBytes ?? 0) - safeCapacity);
      budget.baselineCeilingBytes = budget.ceilingBytes;
      budget.authorizedMaximumBytes = safeCapacity;
      if (demandBytes !== undefined) {
        const increase = demandAllocationIncrease({ currentCeilingBytes: budget.ceilingBytes, capacityBytes: safeCapacity,
          authorizedMaximumBytes: safeCapacity, requiredBytes: demandBytes, enabled, autoIncrease });
        budget.ceilingBytes = increase.ceilingBytes;
        budget.effectivePercent = increase.effectivePercent;
        budget.demandAutoIncrease = increase;
        if (!increase.fitsSelectedMargin) blockers.push(`${device.label}: workload needs more capacity than its opt-in maximum can provide below the 90% lock.`);
      }
    } else if (demandBytes !== undefined && demandBytes > 0 && (!enabled || demandBytes > budget.ceilingBytes)) {
      blockers.push(`${device.label}: requested demand does not fit its selected ceiling; automatic increase is not enabled.`);
    }
    const retainedStorage = retainedContextPools(topology, [budget]).length > 0;
    if (enabled && device.kind !== "storage" && !nativeCompute && !projection && !acknowledgedFallback && !retainedStorage && !cooperativeTransport)
      blockers.push(`${device.label}: its native compute backend and retained-context storage interface are unavailable.`);
    // Storage permission does not activate a regional route or label CUDA
    // packed arithmetic native. A supported compute device is still required.
    return budget;
  });
  const devices = new Map(topology.devices.map((device) => [device.id, device]));
  for (const selection of settings.allocations) if (selection.enabled && !devices.has(selection.deviceId)) blockers.push(`Selected device ${selection.deviceId} is unavailable.`);
  if (budgets.some(budget => budget.enabled && (devices.get(budget.deviceId)?.projectionOnly
        || !nativeDeviceComputeSupported(devices.get(budget.deviceId)!, demand.nativeComputeArchitecture)
          && devices.get(budget.deviceId)?.memoryGroupId === "ram:system"
          && deviceTensorTransportSupported(devices.get(budget.deviceId)!)))
      && !budgets.some(budget => budget.enabled && devices.get(budget.deviceId)?.kind === "ram"))
    blockers.push("CPU co-processors require the existing system RAM allocation for the canonical brain.");
  if (!budgets.some((budget) => budget.enabled && budget.kind !== "storage" && nativeDeviceComputeSupported(devices.get(budget.deviceId)!, demand.nativeComputeArchitecture))) blockers.push("Select a supported execution device.");
  const executionBlockers = [...blockers];
  const memoryGroupCeilings: Record<string, number> = Object.create(null);
  const physicalGroups = new Map<string, number>();
  const memoryGroups = new Map<string, number>();
  const storageGroups = new Map<string, number>();
  for (const budget of budgets) {
    const device = devices.get(budget.deviceId)!;
    const unknownRocmPool = device.backend === "cuda" && device.unifiedMemory === null
      && device.memoryGroupId === "rocm:physical-unverified";
    if (device.miniVulkanDirect) continue; // A transient projection heap never expands model placement capacity.
    if (device.kind !== "storage" && device.totalBytes !== null && !unknownRocmPool) physicalGroups.set(device.memoryGroupId, Math.max(physicalGroups.get(device.memoryGroupId) ?? 0, device.totalBytes));
    if (!budget.enabled) continue;
    memoryGroupCeilings[budget.memoryGroupId] = Math.max(memoryGroupCeilings[budget.memoryGroupId] ?? 0, budget.ceilingBytes);
    const groups = budget.kind === "storage" ? storageGroups : memoryGroups;
    if (!unknownRocmPool) groups.set(budget.memoryGroupId, Math.max(groups.get(budget.memoryGroupId) ?? 0, budget.ceilingBytes));
  }
  const sum = (values: Iterable<number>) => { let total = 0; for (const value of values) total += value; if (!Number.isSafeInteger(total)) throw new Error("Resource capacity exceeds exact integer accounting."); return total; };
  const physicalMemoryCapacityBytes = sum(physicalGroups.values());
  const selectedMemoryCapacityBytes = sum(memoryGroups.values());
  const selectedStorageCapacityBytes = sum(storageGroups.values());
  const usable = sum([Math.floor(selectedMemoryCapacityBytes * 0.9), Math.floor(selectedStorageCapacityBytes * 0.75)]);
  const fixed = sum([demand.modelBytes, demand.fixedRuntimeBytes]);
  const spendable = Math.max(0, usable - fixed);
  const maximum = Math.floor(spendable / demand.contextBytesPerToken);
  if (fixed > usable) blockers.push("The weighted model and fixed runtime reserve do not fit the selected pools.");
  if (demand.requestedContextTokens > maximum) blockers.push("The requested context, weighted state, and runtime reserve do not fit the selected pools.");
  const tiering = planMemoryTiering(topology, budgets);
  return { version: 1, topologyMeasuredAt: topology.measuredAt, budgets, placementOrder: tiering.placementOrder, tiering, memoryGroupCeilings,
    physicalMemoryCapacityBytes, selectedMemoryCapacityBytes, selectedStorageCapacityBytes,
    projectedContextMaximumTokens: maximum, maximumBasis: "weighted-state-and-reserves-deduplicated-physical-pools",
    automaticContextTokens: Math.min(maximum, demand.requestedContextTokens), fits: blockers.length === 0, blockers, executionBlockers };
}
