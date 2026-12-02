import { DEFAULT_DEVICE_RESOURCE_SETTINGS, deviceTensorTransportSupported,
  type DeviceResourceSettings, type DeviceResourceTopology, type ResourceDevice } from "../shared/deviceResources";
import { MINI_REGIONAL_PROJECTION_LIMIT, miniProjectionRegionIndex, observedMiniRegionalProjectionDevice,
  type MiniRegionalProjection } from "../shared/miniRegionalProjection";
import type { BrainConfig } from "../shared/types";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";
import { isMiniCudaPhysicalDevice, isMiniTransientProjectionDevice, planMiniCudaChatDevice } from "./miniConnectedCudaChat";
import { isNativeIntelMiniMetalId } from "./miniConnectedMetalChat";
import type { MiniRegionalCudaGrantChoice, RuntimeDeviceDeclaration } from "./sharedResourceRegistry";

/** Projection prices against the CPU owner's already-issued RAM ceiling.
 * This view cannot request RAM increases or spill and is never persisted. */
function projectionAllocatorSettings(settings: DeviceResourceSettings): DeviceResourceSettings {
  const { regionalExecution: _, ...device } = settings;
  return { ...device, allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [],
    allocations: device.allocations.filter(row => !row.deviceId.startsWith("storage:")).map(row =>
      row.deviceId === "ram:system" && row.autoIncrease ? { ...row, autoIncrease: false } : row) };
}

export function decodeMiniRegionalProjection(value: unknown, regionCount = MINI_REGIONAL_PROJECTION_LIMIT): MiniRegionalProjection {
  const scope = value as { deviceId?: unknown; regionIds?: unknown } | undefined;
  if (!scope || typeof scope !== "object" || ![Object.prototype, null].includes(Object.getPrototypeOf(scope)) ||
      Reflect.ownKeys(scope).length !== 2 || ["deviceId", "regionIds"].some(key => {
        const entry = Object.getOwnPropertyDescriptor(scope, key);
        return !entry?.enumerable || !Object.hasOwn(entry, "value");
      }) || !isMiniTransientProjectionDevice(scope.deviceId) || !Array.isArray(scope.regionIds) || scope.regionIds.length > regionCount ||
      regionCount < 2 || regionCount > MINI_REGIONAL_PROJECTION_LIMIT)
    throw new Error("Connected Mini regional projection needs one stable physical accelerator and its bounded region IDs.");
  const ids = Array.from(scope.regionIds, value => miniProjectionRegionIndex(value));
  if (ids.some((value, index) => value < 0 || value >= regionCount || index > 0 && value <= ids[index - 1]!))
    throw new Error("Connected Mini regional projection must identify distinct original regions in their saved order.");
  return Object.freeze({ deviceId: scope.deviceId, regionIds: Object.freeze(ids.map(index => `mini-region-${index}`)) });
}

function decodeMiniRegionalCudaScopes(value: unknown, regionCount: number, minimum: number): readonly MiniRegionalProjection[] {
  if (!Array.isArray(value) || value.length < minimum || value.length > regionCount)
    throw new Error("Connected Mini regional CUDA needs a bounded complete projection cohort.");
  const devices = new Set<string>(), regions = new Set<string>();
  const scopes = Array.from(value, entry => {
    const scope = decodeMiniRegionalProjection(entry, regionCount), device = scope.deviceId.toLowerCase();
    if (!isMiniCudaPhysicalDevice(scope.deviceId) || devices.has(device) || !scope.regionIds.length)
      throw new Error("Connected Mini regional projection needs distinct physical CUDA devices with original regions.");
    if (scope.regionIds.some(region => regions.has(region)))
      throw new Error("Connected Mini regional CUDA needs disjoint original regions.");
    devices.add(device); scope.regionIds.forEach(region => regions.add(region));
    return scope;
  });
  return Object.freeze(scopes.sort((a, b) => a.deviceId < b.deviceId ? -1 : a.deviceId > b.deviceId ? 1 : 0));
}

export function decodeMiniRegionalCudaProjectionCohort(value: unknown, regionCount = MINI_REGIONAL_PROJECTION_LIMIT): readonly MiniRegionalProjection[] {
  return decodeMiniRegionalCudaScopes(value, regionCount, 2);
}

/** A one-shot grant may retain a single surviving scope, never a new Load policy. */
export function decodeActiveMiniRegionalCudaProjectionCohort(value: unknown): readonly MiniRegionalProjection[] {
  return decodeMiniRegionalCudaScopes(value, MINI_REGIONAL_PROJECTION_LIMIT, 1);
}

/** An explicit assignment of original regions, not a device placement or grant. */
export function selectMiniRegionalCudaProjectionCohort(settings: DeviceResourceSettings | undefined,
  regionCount = MINI_REGIONAL_PROJECTION_LIMIT): readonly MiniRegionalProjection[] | undefined {
  const choices = settings?.allocations.filter(row => row.enabled && row.deviceId !== "ram:system" && !row.deviceId.startsWith("storage:")) ?? [];
  if (choices.length < 2) return undefined;
  const regional = settings?.regionalExecution;
  if (choices.length > regionCount || !regional?.enabled || choices.some(row => row.autoIncrease || !isMiniCudaPhysicalDevice(row.deviceId)))
    throw new Error("Connected Mini needs fixed dedicated NVIDIA CUDA GPUs with explicit regional routes for a multi-device projection.");
  const regions = new Map(choices.map(row => [row.deviceId, [] as string[]]));
  for (const route of regional.routes) {
    const group = regions.get(route.deviceId);
    if (!group || route.executionMode !== "native" || route.acknowledgePackedCpuFallback !== undefined)
      throw new Error("Connected Mini CUDA cohort needs native routes to its explicitly enabled physical GPUs.");
    group.push(route.regionId);
  }
  if ([...regions.values()].some(ids => !ids.length))
    throw new Error("Each selected CUDA GPU needs at least one original region; disable unused GPUs.");
  return decodeMiniRegionalCudaProjectionCohort([...regions].map(([deviceId, regionIds]) => ({ deviceId,
    regionIds: regionIds.sort((a, b) => miniProjectionRegionIndex(a) - miniProjectionRegionIndex(b)) })), regionCount);
}

/** Price the original scopes against one catalog. A missing device keeps its regions on CPU. */
export function reviewMiniRegionalCudaProjectionCohort(settings: DeviceResourceSettings | undefined,
  reviewed: readonly MiniRegionalProjection[], regionCount: number, topology: DeviceResourceTopology,
  ramCeiling: number): readonly MiniRegionalCudaGrantChoice[] | undefined {
  if (!settings) return undefined;
  const validated = validateDeviceResourceSettings(settings), current = selectMiniRegionalCudaProjectionCohort(validated, regionCount);
  if (!current || JSON.stringify(current) !== JSON.stringify(reviewed) ||
      validated.allocations.some(row => row.deviceId === "ram:system" && !row.enabled)) return undefined;
  const remaining = projectionAllocatorSettings(validated);
  const choices: MiniRegionalCudaGrantChoice[] = [], ordinals = new Set<string>();
  for (const scope of current) {
    const observed = topology.devices.find(row => row.id === scope.deviceId);
    if (!observed || observed.miniCudaDirect || observed.unifiedMemory !== false ||
        observed.allocatorLimitSupported !== true || observed.tensorStorageSupported !== true) continue;
    const declaration = planMiniCudaChatDevice(topology, { ...remaining,
      allocations: remaining.allocations.filter(row => row.deviceId === "ram:system" || row.deviceId === scope.deviceId) }, ramCeiling);
    if (!declaration || declaration.deviceId !== scope.deviceId || declaration.memoryGroupId !== scope.deviceId ||
        declaration.sharedWithRam !== false || declaration.executionDevice !== observed.executionDevice) continue;
    if (ordinals.has(declaration.executionDevice)) return undefined;
    ordinals.add(declaration.executionDevice);
    choices.push(Object.freeze({ scope, declaration }));
  }
  return choices.length ? Object.freeze(choices) : undefined;
}

/** A saved scope is placement intent only, not an accelerator grant. */
export function selectMiniRegionalProjection(settings: DeviceResourceSettings | undefined, regionCount: number): MiniRegionalProjection | undefined {
  if (!settings?.regionalExecution?.enabled) return undefined;
  const choices = settings.allocations.filter(row => row.enabled && isMiniTransientProjectionDevice(row.deviceId));
  const routes = settings.regionalExecution.routes;
  if (choices.length !== 1 || choices[0]!.autoIncrease || routes.some(route => route.executionMode !== "native" ||
      route.deviceId !== choices[0]!.deviceId || route.acknowledgePackedCpuFallback !== undefined))
    throw new Error("Connected Mini regional projection requires one explicitly enabled fixed device and native LittleBit routes.");
  return decodeMiniRegionalProjection({ deviceId: choices[0]!.deviceId,
    regionIds: routes.map(route => route.regionId).sort((a, b) => miniProjectionRegionIndex(a) - miniProjectionRegionIndex(b)) }, regionCount);
}

/** A companion can draft placement preferences, not issue native device grants. */
export function companionMiniRegionalProjection(config: BrainConfig, observed?: readonly ResourceDevice[]) {
  const descriptor = config.nativeArchitecture, settings = config.deviceResources;
  if (config.architectureChoice !== "mini" || descriptor?.formatVersion !== 9 ||
      descriptor.regions.length < 2 || descriptor.regions.length > MINI_REGIONAL_PROJECTION_LIMIT) return undefined;
  const regionIds = descriptor.regions.map((_, index) => `mini-region-${index}`);
  const allocations = settings?.allocations.filter(row => row.enabled && row.deviceId !== "ram:system" &&
    !row.deviceId.startsWith("storage:")) ?? [];
  const deviceIds = allocations.length <= regionIds.length && allocations.every(row => !row.autoIncrease &&
    (allocations.length === 1 ? isMiniTransientProjectionDevice(row.deviceId) : isMiniCudaPhysicalDevice(row.deviceId)))
    ? allocations.map(row => row.deviceId) : [];
  const enabled = settings?.regionalExecution?.enabled === true;
  const routes = enabled ? settings!.regionalExecution!.routes.filter(route => route.executionMode === "native" &&
    regionIds.includes(route.regionId) && deviceIds.includes(route.deviceId)).map(({ regionId, deviceId }) => ({ regionId, deviceId })) : [];
  return { regionIds, deviceIds, enabled, routes, ...(observed ? {
    candidateDeviceIds: [...new Set([...deviceIds, ...observed.filter(observedMiniRegionalProjectionDevice).map(row => row.id)])]
  } : {}) };
}

export function checkedCompanionMiniRegionalProjection(config: BrainConfig, value: unknown, observed?: readonly ResourceDevice[]): DeviceResourceSettings {
  const review = companionMiniRegionalProjection(config, observed);
  const draft = value as { enabled?: unknown; routes?: unknown; deviceIds?: unknown } | undefined;
  const keys = draft && typeof draft === "object" ? Object.keys(draft).sort().join(",") : "";
  const withDevices = keys === "deviceIds,enabled,routes";
  if (!review || !draft || (!withDevices && keys !== "enabled,routes") ||
      typeof draft.enabled !== "boolean" || !Array.isArray(draft.routes) || draft.routes.length > review.regionIds.length ||
      (!draft.enabled && draft.routes.length > 0))
    throw new Error("Review Mini regional projections and use the existing fixed allocations.");
  let deviceIds = review.deviceIds;
  if (withDevices) {
    const candidates = review.candidateDeviceIds;
    if (!candidates || !Array.isArray(draft.deviceIds) || draft.deviceIds.length > (draft.enabled ? review.regionIds.length : 1) ||
        draft.deviceIds.some(id => typeof id !== "string" || !candidates.includes(id)) ||
        new Set(draft.deviceIds.map(id => id.toLowerCase())).size !== draft.deviceIds.length)
      throw new Error("Use only reviewed Mini accelerator allocations.");
    deviceIds = draft.deviceIds;
    if (deviceIds.length > 1) {
      const known = deviceIds.map(id => observed?.find(row => row.id === id));
      const ordinals = new Set<string>();
      if (deviceIds.some((id, index) => {
        const row = known[index];
        if (!row) return !isMiniCudaPhysicalDevice(id) || review.deviceIds.length < 2 || !review.deviceIds.includes(id);
        if (!isMiniCudaPhysicalDevice(id) || row.backend !== "cuda" || row.memoryGroupId !== id || row.unifiedMemory !== false ||
            row.miniCudaDirect || row.miniRocmProjection || /\b(?:ROCm|AMD|HIP)\b/i.test(row.label) ||
            !row.executionDevice || row.allocatorLimitSupported !== true || !deviceTensorTransportSupported(row) ||
            ordinals.has(row.executionDevice)) return true;
        ordinals.add(row.executionDevice);
        return false;
      })) throw new Error("A Mini multi-device group requires distinct dedicated NVIDIA GPUs.");
    }
  }
  if (draft.enabled && !deviceIds.length) throw new Error("Enable a fixed Mini accelerator before assigning regions.");
  const assigned = new Set<string>();
  const routes = draft.routes.map(value => {
    const route = value as { regionId?: unknown; deviceId?: unknown } | undefined;
    if (!route || typeof route !== "object" || Object.keys(route).sort().join(",") !== "deviceId,regionId" ||
        typeof route.regionId !== "string" || !review.regionIds.includes(route.regionId) || assigned.has(route.regionId) ||
        typeof route.deviceId !== "string" || !deviceIds.includes(route.deviceId))
      throw new Error("Use only original regions and their available saved device allocations.");
    assigned.add(route.regionId);
    return { regionId: route.regionId, deviceId: route.deviceId, executionMode: "native" as const };
  }).sort((a, b) => miniProjectionRegionIndex(a.regionId) - miniProjectionRegionIndex(b.regionId));
  if (withDevices && draft.enabled && deviceIds.some(id => !routes.some(route => route.deviceId === id)))
    throw new Error("Assign an original region to every selected Mini accelerator.");
  const base = config.deviceResources ?? { ...DEFAULT_DEVICE_RESOURCE_SETTINGS, allowStorageSpill: false };
  const allocations = withDevices ? [
    ...base.allocations.map(row => row.deviceId === "ram:system" || row.deviceId.startsWith("storage:") ? row :
      deviceIds.includes(row.deviceId) ? { ...row, enabled: true, autoIncrease: false } : { ...row, enabled: false }),
    ...deviceIds.filter(id => !base.allocations.some(row => row.deviceId === id)).map(deviceId =>
      ({ deviceId, enabled: true, mode: "auto" as const, percent: 90, autoIncrease: false }))
  ] : base.allocations;
  const next = validateDeviceResourceSettings({ ...base, allocations, regionalExecution: { version: 1, mode: "manual", enabled: draft.enabled, routes } });
  if (draft.enabled) {
    if (deviceIds.length > 1) selectMiniRegionalCudaProjectionCohort(next, review.regionIds.length);
    else selectMiniRegionalProjection(next, review.regionIds.length);
  }
  return next;
}

/** Only the same cold-reviewed choice may narrow the current one-shot grant.
 * Existing backend allocators still make their own admission decisions. */
export function prepareMiniRegionalProjectionPreferences(settings: DeviceResourceSettings | undefined,
  reviewed: MiniRegionalProjection | undefined, regionCount: number):
  { settings: DeviceResourceSettings | undefined; scope: MiniRegionalProjection | undefined } | undefined {
  if (!settings) return reviewed ? undefined : { settings, scope: undefined };
  const validated = validateDeviceResourceSettings(settings), active = selectMiniRegionalProjection(validated, regionCount);
  if (JSON.stringify(active) !== JSON.stringify(reviewed) || active && !active.regionIds.length ||
      validated.allocations.some(row => row.deviceId === "ram:system" && !row.enabled)) return undefined;
  return { settings: projectionAllocatorSettings(validated), scope: active };
}

export function miniRegionalProjectionMatchesDevice(scope: MiniRegionalProjection | undefined,
  declaration: Pick<RuntimeDeviceDeclaration, "deviceId" | "executionDevice">): boolean {
  return !scope || scope.deviceId === declaration.deviceId ||
    scope.deviceId === "mps:0" && declaration.executionDevice === "mps" && isNativeIntelMiniMetalId(declaration.deviceId);
}
