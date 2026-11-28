import { isMiniVulkanPhysicalId, type DeviceResourceSettings, type DeviceResourceTopology } from "../shared/deviceResources";
import { planDeviceResources, validateDeviceResourceSettings, validateDeviceResourceTopology } from "./deviceResourcePlan";
import type { RuntimeDeviceDeclaration } from "./sharedResourceRegistry";

const MIN_VULKAN_BYTES = 66 * 1024 * 1024 + 65536;

export const isMiniVulkanProjectionDevice = isMiniVulkanPhysicalId;

export function isMiniVulkanProjectionDeclaration(value: Readonly<RuntimeDeviceDeclaration>): boolean {
  return isMiniVulkanPhysicalId(value.deviceId) && value.executionDevice === value.deviceId &&
    typeof value.sharedWithRam === "boolean" && value.memoryGroupId === (value.sharedWithRam ? "ram:system" : value.deviceId) &&
    Number.isSafeInteger(value.ceilingBytes) && value.ceilingBytes >= MIN_VULKAN_BYTES;
}

/** A measured projection-only Vulkan heap; not residency or math qualification. */
export function planMiniVulkanProjection(observation: DeviceResourceTopology, value: DeviceResourceSettings | undefined,
  ramBudget: number): Readonly<RuntimeDeviceDeclaration> | undefined {
  if (!Number.isSafeInteger(ramBudget) || ramBudget < 1) return undefined;
  const topology = validateDeviceResourceTopology(observation), settings = value === undefined ? {
    version: 1 as const, allocations: [], storageDirectories: [], allowStorageSpill: false, autoIncreaseStorage: false
  } : validateDeviceResourceSettings(value);
  const selected = settings.allocations.filter(row => row.enabled && row.deviceId !== "ram:system");
  if (topology.measurementRequested || !["linux", "windows"].includes(topology.platform.toLowerCase()) ||
      selected.length > 1 || selected.length === 1 && !isMiniVulkanPhysicalId(selected[0]!.deviceId) ||
      settings.allocations.some(row => row.enabled && row.autoIncrease || row.deviceId === "ram:system" && !row.enabled) ||
      settings.allowStorageSpill || settings.autoIncreaseStorage || settings.storageDirectories.length ||
      settings.regionalExecution?.enabled || settings.regionalExecution?.routes.length) return undefined;
  const device = selected.length ? topology.devices.find(row => row.id === selected[0]!.deviceId) : topology.devices
    .filter(row => row.miniVulkanDirect === true && (row.availableBytes ?? 0) >= MIN_VULKAN_BYTES &&
      !settings.allocations.some(preference => !preference.enabled && preference.deviceId === row.id))
    .sort((a, b) => b.availableBytes! - a.availableBytes! || a.id.localeCompare(b.id, "en"))[0];
  if (device?.miniVulkanDirect !== true || device.availableBytes === null ||
      topology.devices.filter(row => row.executionDevice === device.id).length !== 1) return undefined;
  const effective = selected.length ? settings : { ...settings, allocations: [...settings.allocations,
    { deviceId: device.id, enabled: true, mode: "auto" as const, percent: 90, autoIncrease: false }] };
  const budget = planDeviceResources(topology, effective, { modelBytes: 0, fixedRuntimeBytes: 0,
    contextBytesPerToken: 1, requestedContextTokens: 0, systemRamBudgetBytes: ramBudget, diskReserveBytes: 0 })
    .budgets.find(row => row.deviceId === device.id && row.enabled);
  if (!budget) return undefined;
  const declaration = { deviceId: device.id, executionDevice: device.id, memoryGroupId: device.memoryGroupId,
    sharedWithRam: device.unifiedMemory === true, ceilingBytes: Math.min(device.availableBytes, budget.ceilingBytes) };
  return isMiniVulkanProjectionDeclaration(declaration) ? Object.freeze(declaration) : undefined;
}
