import { planDeviceResources, validateDeviceResourceSettings, validateDeviceResourceTopology } from "./deviceResourcePlan";
import type { RuntimeDeviceDeclaration } from "./sharedResourceRegistry";
import type { DeviceResourceSettings, DeviceResourceTopology } from "../shared/deviceResources";

const METAL_WARMUP_BYTES = 64 * 1024 * 1024;

export function isNativeIntelMiniMetalId(id: string): boolean {
  return /^mps:mini-(?!0{16}$)[0-9a-f]{16}$/.test(id);
}

/** The Intel bridge has its own process-driver reading and physical binding.
 * The generic Metal preference remains portable across Mac hardware. */
export function planNativeIntelMiniMetalChatDevice(settings: DeviceResourceSettings, topology: DeviceResourceTopology,
  ramBudget: number, availableSafeRamBytes: number): Readonly<RuntimeDeviceDeclaration> | undefined {
  if (topology.platform.toLowerCase() !== "darwin" || !["x86_64", "x64", "amd64"].includes(topology.architecture.toLowerCase()) ||
      topology.measurementRequested ||
      !Number.isSafeInteger(ramBudget) || ramBudget <= METAL_WARMUP_BYTES ||
      !Number.isSafeInteger(availableSafeRamBytes) || availableSafeRamBytes <= METAL_WARMUP_BYTES ||
      settings.allowStorageSpill || settings.storageDirectories.length || settings.autoIncreaseStorage ||
      settings.regionalExecution?.enabled || settings.regionalExecution?.routes.length ||
      settings.allocations.some(row => row.enabled && (row.autoIncrease || !["ram:system", "mps:0"].includes(row.deviceId)))) return undefined;
  const option = settings.allocations.find(row => row.deviceId === "mps:0");
  if (option?.enabled === false || settings.allocations.some(row => row.deviceId === "ram:system" && !row.enabled)) return undefined;
  const device = topology.devices.find(row => row.id === "mps:0" && row.kind === "gpu" && row.backend === "mps" &&
    (row.executionDevice === "mps" || row.executionDevice === undefined && row.tensorStorageSupported === false) && !row.projectionOnly);
  const native = device?.nativeMiniMetal;
  if (!native || typeof native.id !== "string" || !isNativeIntelMiniMetalId(native.id) ||
      typeof native.unifiedMemory !== "boolean" || !Number.isSafeInteger(native.allocatedBytes) || native.allocatedBytes < 0 ||
      !Number.isSafeInteger(native.recommendedLimitBytes) || native.recommendedLimitBytes <= native.allocatedBytes) return undefined;
  const physical = native.recommendedLimitBytes - METAL_WARMUP_BYTES;
  const permitted = option?.mode === "manual" ? Math.floor(physical * option.percent / 100) : physical;
  const ceilingBytes = Math.min(permitted, native.recommendedLimitBytes - native.allocatedBytes,
    native.unifiedMemory ? Math.min(ramBudget, availableSafeRamBytes) : Number.MAX_SAFE_INTEGER);
  if (ceilingBytes <= METAL_WARMUP_BYTES) return undefined;
  return Object.freeze({ deviceId: native.id, executionDevice: "mps",
    memoryGroupId: native.unifiedMemory ? "ram:system" : "mps:0", sharedWithRam: native.unifiedMemory, ceilingBytes });
}

/** One existing explicitly enabled Metal allocation is optional projection
 * policy, never additional capacity for the saved Mini CPU geometry. */
export function splitMiniMetalChatSettings(value: DeviceResourceSettings | undefined): {
  cpu?: DeviceResourceSettings; metal?: DeviceResourceSettings;
} {
  if (value === undefined) return {};
  const settings = validateDeviceResourceSettings(value);
  const selected = settings.allocations.filter(row => row.enabled && row.deviceId !== "ram:system");
  if (!selected.length) return { cpu: settings };
  if (selected.length !== 1 || selected[0]!.deviceId !== "mps:0") {
    throw new Error("Connected Mini supports CPU placement with only the existing optional Apple Metal projection allocation.");
  }
  if (selected[0]!.autoIncrease) throw new Error("Connected Mini Metal cannot automatically increase its allocation.");
  return { cpu: { ...settings, allocations: settings.allocations.filter(row => row.deviceId !== "mps:0") }, metal: settings };
}

/** Measured allocator ceiling only. It does not attest native numerical
 * support, authorize computation, or buy a second pool of unified memory. */
export function planMiniMetalChatDevice(settings: DeviceResourceSettings, observation: DeviceResourceTopology,
  ramBudget: number): Readonly<RuntimeDeviceDeclaration> | undefined {
  const { metal } = splitMiniMetalChatSettings(settings);
  if (!metal || metal.allowStorageSpill || metal.storageDirectories.length || metal.autoIncreaseStorage ||
      metal.regionalExecution?.enabled || metal.regionalExecution?.routes.length ||
      metal.allocations.some(row => row.deviceId === "ram:system" && (!row.enabled || row.autoIncrease)) ||
      !Number.isSafeInteger(ramBudget) || ramBudget < 1) return undefined;
  const topology = validateDeviceResourceTopology(observation), device = topology.devices.find(row => row.id === "mps:0");
  if (Math.abs(Date.now() - Date.parse(topology.measuredAt)) > 5000) return undefined;
  if (["x86_64", "x64", "amd64"].includes(topology.architecture.toLowerCase())) {
    return planNativeIntelMiniMetalChatDevice(metal, topology, ramBudget, ramBudget);
  }
  if (topology.platform !== "Darwin" ||
      !["arm64", "aarch64"].includes(topology.architecture) || !device ||
      device.kind !== "gpu" || device.backend !== "mps" || device.executionDevice !== "mps" || device.memoryGroupId !== "ram:system" ||
      device.unifiedMemory !== true || device.projectionOnly || device.tensorStorageSupported !== true || device.allocatorLimitSupported !== true ||
      [device.recommendedLimitBytes, device.availableBytes, device.allocatedBytes, device.reservedBytes].some(n => !Number.isSafeInteger(n) || Number(n) < 0) ||
      !device.recommendedLimitBytes || !device.availableBytes || Number(device.reservedBytes) < Number(device.allocatedBytes)) return undefined;

  // The primary CPU work and geometry already cleared their own RCC. Reuse
  // the stock selected-device budget formula, not its model-placement fit.
  const budget = planDeviceResources(topology, metal, { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1,
    requestedContextTokens: 0, systemRamBudgetBytes: ramBudget, diskReserveBytes: 0 })
    .budgets.find(row => row.deviceId === device.id && row.enabled);
  if (!budget || budget.ceilingBytes <= Number(device.reservedBytes)) return undefined;
  return Object.freeze({ deviceId: "mps:0", executionDevice: "mps", memoryGroupId: "ram:system", sharedWithRam: true,
    ceilingBytes: Math.min(budget.ceilingBytes, ramBudget, device.recommendedLimitBytes) });
}
