import { deviceTensorTransportSupported, type DeviceResourceSettings, type DeviceResourceTopology } from "../shared/deviceResources";
import { planDeviceResources, validateDeviceResourceSettings, validateDeviceResourceTopology } from "./deviceResourcePlan";
import type { RuntimeDeviceDeclaration } from "./sharedResourceRegistry";

const DEVICE = /^(npu|tpu|lpu|xpu):[A-Za-z0-9][A-Za-z0-9:._-]{0,220}$/;
const EXECUTION = /^(npu|tpu|lpu|xpu):(?:0|[1-9][0-9]*)$/;
const GRAPH = /^graphnpu:(intel|amd|qualcomm):(?:0|[1-9][0-9]*)$/;
const ROCM_ID = /^cuda:(?:GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]|[a-f0-9]{16}|[a-f0-9]{32})$/i;
const ROCM_EXECUTION = /^cuda:(?:0|[1-9][0-9]*)$/;
const MIN_GRAPH_BYTES = 66 * 1024 * 1024;
const MIN_TRANSPORT_BYTES = 2 * 1024 * 1024;

export function isMiniRocmProjectionDevice(value: unknown): value is string {
  return typeof value === "string" && ROCM_ID.test(value);
}

export function isMiniOptionalProjectionDevice(value: unknown): value is string {
  return typeof value === "string" && (DEVICE.test(value) || GRAPH.test(value));
}

export function isMiniOptionalProjectionDeclaration(value: Readonly<RuntimeDeviceDeclaration>): boolean {
  if (GRAPH.test(value.deviceId)) return value.executionDevice === value.deviceId && value.sharedWithRam === true &&
    value.memoryGroupId === "ram:system" && Number.isSafeInteger(value.ceilingBytes) && value.ceilingBytes >= MIN_GRAPH_BYTES;
  if (isMiniRocmProjectionDevice(value.deviceId)) return ROCM_EXECUTION.test(value.executionDevice) &&
    value.memoryGroupId === (value.sharedWithRam ? "ram:system" : value.deviceId) &&
    Number.isSafeInteger(value.ceilingBytes) && value.ceilingBytes >= MIN_TRANSPORT_BYTES;
  const device = DEVICE.exec(value.deviceId), execution = EXECUTION.exec(value.executionDevice);
  return !!device && !!execution && device[1] === execution[1] &&
    (value.sharedWithRam ? value.memoryGroupId === "ram:system" : value.memoryGroupId === value.deviceId ||
      value.memoryGroupId === `${device[1]}:physical-unverified`) &&
    Number.isSafeInteger(value.ceilingBytes) && value.ceilingBytes >= MIN_TRANSPORT_BYTES;
}

/** A selected registered SDK's measured transport, not a native math receipt. */
export function planMiniOptionalProjection(observation: DeviceResourceTopology, settings: DeviceResourceSettings | undefined,
  ramBudget: number): Readonly<RuntimeDeviceDeclaration> | undefined {
  if (!Number.isSafeInteger(ramBudget) || ramBudget < 1) return undefined;
  const topology = validateDeviceResourceTopology(observation), current = settings === undefined ? {
    version: 1 as const, allocations: [], allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: []
  } : validateDeviceResourceSettings(settings);
  const selected = current.allocations.filter(row => row.enabled && row.deviceId !== "ram:system");
  if (topology.neuralModelConstructed !== false || topology.measurementRequested ||
      selected.length > 1 || selected.length === 1 && !isMiniOptionalProjectionDevice(selected[0]!.deviceId) &&
        !isMiniRocmProjectionDevice(selected[0]!.deviceId) ||
      current.allocations.some(row => row.enabled && row.autoIncrease || row.deviceId === "ram:system" && !row.enabled) ||
      current.allowStorageSpill || current.autoIncreaseStorage || current.storageDirectories.length ||
      current.regionalExecution?.enabled || current.regionalExecution?.routes.length) return undefined;
  const candidates = topology.devices.filter(row => selected.length ? row.id === selected[0]!.deviceId :
    (isMiniOptionalProjectionDevice(row.id) || row.miniRocmProjection === true && isMiniRocmProjectionDevice(row.id)) &&
    !current.allocations.some(item => item.deviceId === row.id && !item.enabled))
    .sort((a, b) => (b.availableBytes ?? 0) - (a.availableBytes ?? 0) || a.id.localeCompare(b.id, "en"));
  for (const device of candidates) {
    const graph = device.projectionOnly === true && device.id === device.executionDevice && GRAPH.test(device.id);
    if (!device.executionDevice || (!graph && !deviceTensorTransportSupported(device)) ||
        !Number.isSafeInteger(device.availableBytes) || device.availableBytes! < 1 ||
        // The existing HIP projection worker uses Torch's CUDA allocator API.
        isMiniRocmProjectionDevice(device.id) && (device.miniRocmProjection !== true || device.backend !== "cuda" ||
          device.allocatorLimitSupported !== true ||
          !["linux", "windows"].includes(topology.platform.toLowerCase())) ||
        topology.devices.filter(row => row.executionDevice === device.executionDevice).length !== 1) continue;
    // Graph projections aren't ordinary device allocations. Borrow only a
    // measured, RAM-capped trial workspace; never change the saved RCC.
    const effective = graph && !selected.length ? { ...current, allocations: [...current.allocations,
      { deviceId: device.id, enabled: true, mode: "auto" as const, percent: 90, autoIncrease: false }] } : current;
    const budget = planDeviceResources(topology, effective, { modelBytes: 0, fixedRuntimeBytes: 0,
      contextBytesPerToken: 1, requestedContextTokens: 0, systemRamBudgetBytes: ramBudget, diskReserveBytes: 0 })
      .budgets.find(row => row.deviceId === device.id && row.enabled);
    if (!budget) continue;
    const declaration = { deviceId: device.id, executionDevice: device.executionDevice, memoryGroupId: device.memoryGroupId,
      sharedWithRam: device.unifiedMemory === true, ceilingBytes: Math.min(device.availableBytes!, budget.ceilingBytes,
        device.unifiedMemory === true ? ramBudget : Number.MAX_SAFE_INTEGER) };
    if (isMiniOptionalProjectionDeclaration(declaration)) return Object.freeze(declaration);
  }
  return undefined;
}
