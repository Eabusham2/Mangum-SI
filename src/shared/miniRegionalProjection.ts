import { deviceTensorTransportSupported, isMiniVulkanPhysicalId, type ResourceDevice } from "./deviceResources";

/** The existing Mini projection kernels qualify at most eight original regions. */
export const MINI_REGIONAL_PROJECTION_LIMIT = 8;

export interface MiniRegionalProjection {
  readonly deviceId: string;
  readonly regionIds: readonly string[];
}

/** Placement intent only, never a runtime availability or arithmetic receipt. */
export function isMiniRegionalProjectionDeviceId(value: unknown): value is string {
  return typeof value === "string" && (value === "mps:0" || isMiniVulkanPhysicalId(value) ||
    /^cuda:(?:GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]|[a-f0-9]{16}|[a-f0-9]{32})$/i.test(value) ||
    /^(npu|tpu|lpu|xpu):[A-Za-z0-9][A-Za-z0-9:._-]{0,220}$/.test(value) ||
    /^graphnpu:(intel|amd|qualcomm):(?:0|[1-9][0-9]*)$/.test(value));
}

export function observedMiniRegionalProjectionDevice(row: ResourceDevice): boolean {
  if (!isMiniRegionalProjectionDeviceId(row.id)) return false;
  if (row.id === "mps:0") return row.kind === "gpu" && row.backend === "mps" &&
    (Boolean(row.nativeMiniMetal) || deviceTensorTransportSupported(row));
  if (!(Number(row.availableBytes) > 0)) return false;
  if (row.backend === "vulkan") return row.miniVulkanDirect === true && row.id === row.executionDevice;
  if (row.backend === "cuda" && row.miniCudaDirect) return row.id.startsWith("cuda:") && /^cuda:\d+$/.test(row.executionDevice ?? "");
  if (row.backend === "cuda" && row.allocatorLimitSupported !== true) return false;
  if (row.projectionOnly) return row.kind === "npu" && row.backend === "npu" && row.id.startsWith("graphnpu:") &&
    row.id === row.executionDevice && row.memoryGroupId === "ram:system" && row.unifiedMemory === true;
  return row.id.startsWith(`${row.backend}:`) && deviceTensorTransportSupported(row);
}

export function miniProjectionRegionIndex(region: unknown): number {
  const value = typeof region === "string" ? /^mini-region-([0-7])$/.exec(region)?.[1] : undefined;
  return value === undefined ? -1 : Number(value);
}
