import type {
  DeviceResourceBudget, DeviceResourceTopology, ResourceDevice, ResourceRateMeasurement
} from "./deviceResources";

export type MemoryTierCostBasis = "measured-memory-round-trip" | "measured-file-round-trip"
  | "durable-write-only-proxy" | "unmeasured";

export interface MemoryTierTransferCost {
  from: string;
  to: string;
  bytesPerSecond: number | null;
}

export interface MemoryTierCost {
  deviceId: string;
  memoryGroupId: string;
  kind: ResourceDevice["kind"];
  ceilingBytes: number;
  basis: MemoryTierCostBasis;
  /** Cost of one local page copy plus its actual outward and return path. */
  secondsPerByte: number | null;
  effectiveBytesPerSecond: number | null;
  localBytesPerSecond: number | null;
  fileReadBytesPerSecond: number | null;
  transferLegs: MemoryTierTransferCost[];
}

export interface MemoryTierProfile {
  computeDeviceId: string;
  placementOrder: string[];
  tiers: MemoryTierCost[];
}

export interface MemoryTieringPlan extends MemoryTierProfile {
  format: "omni-measured-memory-tiering";
  version: 1;
  /** Primitive copy/I/O measurements, not a neural-throughput prediction. */
  policy: "compute-relative-staged-round-trip";
  topologyMeasuredAt: string;
  profiles: MemoryTierProfile[];
  physicalGroups: Array<{ memoryGroupId: string; ceilingBytes: number; deviceIds: string[] }>;
  wholePathPerformanceMeasured: false;
  selectionsChanged: false;
}

function measuredRate(measurement: ResourceRateMeasurement | undefined,
  scope: ResourceRateMeasurement["scope"]): number | null {
  const value = measurement?.bytesPerSecond;
  return measurement?.scope === scope && typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

/** Read + durable write service for one file-backed migration cycle. */
export function storageServiceBytesPerSecond(device: ResourceDevice): number | null {
  if (device.kind !== "storage") return null;
  const write = measuredRate(device.measurement, "durable-file-write");
  if (write === null) return null;
  const read = measuredRate(device.readMeasurement, "file-read");
  return read === null ? write : 1 / (1 / write + 1 / read);
}

/**
 * Mirror the retained pager's actual CPU-staged copies. A measured peer link is
 * not used when the consumer still copies via host RAM. Shared physical memory
 * likewise does not mean the tensor adapter can skip its measured copy.
 */
export function memoryTierCost(topology: DeviceResourceTopology, device: ResourceDevice,
  ceilingBytes: number, computeDeviceId = "ram:system"): MemoryTierCost {
  const devices = new Map(topology.devices.map(entry => [entry.id, entry]));
  const compute = devices.get(computeDeviceId);
  const host = topology.devices.find(entry => entry.id === "ram:system" && entry.kind === "ram")
    ?? topology.devices.find(entry => entry.kind === "ram" && entry.backend === "cpu");
  const filesystem = device.kind === "storage";
  const local = measuredRate(device.measurement, filesystem ? "durable-file-write" : "memory-copy");
  const fileRead = filesystem ? measuredRate(device.readMeasurement, "file-read") : null;
  const transferLegs: MemoryTierTransferCost[] = [];
  const addLeg = (from: string, to: string) => {
    if (from === to) return;
    transferLegs.push({ from, to, bytesPerSecond: measuredRate(topology.links.find(link => link.from === from && link.to === to)?.measurement,
      "device-transfer") });
  };
  const transfer = (from: ResourceDevice, to: ResourceDevice) => {
    if (from.id === to.id) return;
    if (!host) { addLeg(from.id, to.id); return; }
    // File reads/writes terminate in host buffers, not in a graphics peer tier.
    const source = from.kind === "storage" ? host.id : from.id;
    const target = to.kind === "storage" ? host.id : to.id;
    addLeg(source, host.id);
    addLeg(host.id, target);
  };
  if (compute) {
    transfer(device, compute);
    transfer(compute, device);
  }
  const complete = compute !== undefined && local !== null
    && transferLegs.every(leg => leg.bytesPerSecond !== null);
  const basis: MemoryTierCostBasis = !complete ? "unmeasured" : filesystem
    ? fileRead === null ? "durable-write-only-proxy" : "measured-file-round-trip" : "measured-memory-round-trip";
  const secondsPerByte = complete ? 1 / (filesystem ? storageServiceBytesPerSecond(device)! : local!)
    + transferLegs.reduce((sum, leg) => sum + 1 / leg.bytesPerSecond!, 0) : null;
  return { deviceId: device.id, memoryGroupId: device.memoryGroupId, kind: device.kind, ceilingBytes, basis,
    secondsPerByte, effectiveBytesPerSecond: secondsPerByte === null ? null : 1 / secondsPerByte,
    localBytesPerSecond: local, fileReadBytesPerSecond: fileRead, transferLegs };
}

/** Pure ranking only: allocation grants, execution routes and model geometry are unchanged. */
export function planMemoryTiering(topology: DeviceResourceTopology, budgets: DeviceResourceBudget[],
  computeDeviceId = "ram:system"): MemoryTieringPlan {
  const devices = new Map(topology.devices.map(device => [device.id, device]));
  const selected = budgets.filter(budget => budget.enabled && budget.ceilingBytes > 0 && devices.has(budget.deviceId)
    && !devices.get(budget.deviceId)!.projectionOnly);
  const confidence = (tier: MemoryTierCost) => tier.basis === "unmeasured" ? 2 : tier.basis === "durable-write-only-proxy" ? 1 : 0;
  const profile = (computeId: string): MemoryTierProfile => {
    const tiers = selected.map(budget => memoryTierCost(topology, devices.get(budget.deviceId)!, budget.ceilingBytes, computeId))
      .sort((a, b) => confidence(a) - confidence(b)
        || (a.secondsPerByte ?? Infinity) - (b.secondsPerByte ?? Infinity) || a.deviceId.localeCompare(b.deviceId));
    return { computeDeviceId: computeId, placementOrder: tiers.map(tier => tier.deviceId), tiers };
  };
  const computeIds = new Set([computeDeviceId, ...selected.filter(budget => {
    const device = devices.get(budget.deviceId)!;
    return device.kind !== "storage" && device.nativeComputeSupported;
  }).map(budget => budget.deviceId)]);
  const profiles = [...computeIds].map(profile);
  const groups = new Map<string, { memoryGroupId: string; ceilingBytes: number; deviceIds: string[] }>();
  for (const budget of selected) {
    const existing = groups.get(budget.memoryGroupId);
    if (existing) {
      existing.ceilingBytes = Math.max(existing.ceilingBytes, budget.ceilingBytes);
      existing.deviceIds.push(budget.deviceId);
    } else groups.set(budget.memoryGroupId, { memoryGroupId: budget.memoryGroupId, ceilingBytes: budget.ceilingBytes, deviceIds: [budget.deviceId] });
  }
  return { ...profiles[0]!, format: "omni-measured-memory-tiering", version: 1,
    policy: "compute-relative-staged-round-trip", topologyMeasuredAt: topology.measuredAt,
    profiles, physicalGroups: [...groups.values()].map(group => ({ ...group, deviceIds: group.deviceIds.sort() })),
    wholePathPerformanceMeasured: false, selectionsChanged: false };
}
