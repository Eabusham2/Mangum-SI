import { execFile } from "node:child_process";
import { lstat, realpath } from "node:fs/promises";
import { freemem } from "node:os";
import { isAbsolute } from "node:path";
import { promisify } from "node:util";
import type { EngineRequestContext, EngineSupervisor } from "./engineSupervisor";
import type { DeviceResourceSettings, DeviceResourceTopology } from "../shared/deviceResources";
import { defaultDeviceAllocationEnabled, deviceTensorTransportSupported } from "../shared/deviceResources";
import type { CachedSystemDeviceTelemetry } from "../shared/systemStats";
import { validateDeviceResourceTopology } from "./deviceResourcePlan";
import type { SpillPoolAuthority, SpillPoolSelection } from "./spillPoolAuthority";

const execute = promisify(execFile);

export interface DeviceTopologyRequest {
  measure?: boolean;
  storageDirectories?: string[];
}

interface DeviceResourceServiceDependencies {
  platform?: NodeJS.Platform;
  containerIdentity?: (directory: string) => Promise<string | undefined>;
  spillAuthority?: SpillPoolAuthority;
}

async function darwinContainerIdentity(directory: string): Promise<string | undefined> {
  const { stdout } = await execute("/usr/sbin/diskutil", ["info", "-plist", directory], { timeout: 5000, maxBuffer: 1024 * 1024 });
  const match = /<key>APFSContainerReference<\/key>\s*<string>(disk[0-9]+)<\/string>/.exec(stdout);
  if (match) return `apfs:${match[1]}`;
  const type = /<key>(?:FilesystemType|FilesystemName)<\/key>\s*<string>([^<]*)<\/string>/.exec(stdout)?.[1];
  if (!type || /apfs/i.test(type)) throw new Error("Storage container identity is unavailable.");
  return undefined; // A confirmed non-APFS filesystem retains its volume identity.
}

function samePhysicalInterface(previous: DeviceResourceTopology, current: DeviceResourceTopology, id: string): boolean {
  const old = previous.devices.find(device => device.id === id), fresh = current.devices.find(device => device.id === id);
  // Mutable free/allocated bytes are deliberately excluded. Stable physical
  // identity may keep a prior rate while a verified interface/group change may not.
  return Boolean(old && fresh && old.kind === fresh.kind && old.backend === fresh.backend
    && old.memoryGroupId === fresh.memoryGroupId && old.unifiedMemory === fresh.unifiedMemory
    && old.executionDevice === fresh.executionDevice && old.filesystemDeviceId === fresh.filesystemDeviceId
    && old.totalBytes === fresh.totalBytes);
}

/** Main-owned OS/worker observations. Renderer requests never supply capacity figures. */
export class DeviceResourceService {
  private readonly snapshots = new Map<string, DeviceResourceTopology>();
  private readonly pending = new Map<string, Promise<DeviceResourceTopology>>();
  private readonly autoCalibrations = new Map<string, Promise<DeviceResourceTopology>>();
  private readonly calibrated = new Set<string>();
  constructor(private readonly engine: Pick<EngineSupervisor, "request"> & Partial<Pick<EngineSupervisor, "requestLoadedRegionalExecution">>, private readonly defaultPoolDirectory: string,
    private readonly dependencies: DeviceResourceServiceDependencies = {}) {}

  async selectedSpillDirectories(paths: string[], brainId?: string, assertCurrent?: () => Promise<void>): Promise<SpillPoolSelection> {
    if (!this.dependencies.spillAuthority) throw new Error("Local spill-root authorization is unavailable.");
    const topology = await this.topology({ storageDirectories: paths, measure: true });
    return this.dependencies.spillAuthority.selected(paths, topology, brainId, assertCurrent);
  }

  claimSpillSelection(selectionId: string, brainId: string, paths: readonly string[]): void {
    if (!this.dependencies.spillAuthority) throw new Error("Local spill-root authorization is unavailable.");
    this.dependencies.spillAuthority.claim(selectionId, brainId, paths);
  }

  async spillCapacity(settings: DeviceResourceSettings, topology: DeviceResourceTopology, context: { brainId?: string; selectionId?: string }) {
    if (!this.dependencies.spillAuthority) throw new Error("Local spill-root authorization is unavailable.");
    return this.dependencies.spillAuthority.planningSnapshot(settings, topology, {
      ...context, primaryDirectory: await realpath(this.defaultPoolDirectory)
    });
  }

  async topology(request: DeviceTopologyRequest = {}): Promise<DeviceResourceTopology> {
    return this.collectTopology(request);
  }

  /** Auto calibrates selected heterogeneous pools once; discovery stays allocation-free.
   * Measurements are migration-cost evidence, never capacity or neural-speed grants. */
  async topologyForAuto(settings: DeviceResourceSettings): Promise<DeviceResourceTopology> {
    const request = { storageDirectories: settings.storageDirectories };
    const observed = await this.collectTopology(request);
    const selected = observed.devices.filter(device => {
      const choice = settings.allocations.find(entry => entry.deviceId === device.id);
      const enabled = choice?.enabled ?? defaultDeviceAllocationEnabled(device);
      if (!enabled) return false;
      if (device.kind === "storage") return settings.allowStorageSpill && !device.readOnly
        && settings.storageDirectories.includes(device.poolDirectory ?? "");
      return device.kind === "ram" || device.nativeComputeSupported || deviceTensorTransportSupported(device);
    });
    if (selected.length < 2) return observed;
    const signature = JSON.stringify([settings.storageDirectories, selected.map(device => [device.id, device.kind, device.backend,
      device.executionDevice, device.memoryGroupId, device.totalBytes, device.filesystemDeviceId]).sort((a, b) => String(a[0]).localeCompare(String(b[0])))]);
    const pending = this.autoCalibrations.get(signature);
    if (pending) return structuredClone(await pending);
    // An explicit Measure can fill the same cache. Missing evidence never turns
    // into a repeated benchmark on every slider edit or an invented fast tier.
    if (this.calibrated.has(signature) || selected.every(device => device.measurement
      && (device.kind !== "storage" || device.readMeasurement)) && selected.every(device => device.kind === "storage" || device.kind === "ram"
        || observed.links.some(link => link.from === "ram:system" && link.to === device.id && link.measurement)
        && observed.links.some(link => link.to === "ram:system" && link.from === device.id && link.measurement))) return observed;
    const operation = this.collectTopology({ ...request, measure: true }, undefined, "auto-tiering", 512 * 1024, selected.map(device => device.id))
      .catch(() => ({ ...observed, warnings: [...observed.warnings,
        "Automatic tier calibration was unavailable. Existing limits and conservative placement remain in effect; Measure transfer rates retries it."] }));
    this.autoCalibrations.set(signature, operation);
    try { return structuredClone(await operation); }
    finally { this.calibrated.add(signature); this.autoCalibrations.delete(signature); }
  }

  /** Exact existing pool-owner cache only. Never discover, refresh or start a worker. */
  cachedTopologyForDirectory(directory: string): CachedSystemDeviceTelemetry | undefined {
    if (!isAbsolute(directory) || directory.includes("\0")) return undefined;
    let latest: DeviceResourceTopology | undefined;
    for (const [key, snapshot] of this.snapshots) {
      const directories = JSON.parse(key) as string[];
      if (directories[0] !== directory) continue;
      if (!latest || Date.parse(snapshot.measuredAt) > Date.parse(latest.measuredAt)) latest = snapshot;
    }
    if (!latest) return undefined;
    return { measuredAt: latest.measuredAt, devices: latest.devices.flatMap(device => device.kind === "storage" ? [] : [{
      id: device.id, label: device.label, kind: device.kind, backend: device.backend, memoryGroupId: device.memoryGroupId,
      totalBytes: device.totalBytes, availableBytes: device.availableBytes, allocatedBytes: device.allocatedBytes,
      reservedBytes: device.reservedBytes, unifiedMemory: device.unifiedMemory
    }]) };
  }

  /** Same loaded pipe and serial guard, not the general worker-starting discovery path. */
  async topologyForLoadedOwner(brainId: string, storagePath: string, signal: AbortSignal, context: EngineRequestContext,
    request: DeviceTopologyRequest = {}): Promise<DeviceResourceTopology> {
    if (!this.engine.requestLoadedRegionalExecution || context.brainId !== brainId) throw new Error("Loaded regional topology observation is unavailable.");
    return this.collectTopology(request, (params, timeout) => this.engine.requestLoadedRegionalExecution!("hardware_topology",
      { ...params, brainId, storagePath }, timeout, signal, context), `${brainId}:${context.requestId}`);
  }

  private async collectTopology(request: DeviceTopologyRequest,
    loadedDispatch?: (params: Record<string, unknown>, timeout: number) => Promise<unknown>, ownerKey = "ordinary",
    maximumProbeBytes = 32 * 1024 * 1024, probeDeviceIds?: string[]): Promise<DeviceResourceTopology> {
    if (!request || typeof request !== "object" || Array.isArray(request)
      || Object.keys(request).some((key) => !["measure", "storageDirectories"].includes(key))) throw new Error("Invalid device topology request.");
    if (request.measure !== undefined && typeof request.measure !== "boolean") throw new Error("Device measurement must be an explicit switch.");
    if (request.storageDirectories !== undefined && !Array.isArray(request.storageDirectories)) throw new Error("Selected storage directories must be a list.");
    const directories: string[] = [];
    for (const path of [this.defaultPoolDirectory, ...(request.storageDirectories ?? [])]) {
      if (typeof path !== "string" || !isAbsolute(path) || path.includes("\0")) throw new Error("Choose an absolute storage-pool directory.");
      const info = await lstat(path);
      if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("A selected storage pool must be an existing real directory.");
      const resolved = await realpath(path);
      if (!directories.includes(resolved)) directories.push(resolved);
    }
    const key = JSON.stringify(directories);
    // An explicit measurement must never attach to an in-flight discovery
    // that promised no probes. Equal measurement requests still coalesce.
    const probeKey = request.measure === true ? JSON.stringify([maximumProbeBytes,
      probeDeviceIds ? [...probeDeviceIds].sort() : null]) : "";
    const pendingKey = `${ownerKey}:${request.measure === true ? "measure" : "discover"}:${key}:${probeKey}`;
    const existing = this.pending.get(pendingKey);
    if (existing) return structuredClone(await existing);
    const operation = (async () => {
      const params = {
        measure: request.measure === true, storageDirectories: directories,
        probeBudgetBytes: Math.max(0, Math.min(maximumProbeBytes, Math.floor(freemem() / 16))),
        ...(probeDeviceIds ? { probeDeviceIds } : {})
      };
      const raw = loadedDispatch ? await loadedDispatch(params, request.measure ? 120_000 : 30_000)
        : await this.engine.request<unknown>("hardware_topology", params, request.measure ? 120_000 : 30_000, undefined, "background");
      const profile = validateDeviceResourceTopology(raw);
      // APFS volumes may share one physical container and the same free bytes.
      // st_dev identifies volumes, so ask the OS for their container identity.
      if ((this.dependencies.platform ?? process.platform) === "darwin") {
        let unverifiedStorage = false;
        for (const device of profile.devices) {
          if (device.kind !== "storage" || !device.poolDirectory) continue;
          try {
            const group = await (this.dependencies.containerIdentity ?? darwinContainerIdentity)(device.poolDirectory);
            if (group) device.memoryGroupId = group;
          } catch {
            unverifiedStorage = true;
            profile.warnings.push(`Shared-container identity could not be verified for ${device.label}; storage capacity is conservatively counted once.`);
          }
        }
        // A volume with unknown identity could share space with any known
        // container. Group all selected volumes in that case, not only the
        // failed paths, so an API failure cannot inflate available storage.
        if (unverifiedStorage) for (const device of profile.devices) {
          if (device.kind === "storage") device.memoryGroupId = "darwin:storage-unverified";
        }
      }
      // Authority reconciliation can yield while an explicit measurement finishes.
      // Merge against the latest cache only after it, so an older discovery does
      // not erase the calibration and then suppress Auto's next attempt.
      await this.dependencies.spillAuthority?.observeVolumes(profile);
      const previous = this.snapshots.get(key);
      if (previous) {
        // Auto probes only its selected interfaces. Preserve a different
        // already-calibrated tier, but never conceal failure on a tier this
        // request actually tried to measure. Explicit Measure still refreshes all.
        const probed = request.measure && probeDeviceIds ? new Set(probeDeviceIds) : undefined;
        const hostIds = new Set(profile.devices.filter(device => device.kind === "ram").map(device => device.id));
        for (const device of profile.devices) {
          if (request.measure && (!probed || probed.has(device.id))) continue;
          const old = previous.devices.find((entry) => entry.id === device.id && entry.memoryGroupId === device.memoryGroupId);
          if (!device.measurement && old?.measurement && samePhysicalInterface(previous, profile, device.id)) device.measurement = old.measurement;
          if (!device.readMeasurement && old?.readMeasurement && samePhysicalInterface(previous, profile, device.id)) device.readMeasurement = old.readMeasurement;
        }
        for (const link of profile.links) {
          if (request.measure && (!probed || probed.has(link.from) && probed.has(link.to)
            && (hostIds.has(link.from) || hostIds.has(link.to)))) continue;
          const old = previous.links.find((entry) => entry.from === link.from && entry.to === link.to);
          if (!link.measurement && old?.measurement && old.peerAccess === link.peerAccess
            && old.unavailableReason === link.unavailableReason
            && samePhysicalInterface(previous, profile, link.from)
            && samePhysicalInterface(previous, profile, link.to)) link.measurement = old.measurement;
        }
      }
      const validated = validateDeviceResourceTopology(profile);
      this.snapshots.set(key, validated);
      return validated;
    })();
    this.pending.set(pendingKey, operation);
    try { return structuredClone(await operation); }
    finally { if (this.pending.get(pendingKey) === operation) this.pending.delete(pendingKey); }
  }
}
