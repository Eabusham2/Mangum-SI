import { mkdtemp, mkdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DeviceResourceService } from "../src/main/deviceResourceService";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import type { DeviceResourceSettings, DeviceResourceTopology } from "../src/shared/deviceResources";
import type { SpillPoolAuthority } from "../src/main/spillPoolAuthority";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function directory() { const root = await mkdtemp(join(tmpdir(), "omni-device-service-")); roots.push(root); return root; }
function topology(directories: string[], measured = false): DeviceResourceTopology {
  return { format: "omni-device-resource-topology", version: 1, measuredAt: "2026-10-06T00:00:00Z", platform: "fixture", architecture: "fixture",
    devices: directories.map((path, index) => ({ id: `storage:${index}`, label: path, kind: "storage", backend: "filesystem", memoryGroupId: `volume:${index}`,
      totalBytes: 500 * 1024 ** 3, availableBytes: 100 * 1024 ** 3, allocatedBytes: null, reservedBytes: null, unifiedMemory: false,
      nativeComputeSupported: false, poolDirectory: path, ...(measured ? { measurement: { bytesPerSecond: 1000, sampleBytes: 4096, runs: 3,
        medianNanoseconds: 4096000000, measuredAt: "2026-10-06T00:00:00Z", scope: "durable-file-write" as const } } : {}) })),
    links: [], measurementRequested: measured, neuralModelConstructed: false, warnings: [] };
}

describe("main-owned device discovery", () => {
  it("does not satisfy an explicit measurement with an in-flight unmeasured discovery", async () => {
    const root = await directory();
    const pending: Array<{ measured: boolean; resolve: (value: DeviceResourceTopology) => void }> = [];
    const request = vi.fn((_method: string, args: { measure: boolean }) => new Promise<DeviceResourceTopology>((resolve) => pending.push({ measured: args.measure, resolve })));
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "linux" });
    const discovered = service.topology();
    await vi.waitFor(() => expect(pending.length).toBe(1));
    const measured = service.topology({ measure: true });
    const duplicate = service.topology({ measure: true });
    await vi.waitFor(() => expect(pending.length).toBe(2));
    expect(pending.map((entry) => entry.measured)).toEqual([false, true]);
    pending[0]!.resolve(topology([root])); pending[1]!.resolve(topology([root], true));
    expect((await discovered).measurementRequested).toBe(false);
    expect((await measured).measurementRequested).toBe(true);
    expect((await duplicate).measurementRequested).toBe(true);
    expect(request).toHaveBeenCalledTimes(2);
  });

  it("counts APFS containers once and fails conservatively if any selected identity is unknown", async () => {
    const root = await directory(); const other = join(root, "other"); await mkdir(other);
    const request = vi.fn(async () => topology([root, other]));
    const containerIdentity = vi.fn(async () => "apfs:disk3");
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "darwin", containerIdentity });
    const known = await service.topology({ storageDirectories: [other] });
    expect(new Set(known.devices.map((device) => device.memoryGroupId))).toEqual(new Set(["apfs:disk3"]));
    containerIdentity.mockImplementation(async (path?: string) => { if (path === other) throw new Error("fixture failure"); return "apfs:disk3"; });
    const unknown = await service.topology({ storageDirectories: [other] });
    expect(new Set(unknown.devices.map((device) => device.memoryGroupId))).toEqual(new Set(["darwin:storage-unverified"]));
    expect(unknown.warnings.join(" ")).toMatch(/conservatively counted once/);
  });

  it("refreshes capacity while preserving a measured rate, returning independent copies", async () => {
    const root = await directory();
    let calls = 0;
    const request = vi.fn(async () => { const value = topology([root], calls++ === 0); value.devices[0]!.availableBytes = 1234 + calls; return value; });
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "linux" });
    const initial = await service.topology({ measure: true }); initial.devices[0]!.measurement!.bytesPerSecond = 999;
    const current = await service.topology();
    expect(current.devices[0]!.availableBytes).toBe(1236);
    expect(current.devices[0]!.measurement?.bytesPerSecond).toBe(1000);
    expect(current.measurementRequested).toBe(false);
  });

  it("rejects renderer supplied capacities, malformed requests and relative paths", async () => {
    const root = await directory(); const request = vi.fn();
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root);
    await expect(service.topology({ capacityBytes: 123 } as never)).rejects.toThrow(/Invalid/);
    await expect(service.topology(null as never)).rejects.toThrow(/Invalid/);
    await expect(service.topology({ storageDirectories: ["relative"] })).rejects.toThrow(/absolute/);
    expect(request).not.toHaveBeenCalled();
  });

  it("automatically calibrates selected tiers once with small samples and keeps fresh capacities", async () => {
    const root = await directory(), other = join(root, "other"); await mkdir(other);
    let reads = 0;
    const request = vi.fn(async (_method: string, args: { measure: boolean; probeBudgetBytes: number }) => {
      const result = topology([root, other], args.measure);
      result.devices[0]!.availableBytes = ++reads;
      if (args.measure) for (const device of result.devices) device.readMeasurement = { ...device.measurement!, scope: "file-read" };
      return result;
    });
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "linux" });
    const settings: DeviceResourceSettings = { version: 1, allocations: [], storageDirectories: [root, other], allowStorageSpill: true, autoIncreaseStorage: false };
    const before = structuredClone(settings);
    const [first, joined] = await Promise.all([service.topologyForAuto(settings), service.topologyForAuto(settings)]);
    expect(first.measurementRequested).toBe(true);
    expect(joined).toEqual(first);
    const probes = request.mock.calls.filter(([, args]) => args.measure);
    expect(probes).toHaveLength(1);
    expect(probes[0]![1].probeBudgetBytes).toBeLessThanOrEqual(512 * 1024);
    expect(probes[0]![1]).toMatchObject({ probeDeviceIds: ["storage:0", "storage:1"] });
    const fresh = await service.topologyForAuto(settings);
    expect(fresh.devices[0]!.availableBytes).toBeGreaterThan(first.devices[0]!.availableBytes!);
    expect(fresh.devices[0]!.readMeasurement?.scope).toBe("file-read");
    expect(request.mock.calls.filter(([, args]) => args.measure)).toHaveLength(1);
    expect(settings).toEqual(before);
  });

  it("does not auto-probe a disabled spill tier or invent speed after a failed calibration", async () => {
    const root = await directory(), other = join(root, "other"); await mkdir(other);
    const request = vi.fn(async (_method: string, args: { measure: boolean }) => {
      if (args.measure) throw new Error("temporarily busy");
      return topology([root, other]);
    });
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "linux" });
    const settings: DeviceResourceSettings = { version: 1, allocations: [], storageDirectories: [root, other], allowStorageSpill: false, autoIncreaseStorage: false };
    await service.topologyForAuto(settings);
    expect(request.mock.calls.every(([, args]) => !args.measure)).toBe(true);
    const enabled = { ...settings, allowStorageSpill: true };
    const fallback = await service.topologyForAuto(enabled);
    expect(fallback.devices.every(device => !device.measurement)).toBe(true);
    expect(fallback.warnings.join(" ")).toMatch(/calibration was unavailable/);
    await service.topologyForAuto(enabled);
    expect(request.mock.calls.filter(([, args]) => args.measure)).toHaveLength(1);
    await expect(service.topology({ measure: true })).rejects.toThrow("temporarily busy");
    expect(request.mock.calls.filter(([, args]) => args.measure)).toHaveLength(2);
  });

  it("preserves a completed calibration when an older discovery finishes authority reconciliation later", async () => {
    const root = await directory();
    let release!: () => void;
    const held = new Promise<void>(resolve => { release = resolve; });
    let first = true;
    const observeVolumes = vi.fn(async () => { if (first) { first = false; await held; } });
    const request = vi.fn(async (_method: string, args: { measure: boolean }) => topology([root], args.measure));
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root,
      { platform: "linux", spillAuthority: { observeVolumes } as unknown as SpillPoolAuthority });
    const oldDiscovery = service.topology();
    await vi.waitFor(() => expect(observeVolumes).toHaveBeenCalledTimes(1));
    await service.topology({ measure: true });
    release();
    expect((await oldDiscovery).devices[0]!.measurement?.bytesPerSecond).toBe(1000);
    expect((await service.topology()).devices[0]!.measurement?.bytesPerSecond).toBe(1000);
  });

  it("does not coalesce different enabled-tier measurements and leave a new tier permanently unmeasured", async () => {
    const root = await directory(), a = join(root, "a"), b = join(root, "b");
    await Promise.all([mkdir(a), mkdir(b)]);
    const directories = [root, a, b];
    const held: Array<() => void> = [];
    const request = vi.fn(async (_method: string, args: { measure: boolean; probeDeviceIds?: string[] }) => {
      const result = topology(directories);
      if (!args.measure) return result;
      await new Promise<void>(resolve => { held.push(resolve); });
      for (const device of result.devices) if (args.probeDeviceIds?.includes(device.id)) {
        device.measurement = topology([root], true).devices[0]!.measurement;
        device.readMeasurement = { ...device.measurement!, scope: "file-read" };
      }
      result.measurementRequested = true;
      return result;
    });
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "linux" });
    const settings = (disabled: string): DeviceResourceSettings => ({ version: 1, storageDirectories: directories,
      allocations: [{ deviceId: disabled, enabled: false, mode: "auto", percent: 90, autoIncrease: false }],
      allowStorageSpill: true, autoIncreaseStorage: false });
    const first = service.topologyForAuto(settings("storage:2"));
    await vi.waitFor(() => expect(held).toHaveLength(1));
    const second = service.topologyForAuto(settings("storage:1"));
    try {
      await vi.waitFor(() => expect(held).toHaveLength(2));
    } finally {
      for (const release of held) release();
      await Promise.all([first, second]);
    }
    expect(request.mock.calls.filter(([, args]) => args.measure).map(([, args]) => args.probeDeviceIds)).toEqual([
      ["storage:0", "storage:1"], ["storage:0", "storage:2"]
    ]);
    const current = await service.topologyForAuto(settings("storage:1"));
    expect(current.devices[2]!.measurement).toBeDefined();
    const restored = await service.topologyForAuto(settings("storage:2"));
    expect(restored.devices[1]!.measurement).toBeDefined();
    expect(request.mock.calls.filter(([, args]) => args.measure)).toHaveLength(2);
  });

  it("does not carry old timings over a changed physical capacity and suppress Auto recalibration", async () => {
    const root = await directory(), other = join(root, "other"); await mkdir(other);
    let capacity = 500 * 1024 ** 3;
    const request = vi.fn(async (_method: string, args: { measure: boolean }) => {
      const result = topology([root, other], args.measure);
      result.devices[1]!.totalBytes = capacity;
      if (args.measure) for (const device of result.devices) device.readMeasurement = { ...device.measurement!, scope: "file-read" };
      return result;
    });
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "linux" });
    const settings: DeviceResourceSettings = { version: 1, allocations: [], storageDirectories: [root, other],
      allowStorageSpill: true, autoIncreaseStorage: false };
    await service.topologyForAuto(settings);
    capacity *= 2;
    await service.topologyForAuto(settings);
    expect(request.mock.calls.filter(([, args]) => args.measure)).toHaveLength(2);
  });

  it("retains unprobed memory interfaces and directed links during a targeted Auto calibration", async () => {
    const root = await directory();
    let includeNew = false;
    const request = vi.fn(async (_method: string, args: { measure: boolean; probeDeviceIds?: string[] }) => {
      const result = topology([root]);
      const base = result.devices[0]!;
      const rates = topology([root], true).devices[0]!.measurement!;
      result.devices.push({ ...base, id: "ram:system", kind: "ram", backend: "cpu", executionDevice: "cpu",
        memoryGroupId: "ram:system", poolDirectory: undefined, nativeComputeSupported: true });
      for (let index = 0; index < (includeNew ? 2 : 1); index++) {
        result.devices.push({ ...base, id: `cuda:physical-${index}`, kind: "gpu", backend: "cuda", executionDevice: `cuda:${index}`,
          memoryGroupId: `gpu:${index}`, poolDirectory: undefined, allocatedBytes: 0, reservedBytes: 0, tensorStorageSupported: true });
        for (const [from, to] of [["ram:system", `cuda:physical-${index}`], [`cuda:physical-${index}`, "ram:system"]]) {
          result.links.push({ from: from!, to: to!, peerAccess: null });
        }
      }
      if (args.measure) {
        const measured = new Set(args.probeDeviceIds ?? result.devices.map(device => device.id));
        for (const device of result.devices) if (measured.has(device.id) && device.kind !== "storage") {
          device.measurement = { ...rates, scope: "memory-copy" };
        }
        for (const link of result.links) if (measured.has(link.from) && measured.has(link.to)) {
          link.measurement = { ...rates, scope: "device-transfer" };
        }
      }
      result.measurementRequested = args.measure;
      return result;
    });
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "linux" });
    await service.topology({ measure: true });
    includeNew = true;
    const settings: DeviceResourceSettings = { version: 1, storageDirectories: [], allowStorageSpill: false, autoIncreaseStorage: false,
      allocations: [{ deviceId: "cuda:physical-0", enabled: false, mode: "auto", percent: 90, autoIncrease: false },
        { deviceId: "cuda:physical-1", enabled: true, mode: "auto", percent: 90, autoIncrease: false }] };
    const result = await service.topologyForAuto(settings);
    expect(request.mock.calls.filter(([, args]) => args.measure).at(-1)![1].probeDeviceIds).toEqual(["ram:system", "cuda:physical-1"]);
    expect(result.devices.find(device => device.id === "cuda:physical-0")!.measurement?.bytesPerSecond).toBe(1000);
    expect(result.links.find(link => link.from === "cuda:physical-0" && link.to === "ram:system")!.measurement?.bytesPerSecond).toBe(1000);
    expect(result.links.find(link => link.from === "ram:system" && link.to === "cuda:physical-0")!.measurement?.bytesPerSecond).toBe(1000);
    expect(result.devices.find(device => device.id === "cuda:physical-1")!.measurement?.bytesPerSecond).toBe(1000);
  });

  it("measures default-enabled shared CUDA transport but preserves explicit disabled and manual choices", async () => {
    const root = await directory(), GiB = 1024 ** 3;
    const request = vi.fn(async (_method: string, args: { measure: boolean; probeDeviceIds?: string[] }) => {
      const result = topology([]);
      result.devices = [{ id: "ram:system", label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu",
        memoryGroupId: "ram:system", totalBytes: 16 * GiB, availableBytes: 12 * GiB, allocatedBytes: 0,
        reservedBytes: 0, unifiedMemory: false, nativeComputeSupported: true },
      { id: "cuda:shared-apu", label: "APU", kind: "gpu", backend: "cuda", executionDevice: "cuda:0",
        memoryGroupId: "ram:system", totalBytes: 16 * GiB, availableBytes: 12 * GiB, allocatedBytes: 0,
        reservedBytes: 0, unifiedMemory: true, nativeComputeSupported: false, tensorStorageSupported: true }];
      result.links = [{ from: "ram:system", to: "cuda:shared-apu", peerAccess: null },
        { from: "cuda:shared-apu", to: "ram:system", peerAccess: null }];
      result.measurementRequested = args.measure;
      return result;
    });
    const service = new DeviceResourceService({ request } as unknown as Pick<EngineSupervisor, "request">, root, { platform: "linux" });
    const selected: DeviceResourceSettings = { version: 1, storageDirectories: [], allowStorageSpill: false,
      autoIncreaseStorage: false, allocations: [] };
    await service.topologyForAuto(selected);
    expect(request.mock.calls.filter(([, args]) => args.measure).at(-1)![1].probeDeviceIds).toEqual(["ram:system", "cuda:shared-apu"]);
    selected.allocations.push({ deviceId: "cuda:shared-apu", enabled: true, mode: "manual", percent: 37, autoIncrease: false });
    const before = structuredClone(selected);
    await service.topologyForAuto(selected);
    expect(request.mock.calls.filter(([, args]) => args.measure).at(-1)![1].probeDeviceIds).toEqual(["ram:system", "cuda:shared-apu"]);
    expect(selected).toEqual(before);
    selected.allocations[0]!.enabled = false;
    const probes = request.mock.calls.filter(([, args]) => args.measure).length;
    await service.topologyForAuto(selected);
    expect(request.mock.calls.filter(([, args]) => args.measure)).toHaveLength(probes);
  });
});
