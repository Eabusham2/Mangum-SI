import { mkdtemp, rm } from "node:fs/promises";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { expect, it, vi } from "vitest";
import { issueChatOutputReceiveExpectation } from "../src/main/chatOutputCustody";
import { EngineSupervisor, type EngineRequestContext } from "../src/main/engineSupervisor";
import * as metal from "../src/main/miniConnectedMetalChat";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { sqliteFilename } from "../src/main/sqliteFilename";
import type { DeviceResourceSettings, DeviceResourceTopology, ResourceDevice } from "../src/shared/deviceResources";

const MiB = 1024 ** 2;
const option = { deviceId: "mps:0", enabled: true, mode: "manual" as const, percent: 25, autoIncrease: false };
const policy = (allocations: DeviceResourceSettings["allocations"]): DeviceResourceSettings => ({ version: 1, allocations,
  storageDirectories: [], allowStorageSpill: false, autoIncreaseStorage: false });
const ram: ResourceDevice = { id: "ram:system", label: "RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
  totalBytes: 16_384 * MiB, availableBytes: 8_192 * MiB, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false, nativeComputeSupported: true };
const gpu: ResourceDevice = { ...ram, id: "mps:0", label: "Apple Metal", kind: "gpu", backend: "mps", executionDevice: "mps", unifiedMemory: true,
  allocatedBytes: 8 * MiB, reservedBytes: 32 * MiB, recommendedLimitBytes: 12_288 * MiB, tensorStorageSupported: true,
  allocatorLimitSupported: true, nativeComputeSupported: false };
const topology = (apple: Partial<ResourceDevice> = {}): DeviceResourceTopology => ({ format: "omni-device-resource-topology", version: 1,
  measuredAt: new Date().toISOString(), platform: "Darwin", architecture: "arm64", devices: [ram, { ...gpu, ...apple }], links: [],
  measurementRequested: false, neuralModelConstructed: false, warnings: [] });

it("keeps saved CPU sizing intact and reviews only an explicitly enabled measured Apple Metal projection", () => {
  const current = policy([option]);
  expect(metal.splitMiniMetalChatSettings(current)).toEqual({ cpu: policy([]), metal: current });
  expect(metal.splitMiniMetalChatSettings(policy([])).metal).toBeUndefined();
  expect(() => metal.splitMiniMetalChatSettings(policy([{ ...option, autoIncrease: true }]))).toThrow(/increase/i);
  expect(() => metal.splitMiniMetalChatSettings(policy([option, { ...option, deviceId: "cuda:0" }]))).toThrow(/CPU|only.*Metal/i);
  expect(metal.planMiniMetalChatDevice(current, topology(), 2048 * MiB)).toEqual({ deviceId: "mps:0", executionDevice: "mps",
    memoryGroupId: "ram:system", sharedWithRam: true, ceilingBytes: 2048 * MiB });
  expect(metal.planMiniMetalChatDevice(current, topology({ reservedBytes: null }), 2048 * MiB)).toBeUndefined();
  expect(metal.planMiniMetalChatDevice(current, { ...topology(), measuredAt: "2020-01-01T00:00:00Z" }, 2048 * MiB)).toBeUndefined();
  expect(metal.planMiniMetalChatDevice(policy([{ ...option, enabled: false }]), topology(), 2048 * MiB)).toBeUndefined();
});

it("reviews the exact native Intel Metal device only with independent driver counters", () => {
  const intel = (native?: { id: string; recommendedLimitBytes: number; allocatedBytes: number; unifiedMemory: boolean }) =>
    ({ ...topology({ tensorStorageSupported: false, allocatorLimitSupported: false, nativeMiniMetal: native }), architecture: "x86_64" });
  const device = { id: "mps:mini-0000000100020304", recommendedLimitBytes: 8192 * MiB,
    allocatedBytes: 32 * MiB, unifiedMemory: false };
  expect(metal.planMiniMetalChatDevice(policy([option]), intel(device), 1024 * MiB)).toEqual({
    deviceId: device.id, executionDevice: "mps", memoryGroupId: "mps:0", sharedWithRam: false, ceilingBytes: 2032 * MiB,
  });
  expect(metal.planMiniMetalChatDevice(policy([option]), intel({ ...device, unifiedMemory: true }), 1024 * MiB)).toEqual({
    deviceId: device.id, executionDevice: "mps", memoryGroupId: "ram:system", sharedWithRam: true, ceilingBytes: 1024 * MiB,
  });
  expect(metal.planMiniMetalChatDevice(policy([option]), intel(), 1024 * MiB)).toBeUndefined();
  expect(metal.planMiniMetalChatDevice(policy([option]), intel({ ...device, allocatedBytes: -1 }), 1024 * MiB)).toBeUndefined();
});

it("holds the original Main RAM epoch and publishes no wider MPS row; terminal cannot retire live device debt", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-metal-main-"));
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"));
  const db = new DatabaseSync(sqliteFilename(registry.ledgerPath));
  try {
    const owner = "joined-mini", selection = registry.selectActiveRuntime(owner, 128 * MiB, 2048 * MiB);
    const declaration = metal.planMiniMetalChatDevice(policy([option]), topology(), selection.selectedBytes)!;
    const current = () => db.prepare("SELECT * FROM active_runtime_devices WHERE owner=?").get(owner);
    expect(current()).toBeUndefined(); // The ordinary CPU Load epoch gets no Metal row.
    expect(() => registry.issueMiniMetalChatGrant({ ...selection }, declaration)).toThrow(/issued|current/i);
    const grant = registry.issueMiniMetalChatGrant(selection, declaration);
    expect(current()).toMatchObject({ owner, device_id: "mps:0", execution_device: "mps", memory_group_id: "ram:system",
      shared_with_ram: 1, ceiling: 2048 * MiB, epoch: selection.epoch, pid: process.pid, session: registry.inventorySession });
    expect(() => registry.selectActiveRuntime(owner, 128 * MiB, 1792 * MiB)).toThrow(/Metal|projection/i);
    expect(() => registry.declareActiveRuntimeDevices(selection, [])).toThrow(/Metal|projection/i);
    expect(registry.activeRuntimeEpoch(owner)).toBe(selection.epoch);
    db.exec("CREATE TABLE ultra_device_leases(owner TEXT, device_id TEXT, epoch INTEGER, selection_sha256 TEXT)");
    db.prepare("INSERT INTO ultra_device_leases VALUES(?,?,?,?)").run(owner, "mps:0", selection.epoch, current()!.selection_sha256!);
    expect(grant.settle("terminal")).toBe(false);
    expect(current()?.epoch).toBe(selection.epoch);
    db.prepare("DELETE FROM ultra_device_leases WHERE owner=?").run(owner);
    expect(grant.settle("terminal")).toBe(true);
    expect(current()).toBeUndefined();
    expect(registry.activeRuntimeEpoch(owner)).toBe(selection.epoch);
    expect(registry.selectActiveRuntime(owner, 128 * MiB, 2048 * MiB).epoch).toBeGreaterThan(selection.epoch);
  } finally { db.close(); registry.close(); await rm(root, { recursive: true, force: true }); }
});

it("publishes Metal only on the exact trusted On Chat or ordinary Mini Resume wire", async () => {
  const root = await mkdtemp(join(tmpdir(), "mini-metal-wire-")), brainId = "joined-mini";
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"));
  const db = new DatabaseSync(sqliteFilename(registry.ledgerPath));
  let enabled = false;
  const engine = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: brainId,
    memoryOwnerSession: registry.inventorySession, readAccelerationEnabled: async () => enabled });
  const transport = engine as unknown as { child: ChildProcessWithoutNullStreams; consumeLine(line: string): void };
  const writes: Array<{ wire: Record<string, unknown>; hadMetalRow: boolean }> = [];
  const current = () => db.prepare("SELECT 1 FROM active_runtime_devices WHERE owner=?").get(brainId);
  const fake = { pid: 4242, killed: false, exitCode: null, stdin: { writable: true, write(line: string, done: (error?: Error) => void) {
    const wire = JSON.parse(line);
    writes.push({ wire, hadMetalRow: Boolean(current()) });
    done();
    queueMicrotask(() => transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: wire.id, result: true })));
    return true;
  } } };
  transport.child = fake as unknown as ChildProcessWithoutNullStreams;
  try {
    const params = { brainId, storagePath: join(root, brainId), input: "hi", streamId: "turn-id" };
    const checkpointId = "b".repeat(32), inputSha256 = "a".repeat(64);
    const resumeParams = (turnId: string) => ({ brainId, storagePath: params.storagePath, streamId: turnId, checkpointId,
      pendingObservations: [], pendingNoResultActions: [] });
    async function run(method: "chat" | "resume_chat", turnId: string,
      { qualified = true, stopBeforeWrite = false, resume = false, mismatchedWorker = false, effects = false,
        connected = false, staleRoot = false } = {}) {
      const selection = registry.selectActiveRuntime(brainId, 128 * MiB, 2048 * MiB);
      const nativeOwner = { brainId, turnId, inputSha256 };
      const stop = new AbortController();
      let rootCurrent = true;
      const selected = { checkpointId, inputSha256, workerPid: mismatchedWorker ? fake.pid + 1 : fake.pid,
        requireCurrent: () => {
          if (!rootCurrent) throw new Error("The selected Resume Root changed.");
          expect(registry.activeRuntimeEpoch(brainId)).toBe(selection.epoch);
        } };
      const context: EngineRequestContext = { requestId: turnId, owner: "chat", label: "fixture", brainId, turnId,
        chatOutputReceive: issueChatOutputReceiveExpectation({ owners: new Map([[turnId, nativeOwner]]), ownerKey: turnId, owner: nativeOwner,
          originalMethod: method, brainDirectory: params.storagePath, registry, memoryReading: () => Promise.reject(new Error("no output body in transport test")) }),
        ...(connected ? { miniProjectionResume: { ...selected, formatVersion: 9 as const, rootSha256: "d".repeat(64), manifestSha256: "e".repeat(64) } }
          : resume ? { miniProjectionResume: { ...selected, formatVersion: 8 as const } } : {}),
        ...(qualified ? { beforeMiniMetalChat: async wire => {
          wire.requireCurrent(); expect(wire.workerPid).toBe(fake.pid); expect(wire.brainId).toBe(brainId);
          expect(wire.storageDirectory).toBe(params.storagePath);
          const declaration = metal.planMiniMetalChatDevice(policy([option]), topology(), selection.selectedBytes)!;
          const grant = registry.issueMiniMetalChatGrant(selection, declaration);
          if (staleRoot) rootCurrent = false;
          if (stopBeforeWrite) stop.abort();
          return grant;
        } } : {}) };
      const wire = method === "resume_chat" ? { ...resumeParams(turnId), ...(effects ? { pendingNoResultActions: ["c".repeat(32)] } : {}) }
        : qualified ? params : { ...params, config: { deviceResources: policy([option]) } };
      return engine.request(method, wire, 1000, stop.signal, "foreground", context);
    }
    await expect(run("chat", "turn-off")).resolves.toBe(true);
    expect(writes[0]).toMatchObject({ hadMetalRow: false, wire: { method: "chat", params, accelerationEnabled: false } });
    expect(current()).toBeUndefined();
    enabled = true;
    await expect(run("chat", "turn-on")).resolves.toBe(true);
    expect(writes[1]).toMatchObject({ hadMetalRow: true, wire: { method: "chat", params } });
    expect(Object.keys(writes[1]!.wire).sort()).toEqual(["id", "jsonrpc", "method", "params"]);
    expect(writes[1]!.wire.params).toEqual(params);
    expect(current()).toBeUndefined();
    await expect(run("chat", "turn-unqualified", { qualified: false })).resolves.toBe(true);
    expect(writes[2]?.hadMetalRow).toBe(false); // Even configured Metal is not qualification.
    await expect(run("chat", "turn-unwritten", { stopBeforeWrite: true })).rejects.toThrow(/exact ordinary Chat wire/i);
    expect(current()).toBeUndefined();
    await expect(run("resume_chat", "turn-resume")).rejects.toThrow(/ordinary Chat/i);
    expect(writes).toHaveLength(3);
    await expect(run("resume_chat", "turn-resume-on", { resume: true })).resolves.toBe(true);
    expect(writes[3]).toMatchObject({ hadMetalRow: true, wire: { method: "resume_chat" } });
    expect(writes[3]!.wire.params).toEqual(resumeParams("turn-resume-on"));
    expect(current()).toBeUndefined();
    await expect(run("resume_chat", "turn-connected-resume-on", { connected: true })).resolves.toBe(true);
    expect(writes[4]).toMatchObject({ hadMetalRow: true, wire: { method: "resume_chat", params: resumeParams("turn-connected-resume-on") } });
    expect(current()).toBeUndefined();
    await expect(run("resume_chat", "turn-connected-resume-stale", { connected: true, staleRoot: true })).rejects.toThrow(/Resume Root changed/i);
    expect(current()).toBeUndefined();
    enabled = false;
    await expect(run("resume_chat", "turn-resume-off", { resume: true })).resolves.toBe(true);
    expect(writes[5]).toMatchObject({ hadMetalRow: false, wire: { method: "resume_chat", accelerationEnabled: false } });
    await expect(run("resume_chat", "turn-resume-effects", { resume: true, effects: true })).rejects.toThrow(/Resume/i);
    await expect(run("resume_chat", "turn-resume-wrong-worker", { resume: true, mismatchedWorker: true })).rejects.toThrow(/Resume/i);
    expect(writes).toHaveLength(6);
  } finally { db.close(); registry.close(); await rm(root, { recursive: true, force: true }); }
});
