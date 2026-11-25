/** Actual tiny native source/method plus synthetic RPC transport, not a live app run. */
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { promisify } from "node:util";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainService, requireNeuralCheckpointReceipt, type NativeNeuralCheckpointReceipt } from "../src/main/brainService";
import { BrainRepository } from "../src/main/brainRepository";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";
import type { UltraNativeArchitectureDescriptor } from "../src/main/ultraNativeArchitecture";

const hash = (value: string) => createHash("sha256").update(value).digest("hex");
const pointer = (owner: string) => ({ format: "omni-ultra-state-pointer" as const, version: 1 as const, owner,
  generation: "gen-" + "a".repeat(32), revision: 2, manifestSha256: "a".repeat(64) });
function receipt(): NativeNeuralCheckpointReceipt {
  return { format: "omni-neural-checkpoint", formatVersion: 2, brainId: "fixture", operationId: "checkpoint-op", committed: true,
    createdAt: "2026-10-28T00:00:00Z", parameterChecksum: "a".repeat(64), metadataSha256: "b".repeat(64), snapshotCreated: false,
    reusedCommittedParent: false, newGenerationCreated: true, nativeState: { format: "omni-ultra-neural-checkpoint-binding", version: 1,
      completeParent: { format: "omni-ultra-complete-brain-state", version: 1, pointer: pointer("brain-ultra-complete:" + hash("fixture")), metadataSha256: "c".repeat(64) },
      neural: pointer("actual-neural"), memory: pointer("actual-memory") } };
}
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

describe("explicit native checkpoint acknowledgement", () => {
  it("requires closed native parent/component receipts and rejects fake legacy hash aliases", () => {
    const value = receipt();
    expect(requireNeuralCheckpointReceipt(value, "fixture", "checkpoint-op")).toEqual(value);
    expect(() => requireNeuralCheckpointReceipt({ ...value, packedManifestSha256: "d".repeat(64) }, "fixture", "checkpoint-op")).toThrow("complete native checkpoint");
    expect(() => requireNeuralCheckpointReceipt({ ...value, reusedCommittedParent: true }, "fixture", "checkpoint-op")).toThrow("complete native checkpoint");
    value.nativeState.completeParent.pointer.owner = "another-brain";
    expect(() => requireNeuralCheckpointReceipt(value, "fixture", "checkpoint-op")).toThrow("complete parent binding");
    expect(() => requireNeuralCheckpointReceipt(receipt(), "another", "checkpoint-op")).toThrow("complete native checkpoint");
  });

  it.skipIf(!process.env.OMNI_ULTRA_PYTHON)("preserves unloaded native parent bytes and validates the real resident method receipt through main flush", async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "omni-native-flush-"))); roots.push(root);
    const repository = new BrainRepository(root), brainId = "brain-fixture", engineDirectory = join(repository.brainDirectory(brainId), "engine");
    const source = await promisify(execFile)(process.env.OMNI_ULTRA_PYTHON!, ["-B", "tests/fixtures/ultra_checkpoint_bridge.py", engineDirectory, "resident-checkpoint-op"], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "tests/engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
      timeout: 60000, maxBuffer: 1024 * 1024
    });
    const actual = JSON.parse(source.stdout) as { receipt: NativeNeuralCheckpointReceipt; modelConstructed: false };
    expect(actual.modelConstructed).toBe(false);
    // Only an in-memory UI document is supplied. No saved instance is created.
    const nativeArchitecture = JSON.parse(await readFile("tests/fixtures/ultra/native-architecture-v3.json", "utf8"))[0] as UltraNativeArchitectureDescriptor;
    vi.spyOn(repository, "get").mockResolvedValue({ id: brainId, config: { ...DEFAULT_CONFIG, nativeArchitecture } } as BrainDocument);
    const request = vi.fn(async () => actual.receipt), instanceStatus = vi.fn(async () => ({ brainId, learnedRuntimeResident: false,
      minimumContextTokens: 0, reconnect: [], unloaded: true }));
    const service = new BrainService(repository, { request, instanceStatus } as unknown as EngineSupervisor);
    const before = await readFile(join(engineDirectory, "brain.json"));
    const cold = await service.flushNeuralCheckpoint(brainId, "cold-export-op");
    expect(cold).toMatchObject({ formatVersion: 2, reusedCommittedParent: true, newGenerationCreated: false });
    expect(request).not.toHaveBeenCalled(); expect(instanceStatus).toHaveBeenCalledTimes(2);
    expect(await readFile(join(engineDirectory, "brain.json"))).toEqual(before);
    instanceStatus.mockResolvedValue({ brainId, learnedRuntimeResident: true, minimumContextTokens: 0, reconnect: [], unloaded: false });
    const resident = await service.flushNeuralCheckpoint(brainId, "resident-checkpoint-op");
    expect(resident).toEqual(actual.receipt);
    expect(request).toHaveBeenCalledWith("checkpoint", expect.objectContaining({ brainId, operationId: "resident-checkpoint-op" }), 0, undefined,
      "foreground", expect.objectContaining({ brainId, requestId: "resident-checkpoint-op" }));
    request.mockRejectedValueOnce(new Error("a durable paused native reply must keep its exact complete parent"));
    await expect(service.flushNeuralCheckpoint(brainId, "paused-checkpoint-op")).rejects.toThrow("durable paused native reply");
    expect(await readFile(join(engineDirectory, "brain.json"))).toEqual(before);
    request.mockClear();
    instanceStatus.mockResolvedValueOnce({ brainId, learnedRuntimeResident: false, minimumContextTokens: 0, reconnect: [], unloaded: true })
      .mockResolvedValueOnce({ brainId, learnedRuntimeResident: true, minimumContextTokens: 0, reconnect: [], unloaded: false });
    await expect(service.flushNeuralCheckpoint(brainId, "residency-race-op")).rejects.toThrow("became resident");
    expect(request).not.toHaveBeenCalled(); expect(await readFile(join(engineDirectory, "brain.json"))).toEqual(before);
  }, 90000);

  it.skipIf(!process.env.OMNI_ULTRA_PYTHON)("reuses an unloaded real suspended-cursor parent without restoring, cancelling or resuming it", async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "omni-native-paused-flush-"))); roots.push(root);
    const repository = new BrainRepository(root), brainId = "brain-fixture", engineDirectory = join(repository.brainDirectory(brainId), "engine");
    await promisify(execFile)(process.env.OMNI_ULTRA_PYTHON!, ["-B", "tests/fixtures/ultra_checkpoint_bridge.py", engineDirectory, "paused-export-op", "paused"], {
      cwd: process.cwd(), env: { ...process.env, PYTHONPATH: [process.cwd(), join(process.cwd(), "tests/engine"), process.env.PYTHONPATH].filter(Boolean).join(delimiter) },
      timeout: 60000, maxBuffer: 1024 * 1024
    });
    const before = await readFile(join(engineDirectory, "brain.json")), metadata = JSON.parse(before.toString("utf8"));
    expect(metadata.ultra_execution.checkpointId).toMatch(/^[a-f0-9]{32}$/);
    const nativeArchitecture = JSON.parse(await readFile("tests/fixtures/ultra/native-architecture-v3.json", "utf8"))[0] as UltraNativeArchitectureDescriptor;
    vi.spyOn(repository, "get").mockResolvedValue({ id: brainId, config: { ...DEFAULT_CONFIG, nativeArchitecture } } as BrainDocument);
    const request = vi.fn(() => { throw new Error("cold checkpoint attempted neural work"); });
    const instanceStatus = vi.fn(async () => ({ brainId, learnedRuntimeResident: false, minimumContextTokens: 2, reconnect: [], unloaded: true }));
    const service = new BrainService(repository, { request, instanceStatus } as unknown as EngineSupervisor);
    const result = await service.flushNeuralCheckpoint(brainId, "paused-export-op");
    expect(result).toMatchObject({ formatVersion: 2, reusedCommittedParent: true, newGenerationCreated: false });
    expect(request).not.toHaveBeenCalled(); expect(await readFile(join(engineDirectory, "brain.json"))).toEqual(before);
  }, 90000);
});
