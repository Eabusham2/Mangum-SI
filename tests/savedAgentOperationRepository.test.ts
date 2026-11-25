/** Actual repository continuation-copy and early import-refusal paths over
 * tiny constructor-free JSON/SQLite/data files. Not a runnable neural archive,
 * full export/import success, model, native resume, or live permission proof. */
import { createHash } from "node:crypto";
import { lstat, mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { checkedAgentOperationRecord, type AgentOperationRecord, type AgentOperationRequest,
  type AgentOperationDispatchIntent, type AgentOperationPacketReference } from "../src/main/agentOperationJournal";
import { savedAgentOperationFiles } from "../src/main/savedAgentOperationFiles";
import { validateSavedToolIntent } from "../src/main/savedToolIntents";
import { requireDiskWrite } from "../src/main/diskSpace";
import { writeStreamingZip } from "../src/main/streamingZip";
import { WHOLE_BRAIN_CATALOG_REQUIRED_FEATURE } from "../src/main/wholeBrainCatalogArchive";
import type { BrainStorageOperationHooks } from "../src/main/brainStorageOperations";
import type { ChatOutputDelivery } from "../src/shared/chatOutputDelivery";
import { tinyCatalog } from "./fixtures/wholeBrainCatalogArchive";

vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, requireDiskWrite: async (path: string, components: import("../src/main/diskSpace").DiskSpaceComponents) => {
    const measured = await actual.readDiskSpace(path), report = actual.calculateDiskSpaceReport({ ...measured, components });
    const mandatoryReserveBytes = 1024 ** 3, scoped = { ...report, mandatoryReserveBytes,
      projectedAboveReserveBytes: Math.max(0, report.projectedRemainingBytes - mandatoryReserveBytes),
      paused: report.projectedRemainingBytes <= mandatoryReserveBytes };
    if (scoped.paused) throw new actual.DiskReservePauseError(scoped);
    return scoped;
  } };
});
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const sha = (value: Uint8Array | string) => createHash("sha256").update(value).digest("hex");
const operationId = "11111111-1111-4111-8111-111111111111";
const opaqueOperationId = "33333333-3333-4333-8333-333333333333";
async function temporary() { const root = await realpath(await mkdtemp(join(tmpdir(), "omni-agent-repository-"))); roots.push(root); return root; }
function operation(): BrainStorageOperationHooks {
  const signal = new AbortController().signal;
  return { signal, checkpoint: async () => { signal.throwIfAborted(); },
    checkDisk: (path, bytes) => requireDiskWrite(path, { operationWriteBytes: bytes }) };
}
function delivery(brainId: string, turnId: string): ChatOutputDelivery {
  return { format: "omni-chat-result-delivery", version: 1, brainId, turnId, originalRequestId: `${brainId}-original-request`,
    originalMethod: "chat", inputSha256: "a".repeat(64), executionId: null, turnReceiptSha256: "b".repeat(64),
    parentSha256: "c".repeat(64), resultSha256: "d".repeat(64) };
}
async function passiveFixture(root: string) {
  const engine = join(root, "source-engine"); await mkdir(engine);
  const catalog = await tinyCatalog(engine, "source-brain"), files = new Map<string, Buffer>();
  async function put(relative: string, raw: Buffer) {
    const path = join(engine, relative); await mkdir(dirname(path), { recursive: true }); await writeFile(path, raw, { mode: 0o600 });
    files.set(relative, raw); return relative;
  }
  async function record(value: AgentOperationRecord) {
    const parsed = checkedAgentOperationRecord(value), raw = Buffer.from(`${JSON.stringify(parsed, null, 2)}\n`), digest = sha(raw);
    const leaf = parsed.format === "omni-agent-operation-request" ? `request-${digest}.json`
      : `${parsed.format === "omni-agent-operation-dispatch-intent" ? "dispatch" : "packets"}/${parsed.ordinal}-${digest}.json`;
    await put(`agent-operations/${operationId}/${leaf}`, raw); return digest;
  }
  await put("brain.json", Buffer.from(`${JSON.stringify(catalog.metadata)}\n`));
  const objective = Buffer.from(" \tOriginal e\u0301 ≠ é; العربية €𐐀\nDo not trim or rekey.\n", "utf8");
  const objectivePath = await put(`agent-operations/${operationId}/objective-${sha(objective)}.utf8`, objective);
  // This is actual valid historical tool-intent DATA, not an issued receipt.
  const intent = Buffer.from(`${JSON.stringify({ format: "omni-authorized-tool-intent", formatVersion: 1,
    state: "authorized-before-side-effects", id: operationId, brainId: "source-brain", requestId: "historical-request",
    toolId: "agents", action: "spawn", startedAt: "2026-10-31T00:00:00.000Z", permission: "auto",
    permissionRevision: "historical-data-only", argumentKeys: ["objective"], argumentSha256: sha(objective), rawArgumentValuesRetained: false }, null, 2)}\n`);
  const intentPath = await put(`operational-tool-intents/${operationId}.json`, intent);
  await validateSavedToolIntent(join(engine, intentPath));
  const request: AgentOperationRequest = { format: "omni-agent-operation-request", version: 1, operationId,
    jobId: "22222222-2222-4222-8222-222222222222", originBrainId: "source-brain", rootBrainId: "original-root",
    parentDelivery: delivery("source-brain", "source-turn"), actionEventId: "source-action", nativeActionId: null,
    intent: { path: intentPath, sha256: sha(intent) }, invocationSha256: "e".repeat(64), requestedWorkers: 1,
    bestWork: { enabled: true, explorationBranches: 8 }, objective: { path: objectivePath, bytes: objective.length, sha256: sha(objective) } };
  const requestSha256 = await record(request);
  const dispatch: AgentOperationDispatchIntent = { format: "omni-agent-operation-dispatch-intent", version: 1,
    operationId, requestSha256, ordinal: 0, childBrainId: "original-child", childTurnId: "original-child-turn", objectiveSha256: sha(objective) };
  await record(dispatch);
  const packet = Buffer.from("{\"unchanged\":\"child €𐐀\",\"fields\":[false,0,null,\"\"]}\n", "utf8");
  const packetPath = await put(`agent-observations/${operationId}/0-${sha(packet)}.jsonl`, packet);
  const reference: AgentOperationPacketReference = { format: "omni-agent-operation-packet-reference", version: 1,
    operationId, requestSha256, ordinal: 0, childBrainId: dispatch.childBrainId, childTurnId: dispatch.childTurnId,
    childDelivery: delivery(dispatch.childBrainId, dispatch.childTurnId), packet: { path: packetPath, bytes: packet.length, sha256: sha(packet) } };
  await record(reference);
  const opaque = Buffer.from(" \tlegacy opaque—not JSON\n\u0000€𐐀\n", "utf8");
  await put(`agent-observations/${opaqueOperationId}/7-${sha(opaque)}.jsonl`, opaque);
  return { engine, metadata: catalog.metadata, files, intentPath, request, objectivePath, packetPath };
}

describe("repository passive agent-operation data", () => {
  it("preserves exact closed agent data through the actual continuation snapshot-copy body", async () => {
    const root = await temporary(), source = await passiveFixture(root), repository = new BrainRepository(join(root, "repository"));
    await repository.initialize();
    const destination = join(root, "unpublished-snapshot", "engine"); await mkdir(destination, { recursive: true });
    const copy = (repository as unknown as { copySavedContinuation(sourceEngine: string, destinationEngine: string,
      metadata: unknown, operation: BrainStorageOperationHooks): Promise<{ paths: string[]; hashes: string[] }> }).copySavedContinuation.bind(repository);
    const copied = await copy(source.engine, destination, source.metadata, operation());
    expect(copied.paths.length).toBe(copied.hashes.length);
    const manifest = new Map(copied.paths.map((path, index) => [path, copied.hashes[index]!]));
    const expectedAgentPaths = [...source.files.keys()].filter(relative => relative.startsWith("agent-") || relative.startsWith("operational-tool-intents/"));
    for (const relative of expectedAgentPaths) {
      expect(manifest.get(`engine/${relative}`)).toBe(sha(source.files.get(relative)!));
      expect(await readFile(join(destination, relative))).toEqual(source.files.get(relative));
      expect(await readFile(join(source.engine, relative))).toEqual(source.files.get(relative));
    }
    expect([...await savedAgentOperationFiles(destination)].map(([relative]) => relative).sort())
      .toEqual(expectedAgentPaths.filter(relative => !relative.startsWith("operational-tool-intents/")).sort());
    expect(JSON.parse((await readFile(join(destination, [...source.files.keys()].find(relative => relative.includes("/request-"))!))).toString("utf8")))
      .toEqual(checkedAgentOperationRecord(source.request));
    expect(await readFile(join(source.engine, "brain.json"))).toEqual(source.files.get("brain.json"));
    expect(await repository.list()).toEqual([]);
    // Copying this inert source does not create a native execution directory,
    // runtime selection or new brain identity; this is not a neural restore.
    await expect(lstat(join(destination, ".execution"))).rejects.toMatchObject({ code: "ENOENT" });
  });

  it("rejects agent data missing its format2 feature through actual public ZIP import before adoption", async () => {
    const root = await temporary(), repository = new BrainRepository(join(root, "receiving")); await repository.initialize();
    const bundle = join(root, "missing-agent-feature.omni");
    const packet = Buffer.from("original opaque bytes €𐐀\n");
    await writeStreamingZip(bundle, [{ name: "manifest.json", contents: Buffer.from(JSON.stringify({ format: "omni-brain",
      formatVersion: 2, releaseFormat: "stable-1.0", requiredFeatures: [WHOLE_BRAIN_CATALOG_REQUIRED_FEATURE] })) },
      { name: `agent-data/current/agent-observations/${operationId}/0-${sha(packet)}.jsonl`, contents: packet }],
    { checkDisk: (path, bytes) => operation().checkDisk(path, bytes) });
    const importOperation = operation(), checkDisk = importOperation.checkDisk, stagingObservations: string[][] = [];
    importOperation.checkDisk = async (path, bytes) => {
      if (path === join(repository.root, ".imports")) {
        expect((await lstat(path)).isDirectory()).toBe(true);
        const entries = await readdir(path);
        if (stagingObservations.length === 0) expect(entries).toEqual([]); // No payload before first admission.
        stagingObservations.push(entries);
      }
      return checkDisk(path, bytes);
    };
    await expect(repository.importBundle(bundle, {}, importOperation)).rejects.toThrow(/Retained agent outcome data requires its explicit supported format2 feature/);
    expect(stagingObservations.length).toBeGreaterThan(0);
    expect(stagingObservations[0]).toEqual([]);
    expect(await repository.list()).toEqual([]);
  });
});
