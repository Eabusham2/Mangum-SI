/** Passive archive data only: tiny actual files, exact schemas/checksums and
 * real statfs/free-memory/heap guards. No Scope, Registry, model or runtime
 * ownership is manufactured. Only this test's disk watermark is one GiB. */
import { createHash } from "node:crypto";
import { cp, lstat, mkdir, mkdtemp, readFile, readdir, realpath, rm, symlink, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { checkedAgentOperationRecord, type AgentOperationRecord,
  type AgentOperationRequest, type AgentOperationDispatchIntent, type AgentOperationPacketReference } from "../src/main/agentOperationJournal";
import { associateSavedAgentOperations, safeAgentOperationPath, savedAgentOperationFiles,
  validateSavedAgentOperationFiles } from "../src/main/savedAgentOperationFiles";
import type { ChatOutputDelivery } from "../src/shared/chatOutputDelivery";

vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, requireDiskWrite: async (path: string, components: import("../src/main/diskSpace").DiskSpaceComponents) => {
    const measured = await actual.readDiskSpace(path);
    const report = actual.calculateDiskSpaceReport({ ...measured, components });
    const mandatoryReserveBytes = 1024 ** 3;
    const scoped = { ...report, mandatoryReserveBytes,
      projectedAboveReserveBytes: Math.max(0, report.projectedRemainingBytes - mandatoryReserveBytes),
      paused: report.projectedRemainingBytes <= mandatoryReserveBytes };
    if (scoped.paused) throw new actual.DiskReservePauseError(scoped);
    return scoped;
  } };
});

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const digest = (raw: Uint8Array | string) => createHash("sha256").update(raw).digest("hex");
const operationId = "11111111-1111-4111-8111-111111111111";
const jobId = "22222222-2222-4222-8222-222222222222";
const legacyOperationId = "33333333-3333-4333-8333-333333333333";
const objectiveBytes = Buffer.from(" \tKeep e\u0301 different from é; العربية, € and 𐐀.\nDo not trim this objective.\n\t", "utf8");
const intentBytes = Buffer.from("{\n  \"tool\": \"agents\", \"objective\": \"original € 𐐀\", \"historical\": true\n}\n", "utf8");
const packetBytes = Buffer.from("{\"original\":\"child € 𐐀\",\"nested\":{\"keep\":[null,false,0,\"\"]}}\n", "utf8");
const legacyBytes = Buffer.from(" \tlegacy opaque, not JSON\n\u0000€𐐀\n", "utf8");
function delivery(brainId: string, turnId: string): ChatOutputDelivery {
  return { format: "omni-chat-result-delivery", version: 1, brainId, turnId,
    originalRequestId: `${brainId}-original-rpc`, originalMethod: "chat", inputSha256: "a".repeat(64),
    executionId: null, turnReceiptSha256: "b".repeat(64), parentSha256: "c".repeat(64), resultSha256: "d".repeat(64) };
}
async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-passive-agent-"))); roots.push(root);
  const engine = join(root, "engine"); await mkdir(engine);
  const files = new Map<string, string>(), intents = new Map<string, string>();
  const put = async (relative: string, raw: Uint8Array, map = files) => {
    const path = join(engine, ...relative.split("/")); await mkdir(dirname(path), { recursive: true });
    await writeFile(path, raw, { mode: 0o600 }); map.set(relative, path); return relative;
  };
  const record = async (value: AgentOperationRecord) => {
    const checked = checkedAgentOperationRecord(value), raw = Buffer.from(`${JSON.stringify(checked)}\n`, "utf8"), sha256 = digest(raw);
    const leaf = checked.format === "omni-agent-operation-request" ? `request-${sha256}.json`
      : `${checked.format === "omni-agent-operation-dispatch-intent" ? "dispatch" : "packets"}/${checked.ordinal}-${sha256}.json`;
    const relative = await put(`agent-operations/${checked.operationId}/${leaf}`, raw);
    return { relative, sha256, raw, value: checked };
  };
  const objectivePath = await put(`agent-operations/${operationId}/objective-${digest(objectiveBytes)}.utf8`, objectiveBytes);
  const intentPath = await put(`operational-tool-intents/${operationId}.json`, intentBytes, intents);
  const requestValue: AgentOperationRequest = { format: "omni-agent-operation-request", version: 1, operationId, jobId,
    originBrainId: "source-brain", rootBrainId: "original-root", parentDelivery: delivery("source-brain", "source-turn"),
    actionEventId: "original-action", nativeActionId: "e".repeat(32), intent: { path: intentPath, sha256: digest(intentBytes) },
    invocationSha256: "f".repeat(64), requestedWorkers: 2, bestWork: { enabled: true, explorationBranches: 8 },
    objective: { path: objectivePath, sha256: digest(objectiveBytes), bytes: objectiveBytes.length } };
  const request = await record(requestValue);
  const dispatchValue: AgentOperationDispatchIntent = { format: "omni-agent-operation-dispatch-intent", version: 1,
    operationId, requestSha256: request.sha256, ordinal: 0, childBrainId: "original-child", childTurnId: "original-child-turn",
    objectiveSha256: digest(objectiveBytes) };
  const dispatch = await record(dispatchValue);
  const packetPath = await put(`agent-observations/${operationId}/0-${digest(packetBytes)}.jsonl`, packetBytes);
  const packetValue: AgentOperationPacketReference = { format: "omni-agent-operation-packet-reference", version: 1,
    operationId, requestSha256: request.sha256, ordinal: 0, childBrainId: dispatchValue.childBrainId,
    childTurnId: dispatchValue.childTurnId, packet: { path: packetPath, bytes: packetBytes.length, sha256: digest(packetBytes) },
    childDelivery: delivery(dispatchValue.childBrainId, dispatchValue.childTurnId) };
  const packet = await record(packetValue);
  const legacyPath = await put(`agent-observations/${legacyOperationId}/7-${digest(legacyBytes)}.jsonl`, legacyBytes);
  return { root, engine, files, intents, put, record, request, requestValue, dispatch, dispatchValue,
    packet, packetValue, objectivePath, intentPath, packetPath, legacyPath };
}

describe("passive saved agent operation files", () => {
  it("collects exact Unicode objectives, intents, closed records and legacy opaque packets without normalization", async () => {
    const f = await fixture();
    const originals = new Map(await Promise.all([...f.files, ...f.intents].map(async ([relative, path]) => [relative, await readFile(path)] as const)));
    const collected = await savedAgentOperationFiles(f.engine);
    expect([...collected.keys()].sort()).toEqual([...f.files.keys()].sort());
    const validated = await validateSavedAgentOperationFiles(collected, f.intents, { rootDirectory: f.engine });
    expect([...validated.requests.keys()]).toEqual([operationId]);
    expect(validated.requests.get(operationId)).toEqual({ record: checkedAgentOperationRecord(f.requestValue), sha256: f.request.sha256 });
    expect(validated.associations).toEqual([]);
    for (const [relative, raw] of originals) expect(await readFile((f.files.get(relative) ?? f.intents.get(relative))!)).toEqual(raw);
    expect(await readFile(collected.get(f.objectivePath)!)).toEqual(objectiveBytes);
    expect(await readFile(collected.get(f.legacyPath)!)).toEqual(legacyBytes);
    expect(await readFile(f.intents.get(f.intentPath)!)).toEqual(intentBytes);
  });

  it.each(["request", "objective", "intent", "dispatch", "packet"] as const)("refuses missing %s closure", async missing => {
    const f = await fixture(), files = new Map(f.files), intents = new Map(f.intents);
    if (missing === "intent") intents.delete(f.intentPath);
    else files.delete(missing === "request" ? f.request.relative : missing === "objective" ? f.objectivePath
      : missing === "dispatch" ? f.dispatch.relative : f.packetPath);
    await expect(validateSavedAgentOperationFiles(files, intents, { rootDirectory: f.engine })).rejects.toThrow();
  });

  it.each(["objective", "intent", "packet"] as const)("refuses changed %s bytes under the original digest", async changed => {
    const f = await fixture();
    const path = changed === "objective" ? f.files.get(f.objectivePath)! : changed === "intent" ? f.intents.get(f.intentPath)! : f.files.get(f.packetPath)!;
    const before = await readFile(path), changedBytes = Buffer.from(before); changedBytes[0] = changedBytes[0]! ^ 1;
    await writeFile(path, changedBytes);
    await expect(savedAgentOperationFiles(f.engine)).rejects.toThrow(/checksum|extent|changed/);
  });

  it("refuses a packet reference whose closed child identity disagrees with its dispatch", async () => {
    const f = await fixture(); f.files.delete(f.packet.relative); await unlink(join(f.engine, f.packet.relative));
    await f.record({ ...f.packetValue, childBrainId: "another-child", childDelivery: delivery("another-child", f.packetValue.childTurnId) });
    await expect(savedAgentOperationFiles(f.engine)).rejects.toThrow(/dispatch\/payload closure/);
  });

  it.each(["request", "objective"] as const)("refuses a dispatch referencing a different original %s hash", async changed => {
    const f = await fixture(); f.files.delete(f.dispatch.relative); await unlink(join(f.engine, f.dispatch.relative));
    await f.record({ ...f.dispatchValue, ...(changed === "request" ? { requestSha256: "0".repeat(64) }
      : { objectiveSha256: "0".repeat(64) }) });
    await expect(savedAgentOperationFiles(f.engine)).rejects.toThrow(/another request|original objective/);
  });

  it.each(["request", "dispatch"] as const)("refuses conflicting immutable files for one %s semantic slot", async kind => {
    const f = await fixture();
    await f.record(kind === "request" ? { ...f.requestValue, jobId: "44444444-4444-4444-8444-444444444444" }
      : { ...f.dispatchValue, childBrainId: "other-original-child" });
    await expect(savedAgentOperationFiles(f.engine)).rejects.toThrow(/Conflicting retained agent records/);
  });

  it.each(["objective", "metadata", "intent-parent", "engine"] as const)("refuses a %s symlink without reading outside the archive", async kind => {
    const f = await fixture(), outside = join(f.root, "outside"); await mkdir(outside);
    if (kind === "engine") {
      const alias = join(f.root, "engine-alias"); await symlink(f.engine, alias, "dir");
      await expect(savedAgentOperationFiles(alias)).rejects.toThrow(); return;
    }
    if (kind === "intent-parent") {
      await writeFile(join(outside, `${operationId}.json`), intentBytes);
      await rm(join(f.engine, "operational-tool-intents"), { recursive: true });
      await symlink(outside, join(f.engine, "operational-tool-intents"), "dir");
    } else {
      const relative = kind === "objective" ? f.objectivePath : f.request.relative, named = f.files.get(relative)!;
      const raw = await readFile(named), target = join(outside, "original-bytes"); await writeFile(target, raw);
      await unlink(named); await symlink(target, named, "file");
    }
    await expect(savedAgentOperationFiles(f.engine)).rejects.toThrow();
  });

  it("adds an inert destination association while preserving all source IDs and exact source files", async () => {
    const f = await fixture(), destination = join(f.root, "unpublished-copy"); await cp(f.engine, destination, { recursive: true });
    const originals = new Map(await Promise.all([...f.files, ...f.intents].map(async ([relative, path]) => [relative, await readFile(path)] as const)));
    const associated = await associateSavedAgentOperations(destination, "copied-brain");
    const created = [...associated].filter(([relative]) => relative.includes("/association-")); expect(created).toHaveLength(1);
    const association = JSON.parse((await readFile(created[0]![1])).toString("utf8"));
    expect(association).toEqual({ format: "omni-agent-operation-association", version: 1, operationId,
      requestSha256: f.request.sha256, originBrainId: "source-brain", destinationBrainId: "copied-brain", disposition: "unresolved-data-only" });
    expect(() => checkedAgentOperationRecord(association)).toThrow();
    const copiedIntents = new Map([...f.intents.keys()].map(relative => [relative, join(destination, relative)]));
    const validation = await validateSavedAgentOperationFiles(associated, copiedIntents, { rootDirectory: destination });
    expect(validation.associations).toEqual([association]);
    expect(validation.requests.get(operationId)!.record).toEqual(checkedAgentOperationRecord(f.requestValue));
    for (const [relative, raw] of originals) {
      expect(await readFile(join(destination, relative))).toEqual(raw);
      expect(await readFile((f.files.get(relative) ?? f.intents.get(relative))!)).toEqual(raw);
    }
    // Exact association retry does not add another file or rewrite bytes.
    expect([...await associateSavedAgentOperations(destination, "copied-brain")].sort()).toEqual([...associated].sort());
    expect((await readdir(destination)).sort()).toEqual(["agent-observations", "agent-operations", "operational-tool-intents"]);
    expect((await lstat(created[0]![1])).isFile()).toBe(true);
  });

  it("refuses an association for a different immutable request", async () => {
    const f = await fixture();
    const value = { format: "omni-agent-operation-association", version: 1, operationId,
      requestSha256: "0".repeat(64), originBrainId: "source-brain", destinationBrainId: "copied-brain", disposition: "unresolved-data-only" };
    const raw = Buffer.from(`${JSON.stringify(value)}\n`); await f.put(`agent-operations/${operationId}/association-${digest(raw)}.json`, raw);
    await expect(savedAgentOperationFiles(f.engine)).rejects.toThrow(/original inert request/);
  });

  it("rejects unsafe paths and executable extras rather than interpreting them as operational authority", async () => {
    for (const path of ["../agent-operations/x", "/agent-observations/a.jsonl", `agent-operations/${operationId}/dispatch/../request.json`,
      `agent-operations/${operationId}/live-owner.json`, `agent-operations\\${operationId}\\request-${"a".repeat(64)}.json`])
      expect(safeAgentOperationPath(path)).toBe(false);
    const f = await fixture();
    const extra = { ...f.dispatchValue, runtimeEpoch: 99, mainSession: "historical-is-not-authority" };
    const raw = Buffer.from(`${JSON.stringify(extra)}\n`), relative = `agent-operations/${operationId}/dispatch/1-${digest(raw)}.json`;
    await f.put(relative, raw);
    await expect(savedAgentOperationFiles(f.engine)).rejects.toThrow(/unknown\/non-data metadata field/);
  });
});
