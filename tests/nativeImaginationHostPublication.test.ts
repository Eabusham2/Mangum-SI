/** DRAFT: actual Main FS/index/evidence/SQLite/RCC, SYNTHETIC media protocol.
 * Actual OS/managed-process readings and an inert Node child, not an engine.
 * No brain construction/load/train/quiz, neural generation or provider call.
 * Host ACK data here does NOT qualify the native Worker/CAS/delivery path.
 */
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, realpath, rm, statfs, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { getHeapStatistics } from "node:v8";
import { afterEach, describe, expect, it } from "vitest";
import { ArtifactIndexStore } from "../src/main/artifactIndexStore";
import { MediaArtifactRegistry } from "../src/main/mediaArtifactRegistry";
import { CompletedActionEvidenceStore } from "../src/main/completedActionEvidence";
import { NativeImaginationPublication } from "../src/main/nativeImaginationPublication";
import { createChatToolObservation } from "../src/main/chatToolObservation";
import { NativeImaginationReceive, NativeImaginationReceiveCleanupPending, nativeImaginationReceiveForecast, retryNativeImaginationReceiveRetirements,
  nativeImaginationObservationPointer, withNativeImaginationPublicationRead, type NativeImaginationReceiveSource } from "../src/main/nativeImaginationReceive";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector } from "../src/main/runtimeResidencyCollector";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "../src/main/managedMemoryInventory";
import { measuredSystemMemory, systemTransferHeadroomBytes } from "../src/main/resourcePlanner";
import { nativeToolInvocationSha256, persistAuthorizedToolIntent } from "../src/main/toolIntentJournal";
import type { InheritedImaginationDelivery } from "../src/main/ultraInheritedImagination";
import type { ActionEvent, ToolExecutionResult } from "../src/shared/types";

const mib = 1024 ** 2, gib = 1024 ** 3;
const hash = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const fixtures: Array<Awaited<ReturnType<typeof fixture>>> = [];
afterEach(async context => {
  for (const f of fixtures.splice(0).reverse()) await f.close(context.task.result?.state !== "fail");
}, 30_000);

async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-native-host-publication-")));
  const startedAt = Date.now(), operations = new Set<Promise<unknown>>();
  const setupCleanup: Array<() => Promise<void>> = [];
  try {
  const brainId = "brain", brain = join(root, brainId), engine = join(brain, "engine");
  await mkdir(join(engine, "artifacts"), { recursive: true });
  const physical = await statfs(root);
  if (physical.bavail * physical.bsize < gib) throw new Error("Actual fixture disk does not cover its test-only1GiB floor.");
  const resources = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
  setupCleanup.push(async () => { resources.close(); });
  resources.selectActiveRuntime(brainId, 8 * mib, 2 * gib);
  const database = new DatabaseSync(resources.ledgerPath);
  setupCleanup.push(async () => { database.close(); });
  // Actual shared-ledger ABI tables normally installed by the Python worker.
  // The fixture installs schema only; it never forges a process/RSS observation.
  database.exec(`CREATE TABLE leases(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,bytes INTEGER NOT NULL,
    state TEXT NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL,committed INTEGER,identity TEXT,path TEXT,
    held INTEGER NOT NULL DEFAULT 0,pool_id TEXT,pool_group TEXT);
    CREATE TABLE files(identity TEXT PRIMARY KEY,bytes INTEGER NOT NULL,path TEXT,pool_group TEXT,physical INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE spill_volumes(device TEXT PRIMARY KEY,physical_group TEXT NOT NULL);
    CREATE TABLE drive_pools(pool_id TEXT PRIMARY KEY,path TEXT UNIQUE,backing_path TEXT,device TEXT,inode TEXT,backing_device TEXT,backing_inode TEXT,physical_group TEXT,rate INTEGER);
    CREATE TABLE drive_limits(owner TEXT,pool_id TEXT,ceiling INTEGER,signature TEXT,PRIMARY KEY(owner,pool_id));
    INSERT INTO policy VALUES('spill_used',0)`);
  const child = spawn(process.execPath, ["-e", "setInterval(()=>{},1000)"], { stdio: ["pipe", "pipe", "pipe"] }) as ChildProcessWithoutNullStreams;
  const closed = new Promise<void>(done => child.once("close", () => done()));
  setupCleanup.push(async () => { if (!child.killed && child.exitCode === null) child.kill("SIGTERM"); await closed; });
  await new Promise<void>((done, fail) => { child.once("spawn", done); child.once("error", fail); });
  let peakRss = 0;
  const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId, processIds: [child.pid!] }],
    familyProcessIds: () => [process.pid, child.pid!], revision: () => 1,
    read: ids => readManagedMemoryInventory(managedMemoryInventoryLaunch({ appPath: process.cwd() }), ids),
    publishOwnerProcessInventory: reading => resources.publishOwnerProcessInventory(reading) });
  resources.setRuntimeResidencyCollector(collect);
  const measure = async () => {
    const residency = await collect(), physical = await measuredSystemMemory(), heap = getHeapStatistics();
    peakRss = Math.max(peakRss, residency.familyResidentBytes);
    if (peakRss > gib) throw new Error("Actual Main/inert-child family exceeded the approved1GiB observed fixture guard.");
    return { residency, ownerMaximumBytes: 2 * gib, freeBytes: systemTransferHeadroomBytes(physical),
      heapAvailableBytes: heap.heap_size_limit - heap.used_heap_size };
  };
  const allLeases = new Set<Awaited<ReturnType<typeof resources.reserveHostReceive>>>();
  const reserve = async (bodyBytes: number, forecast: number) => {
    const lease = await resources.reserveHostReceive(brainId, child.pid!, bodyBytes,
      forecast, measure, () => { if (child.exitCode !== null || child.killed) throw new Error("Actual inert child changed."); });
    allLeases.add(lease); return lease;
  };
  setupCleanup.push(async () => { for (const lease of allLeases) await lease.endAllocationPhase(); });
  let now = Date.parse("2026-11-01T00:00:00Z");
  let admissionChecks = 0;
  const media = new MediaArtifactRegistry(() => brain, () => now);
  const store = new CompletedActionEvidenceStore(engine, brainId, async bytes => {
    admissionChecks++;
    const physical = await measuredSystemMemory(), heap = getHeapStatistics(), disk = await statfs(root);
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > systemTransferHeadroomBytes(physical) ||
        bytes > heap.heap_size_limit - heap.used_heap_size || disk.bavail * disk.bsize < gib)
      throw new Error("Actual fixture transfer/disk resources are unavailable.");
  });
  const executionId = randomUUID(), jobId = randomUUID(), eventId = randomUUID(), turnId = "turn", actionId = "a".repeat(32);
  const args = { modality: "image", organic: true };
  const invocation = { brainId, toolId: "modality.imagine", action: "generate", arguments: { ...args,
    neuralActionId: actionId, chatTurnId: turnId } };
  await persistAuthorizedToolIntent(brain, invocation, { id: executionId, requestId: turnId, startedAt: new Date(now).toISOString(),
    permission: "auto", permissionRevision: "synthetic-approved-policy", nativeEffect: {
      format: "omni-main-native-tool-intent", version: 1, brainId, chatTurnId: turnId, nativeActionId: actionId,
      actionEventId: eventId, invocationSha256: nativeToolInvocationSha256(invocation) } });
  const png = Buffer.from("89504e470d0a1a0a0000000000000000", "hex"); // signature-only SYNTHETIC FS data, not native image quality
  const artifactSha = hash(png), artifactPath = `artifacts/${artifactSha}.png`;
  await writeFile(join(engine, artifactPath), png, { flag: "wx" });
  const nativeResultJson = `{"artifactSha256":"${artifactSha}","mimeType":"image/png","modality":"image","path":"inherited-imagination/${"b".repeat(64)}/${actionId}/artifacts/${artifactSha}.png","score":1.0,"caption":"€𐐀","details":{"tokens":[1,2],"note":"original"}}`;
  const raw = Buffer.from(nativeResultJson, "utf8");
  const delivery: InheritedImaginationDelivery = { format: "omni-ultra-inherited-imagination-delivery", version: 1,
    brainId, inheritedExecutionId: "b".repeat(64), turnId, rootActionId: actionId, sourceBrainId: "original-parent", sourceTurnId: "source-turn",
    sourceActionId: "c".repeat(32), intentSha256: "d".repeat(64), artifactSha256: artifactSha, resultSha256: hash(raw),
    authorizationExecutionId: executionId, jobId, artifactPath, artifactBytes: png.length };
  const receiveSource: NativeImaginationReceiveSource = { brainId, streamId: turnId, neuralActionId: actionId, ownerNonce: "e".repeat(32),
    sourceResultBytes: raw.length, sourceResultSha256: hash(raw), artifactSha256: artifactSha, artifactBytes: png.length };
  const additional = new Set<NativeImaginationReceive>();
  setupCleanup.push(async () => { for (const copy of additional) await copy.abandonUnusedReceive(); });
  const prepareAdditional = async (source: NativeImaginationReceiveSource, beforeBoundary?: () => void) => {
    const lease = await reserve(raw.length, nativeImaginationReceiveForecast(raw.length));
    if (beforeBoundary) {
      const boundary = lease.requireCopyBoundary.bind(lease);
      // SYNTHETIC reentrancy callback around a genuinely issued lease. This
      // neither replaces its registry issuer nor fakes its process observation.
      Object.defineProperty(lease, "requireCopyBoundary", { value: () => { beforeBoundary(); boundary(); } });
    }
    try {
      const copy = NativeImaginationReceive.prepare(source, lease); additional.add(copy); return copy;
    } catch (error) {
      if (error instanceof NativeImaginationReceiveCleanupPending) additional.add(error.receive);
      throw error;
    }
  };
  const receiveLease = await reserve(raw.length, nativeImaginationReceiveForecast(raw.length));
  let receive: NativeImaginationReceive;
  try {
    receive = NativeImaginationReceive.prepare(receiveSource, receiveLease);
  } catch (error) {
    setupCleanup.push(async () => {
      if (error instanceof NativeImaginationReceiveCleanupPending) await error.receive.abandonUnusedReceive();
      else await receiveLease.endAllocationPhase();
    });
    throw error;
  }
  setupCleanup.push(() => receive.abandonUnusedReceive());
  for (let offset = 0; offset < raw.length; offset += 7) receive.append(offset, raw.subarray(offset, offset + 7));
  const output = receive.finish(delivery, brain);
  const withRead = <T>(read: () => Promise<T>) => withNativeImaginationPublicationRead(brainId, delivery,
    bytes => reserve(0, bytes), read);
  const stage = async (sanitized: unknown) => {
    const execution: ToolExecutionResult = { id: executionId, toolId: "modality.imagine", action: "generate", state: "complete",
      dispatchStarted: true, startedAt: new Date(now).toISOString(), finishedAt: new Date(now).toISOString(), output: sanitized };
    const event: ActionEvent = { id: eventId, brainId, neuralActionId: actionId, chatTurnId: turnId,
      action: { kind: "imagine", source: "brain", toolId: "modality.imagine", action: "generate", arguments: args },
      state: "complete", createdAt: new Date(now).toISOString(), updatedAt: new Date(now).toISOString(), execution };
    return store.stage(event, sanitized, undefined, turnId);
  };
  return { root, brain, engine, brainId, resources, database, media, store, receive, delivery, nativeResultJson, output, stage, withRead,
    receiveSource, prepareAdditional, eventId,
    async track<T>(operation: () => Promise<T>): Promise<T> {
      const pending = operation(); operations.add(pending);
      try { return await pending; } finally { operations.delete(pending); }
    },
    finishAdditional(copy: NativeImaginationReceive) {
      for (let offset = 0; offset < raw.length; offset += 7) copy.append(offset, raw.subarray(offset, offset + 7));
      return copy.finish(delivery, brain);
    },
    advance() { now += 10000; },
    async close(verified: boolean) {
      let cleanupAcknowledged = false;
      try {
        // Vitest's deadline does not cancel an async test. Do not kill its
        // actual census child or close the ledger beneath retained work.
        await Promise.allSettled([...operations]);
        await receive.abandonUnusedReceive();
        for (const copy of additional) await copy.abandonUnusedReceive();
        await retryNativeImaginationReceiveRetirements();
        for (const lease of allLeases) await lease.endAllocationPhase();
        media.dispose(); resources.close(); database.close(); cleanupAcknowledged = true;
      } finally {
        if (!child.killed && child.exitCode === null) child.kill("SIGTERM"); await closed;
        process.stderr.write(`NATIVE_HOST_FIXTURE ${JSON.stringify({ root, verified, cleanupAcknowledged, peakRss,
          mainPid: process.pid, inertChildPid: child.pid, admissionChecks, elapsedMs: Date.now() - startedAt,
          syntheticMediaOnly: true, actualProcessReadings: true })}\n`);
        if (verified && cleanupAcknowledged) await rm(root, { recursive: true, force: true });
      }
    } };
  } catch (setupError) {
    const failures: unknown[] = [];
    for (const cleanup of setupCleanup.reverse()) {
      try { await cleanup(); } catch (error) { failures.push(error); }
    }
    process.stderr.write(`NATIVE_HOST_FIXTURE_SETUP_FAILED ${JSON.stringify({ root, cleanupFailures: failures.length,
      preserved: true, syntheticMediaOnly: true })}\n`);
    throw new AggregateError([setupError, ...failures], "Native Main data fixture setup failed; its exact files are preserved.");
  }
}
const make = async () => { const value = await fixture(); fixtures.push(value); return value; };

describe("native host artifact publication (draft Main-only data/RCC controls)", () => {
  it("pins source primitives before a callback mutates the caller descriptor", async () => {
    const f = await make(), caller = { ...f.receiveSource };
    let called = false;
    const copy = await f.prepareAdditional(caller, () => {
      called = true; caller.sourceResultBytes += 1024; caller.sourceResultSha256 = "f".repeat(64); caller.neuralActionId = "f".repeat(32);
    });
    const output = f.finishAdditional(copy);
    expect(called).toBe(true);
    expect(output.nativeResultJson).toBe(f.nativeResultJson);
    expect(nativeImaginationObservationPointer(output)?.delivery).toEqual(f.delivery);
  });
  it("rejects source and observation accessors without evaluating their getter", async () => {
    const f = await make(), source = { ...f.receiveSource };
    let reads = 0;
    Object.defineProperty(source, "sourceResultBytes", { enumerable: true, get() { reads++; return f.receiveSource.sourceResultBytes; } });
    await expect(f.prepareAdditional(source)).rejects.toThrow(/accessor/);
    const output = { ...f.output };
    Object.defineProperty(output, "nativeDelivery", { enumerable: true, get() { reads++; return f.output.nativeDelivery; } });
    expect(() => nativeImaginationObservationPointer(output)).toThrow(/accessor/);
    expect(reads).toBe(0);
  });
  it("seals nested original data and emits only a small actual-receive pointer", async () => {
    const f = await make(), details = f.output.details as { tokens: number[]; note: string };
    expect(Object.isFrozen(details)).toBe(true);
    expect(Object.isFrozen(details.tokens)).toBe(true);
    expect(() => { details.tokens[0] = 99; }).toThrow();
    expect(() => nativeImaginationObservationPointer({ ...f.output, details: { tokens: [99, 2], note: "original" } })).toThrow(/sealed/);
    expect(() => nativeImaginationObservationPointer(JSON.parse(JSON.stringify(f.output)))).toThrow(/actual admitted/);
    expect(() => nativeImaginationObservationPointer({ ...f.output, dataUrl: "data:image/png;base64,unadmitted" })).toThrow(/bounded host projection/);
    const pointer = nativeImaginationObservationPointer(f.output)!;
    expect(pointer).toEqual({ format: "omni-ultra-inherited-imagination-observation", version: 1, delivery: f.delivery });
    expect(Object.keys(pointer).sort()).toEqual(["delivery", "format", "version"]);
    expect(JSON.stringify(pointer)).not.toContain("nativeResultJson");
    expect(JSON.stringify(pointer)).not.toContain("€𐐀");
    expect(nativeImaginationObservationPointer({ ordinary: true })).toBeUndefined();
  });
  it("passes only an admitted native pointer through the bound completed-imagine packet factory", async () => {
    const f = await make(), completedAt = "2026-11-01T00:00:00.000Z";
    const execution: ToolExecutionResult = { id: f.delivery.authorizationExecutionId, toolId: "modality.imagine", action: "generate",
      state: "complete", dispatchStarted: true, startedAt: completedAt, finishedAt: completedAt, output: f.output };
    const event: ActionEvent = { id: f.eventId, brainId: f.brainId, neuralActionId: f.delivery.rootActionId, chatTurnId: f.delivery.turnId,
      action: { kind: "imagine", source: "brain", toolId: "modality.imagine", action: "generate", arguments: { modality: "image", organic: true } },
      state: "complete", createdAt: completedAt, updatedAt: completedAt, execution };
    const forecasts: number[] = [];
    const admit = (bytes: number) => { forecasts.push(bytes); return true; };
    const packet = createChatToolObservation(f.brainId, f.delivery.turnId, event, f.output, admit)!;
    expect(packet).toBeDefined();
    expect(JSON.parse(packet.payloadJson)).toEqual({ outputPresent: true, output: {
      format: "omni-ultra-inherited-imagination-observation", version: 1, delivery: f.delivery } });
    expect(packet.payloadSha256).toBe(hash(packet.payloadJson));
    expect(Buffer.byteLength(packet.payloadJson, "utf8")).toBeLessThan(4096);
    expect(packet.payloadJson).not.toMatch(/nativeResultJson|dataUrl|caption|€𐐀/);
    expect(forecasts).toHaveLength(1);
    expect(forecasts[0]).toBeGreaterThan(Buffer.byteLength(packet.payloadJson, "utf8"));
    expect(forecasts[0]).toBeLessThan(256 * 1024);
    const copied = JSON.parse(JSON.stringify(f.output));
    const copiedEvent = { ...event, execution: { ...execution, output: copied } };
    expect(() => createChatToolObservation(f.brainId, f.delivery.turnId, copiedEvent, copied, admit)).toThrow(/actual admitted/);
    expect(() => createChatToolObservation(f.brainId, f.delivery.turnId, event, { ...f.output }, admit)).toThrow(/execution binding/);
    expect(forecasts).toHaveLength(1); // Refusals precede admission or payload copying.
    process.stderr.write(`NATIVE_HOST_OBSERVATION_PACKET ${JSON.stringify({ payloadBytes: Buffer.byteLength(packet.payloadJson, "utf8"),
      forecastBytes: forecasts[0], payloadSha256: packet.payloadSha256, actualReceiveScope: true, syntheticMediaOnly: true })}\n`);
  });
  it("retains original canonical bytes and reuses exact native index metadata on wrapper retry", async () => {
    const f = await make();
    const first = await f.media.completeJob(f.brainId, f.delivery.jobId, f.output) as Record<string, unknown>;
    const row1 = await ArtifactIndexStore.readCommitted(join(f.engine, "artifacts"), f.brainId, hash(`${f.brainId}:${f.delivery.jobId}`));
    expect(first.nativeResultJson).toBe(f.nativeResultJson);
    expect(first.nativeResultJson).toContain('"score":1.0');
    f.advance();
    await f.media.completeJob(f.brainId, randomUUID(), f.output);
    const row2 = await ArtifactIndexStore.readCommitted(join(f.engine, "artifacts"), f.brainId, hash(`${f.brainId}:${f.delivery.jobId}`));
    expect(row2).toEqual(row1);
    expect(row2?.artifact.relativePath).toBe(f.delivery.artifactPath);
  });
  it("does not issue a Main publication from copied target flags or changed received fields", async () => {
    const f = await make();
    await expect(f.media.completeJob(f.brainId, f.delivery.jobId, JSON.parse(JSON.stringify(f.output)))).rejects.toThrow(/actual admitted/);
    await expect(f.media.completeJob(f.brainId, f.delivery.jobId, { ...f.output, caption: "not original" })).rejects.toThrow(/original received/);
    await expect(NativeImaginationPublication.capture(f.store, "f".repeat(64))).rejects.toThrow();
  });
  it("verifies actual index, artifact, both intent rows and durable evidence before an acknowledgement witness", async () => {
    const f = await make();
    const output = await f.media.completeJob(f.brainId, f.delivery.jobId, f.output);
    const job = await f.stage(output);
    const publication = await f.withRead(() => NativeImaginationPublication.capture(f.store, job.evidenceId));
    expect(publication.delivery).toEqual(f.delivery);
    expect((await f.withRead(() => publication.parameters())).evidenceSha256).toBe(job.evidenceSha256);
    await writeFile(f.store.evidencePath(job.evidenceId), `${await readFile(f.store.evidencePath(job.evidenceId), "utf8")} `);
    await expect(f.withRead(() => publication.parameters())).rejects.toThrow(/immutable body/);
    expect((await f.store.read(job.evidenceId))?.nativeImagination?.state).toBe("pending");
  });
  it("recovers a body-only ACK obligation and does not lose it to a concurrent stale learning save", async () => {
    const f = await make();
    await f.track(async () => {
    const output = await f.media.completeJob(f.brainId, f.delivery.jobId, f.output), job = await f.stage(output);
    await unlink(f.store.jobPath(job.evidenceId));
    const pending = await f.store.pendingNativePublications((_job, read) => f.withRead(read));
    expect(pending).toHaveLength(1);
    expect(pending[0]?.nativeImagination?.delivery).toEqual(f.delivery);
    const stale = { ...pending[0]!, nativeImagination: undefined, attempts: 7 };
    await Promise.all([f.store.noteNativePublicationAttempt(job.evidenceId, f.delivery, true), f.store.save(stale)]);
    const saved = await f.store.read(job.evidenceId);
    expect(saved?.attempts).toBe(7);
    expect(saved?.nativeImagination?.state).toBe("retired");
    });
  }, 30_000);
});
