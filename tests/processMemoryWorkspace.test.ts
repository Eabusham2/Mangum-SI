/** Exact small fixture bytes and SQLite only. No OS process, model or neural work. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PROCESS_MEMORY_FORMAT, PROCESS_MEMORY_MAX_BYTES, type ProcessMemoryReceipt } from "../src/shared/processMemory";
import type { ProcessMemoryContextResult, ProcessMemoryExactContextProof, ProcessMemorySnapshot } from "../src/shared/processMemoryWorkspace";
import { processMemoryWorkspaceSchemas, PROCESS_MEMORY_WORKSPACE_ACTIONS } from "../src/shared/processMemoryWorkspace";
import { ProcessMemoryWorkspace, type ProcessMemoryWorkspaceDependencies, type ProcessMemoryExactContextSource, ProcessMemoryWorkspaceError } from "../src/main/processMemoryWorkspace";
import { ProcessMemoryOperationError } from "../src/main/processMemoryBridge";
import { processMemoryHash } from "../src/main/processMemoryFormat";
import { sqliteFilename } from "../src/main/sqliteFilename";

const roots: string[] = [], instances: ProcessMemoryWorkspace[] = [];
afterEach(async () => { for (const instance of instances.splice(0)) await instance.shutdown(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const identity = { platform: "linux" as const, pid: 123456, creation: "synthetic-incarnation", executable: "/inert-fixture/not-a-process", executableIdentity: "fixture:1" };
async function fixture(extra: Partial<ProcessMemoryWorkspaceDependencies> = {}) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-memory-workspace-"))); roots.push(root); const brain = join(root, "brain"); await mkdir(brain);
  const data = Buffer.alloc(PROCESS_MEMORY_MAX_BYTES + 64, 0x5a); data.writeBigUInt64LE(18446744073709551615n); data.write("MAGIC", PROCESS_MEMORY_MAX_BYTES - 2); data.write("MAGIC", PROCESS_MEMORY_MAX_BYTES + 20);
  const state = { live: true, retained: true, changedIdentity: false, denied: false, partial: false, revokeAfterRead: false, writes: 0, leases: 0 };
  const writes = new Map<string, string>();
  const execute = vi.fn(async (_brain: string, action: string, args: Record<string, unknown>, requestId: string): Promise<ProcessMemoryReceipt> => {
    const actual = state.changedIdentity ? { ...identity, creation: "different-incarnation" } : identity;
    const receipt: ProcessMemoryReceipt = { format: PROCESS_MEMORY_FORMAT, operationId: requestId, operation: action as "regions" | "read" | "write", requestSha256: "a".repeat(64),
      state: state.denied ? "protected" : "complete", identity: actual, requestedBytes: Number(args.length ?? (args.dataBase64 ? Buffer.from(String(args.dataBase64), "base64").length : 0)), transferredBytes: 0, writeMayHaveOccurred: false, retrySafe: true, compareAtomic: false };
    if (state.denied) return { ...receipt, error: "Synthetic protected target", osCode: 5 };
    if (action === "regions") return { ...receipt, regions: [{ start: "0x1000", end: `0x${(0x1000 + data.length).toString(16)}`, readable: true, writable: true, executable: false },
      { start: "0x200000", end: "0x201000", readable: false, writable: false, executable: false }].slice(0, Number(args.limit ?? 200)), endOfRegions: Number(args.limit ?? 200) > 1, nextAddress: "0x201000" };
    const offset = Number(BigInt(String(args.address)) - 0x1000n);
    if (action === "read") {
      const count = state.partial ? Math.max(1, Math.floor(Number(args.length) / 2)) : Number(args.length), bytes = data.subarray(offset, offset + count);
      if (state.revokeAfterRead) state.live = false;
      return { ...receipt, state: state.partial ? "partial" : "complete", transferredBytes: bytes.length, dataBase64: bytes.toString("base64"), dataSha256: processMemoryHash(bytes), ...(state.partial ? { error: "Synthetic short read" } : {}) };
    }
    if (action === "write") {
      const bytes = Buffer.from(String(args.dataBase64), "base64"), before = data.subarray(offset, offset + bytes.length);
      if (writes.has(requestId)) throw new Error("The native fixture write was not repeated");
      if (processMemoryHash(before) !== args.expectedBeforeSha256) throw new ProcessMemoryOperationError("Synthetic preimage mismatch", { ...receipt, state: "preimage-mismatch" });
      writes.set(requestId, String(args.dataBase64)); bytes.copy(data, offset); state.writes++; return { ...receipt, transferredBytes: bytes.length, writeMayHaveOccurred: true, retrySafe: false, beforeSha256: String(args.expectedBeforeSha256), afterSha256: processMemoryHash(bytes) };
    }
    throw new Error("Unexpected inert operation");
  });
  const dependencies: ProcessMemoryWorkspaceDependencies = { brainDirectory: async id => { if (id !== "brain") throw new Error("Wrong owner"); return brain; }, adapter: { execute },
    assertCurrent: async (_id, signal, kind) => { signal.throwIfAborted(); if (!(kind === "live" ? state.live : state.retained)) throw new Error("Synthetic current authority revoked"); },
    admit: vi.fn(async () => { state.leases++; let released = false; return { release: () => { if (released) throw new Error("Double release"); released = true; state.leases--; } }; }), reserveWrite: vi.fn(async () => undefined), ...extra };
  const service = new ProcessMemoryWorkspace(dependencies); instances.push(service); let request = 0;
  const run = (action: string, args: Record<string, unknown>, requestId = `request-${request++}`) => service.execute("brain", action, args, requestId, new AbortController().signal);
  const capture = (mode: "auto" | "full" | "partial" = "partial", id?: string) => run("capture", { targetId: "explicit-fixture-target", mode }, id) as Promise<{ snapshot: ProcessMemorySnapshot; context: ProcessMemoryContextResult }>;
  return { root, brain, data, state, execute, dependencies, service, run, capture };
}
async function proof(source: ProcessMemoryExactContextSource, remaining?: number): Promise<ProcessMemoryExactContextProof> {
  const digest = createHash("sha256"); let bytes = 0; for await (const record of source.records()) { digest.update(record); bytes += Buffer.byteLength(record); }
  return { receiver: "native-exact-context-v1", state: "admitted", requestId: source.requestId, snapshotId: source.snapshotId, snapshotSha256: source.snapshotSha256,
    encodedBytes: bytes, requiredTokens: bytes + 2, remainingTokens: remaining ?? bytes + 2, contextRevision: "synthetic-current-context-1", exactValues: true, encodingSha256: digest.digest("hex") };
}

describe("exact-value DMA workspace, not real process or trained capability proof", () => {
  it("rechecks retained authority after the final resource-release await before delivering exact values", async () => {
    let revoke = false, fixtureState: Awaited<ReturnType<typeof fixture>> | undefined;
    const f = await fixture({ admit: async (_id, _bytes, purpose) => ({ release: async () => { if (revoke && purpose === "DMA workspace index/cache") fixtureState!.state.retained = false; } }) }); fixtureState = f;
    const { snapshot } = await f.capture(); revoke = true;
    await expect(f.run("read-snapshot", { snapshotId: snapshot.id, segmentId: "section-0", length: 8, type: "u64le" })).rejects.toMatchObject({ output: { state: "cancelled", noValuesDelivered: true, automaticRetry: false } });
  });
  it("strips partial-error bytes too when live authority retires during capture cleanup", async () => {
    let state: Awaited<ReturnType<typeof fixture>> | undefined;
    const f = await fixture({ admit: async (_id, _bytes, purpose) => ({ release: async () => { if (purpose === "native DMA capture transfer") state!.state.live = false; } }) }); state = f; f.state.partial = true;
    let output: Record<string, unknown> | undefined; try { await f.capture(); } catch (error) { output = (error as ProcessMemoryWorkspaceError).output as Record<string, unknown>; }
    expect(output).toMatchObject({ noValuesDelivered: true, sourceOutcome: { state: "partial", dataSha256: expect.any(String) } }); expect(output!.sourceOutcome).not.toHaveProperty("dataBase64");
  });
  it("projects a crash-left capture as partial exact committed evidence without resuming reads or claiming full context", async () => {
    const f = await fixture(), { snapshot } = await f.capture(), db = new DatabaseSync(sqliteFilename(join(f.brain, "process-memory", "workspace.sqlite3")));
    try { const row = JSON.parse(String(db.prepare("SELECT body FROM snapshots WHERE id=?").get(snapshot.id)!.body)); Object.assign(row, { state: "capturing", capturedBytes: 0, expectedBytes: 0, pageCount: 0, segmentCount: 0 }); delete row.contentSha256; db.prepare("UPDATE snapshots SET body=? WHERE id=?").run(JSON.stringify(row), snapshot.id); } finally { db.close(); }
    const calls = f.execute.mock.calls.length;
    expect(await f.run("snapshot", { snapshotId: snapshot.id })).toMatchObject({ snapshot: { state: "partial", capturedBytes: f.data.length, expectedBytes: f.data.length, pageCount: 2, segmentCount: 1 } });
    expect(await f.run("read-snapshot", { snapshotId: snapshot.id, segmentId: "section-0", length: 8, type: "u64le" })).toMatchObject({ values: ["18446744073709551615"] });
    await expect(f.run("context", { snapshotId: snapshot.id, mode: "full" })).rejects.toThrow(/every requested byte/); expect(f.execute).toHaveBeenCalledTimes(calls); expect(f.state.leases).toBe(0);
  });
  it("captures all enumerated readable bytes in bounded exact pages and never implies physical, atomic or live RAM", async () => {
    const f = await fixture(), captured = await f.capture("auto", "capture-once");
    expect(captured.snapshot).toMatchObject({ state: "complete", expectedBytes: f.data.length, capturedBytes: f.data.length, segmentCount: 1, pageCount: 2, excludedRegions: 1, atomicSnapshot: false, freshness: "source-time-immutable", liveAuthority: false });
    expect(captured.context).toMatchObject({ mode: "segmented", state: "unavailable" }); expect(captured.snapshot.contentSha256).toMatch(/^[a-f0-9]{64}$/);
    expect(f.execute.mock.calls.filter(call => call[1] === "read").map(call => call[2].length)).toEqual([PROCESS_MEMORY_MAX_BYTES, 64]);
    const calls = f.execute.mock.calls.length; expect(await f.capture("auto", "capture-once")).toMatchObject({ context: { mode: "segmented", state: "not-requested" } }); expect(f.execute).toHaveBeenCalledTimes(calls); expect(f.state.leases).toBe(0);
  });
  it("preserves exact typed values, user names/groups, source bytes and scoped deterministic analysis", async () => {
    const f = await fixture(), { snapshot } = await f.capture();
    const initial = await f.run("read-snapshot", { snapshotId: snapshot.id, segmentId: "section-0", offset: 0, length: 8, type: "u64le" }) as { values: string[] }; expect(initial.values).toEqual(["18446744073709551615"]);
    const named = await f.run("name", { snapshotId: snapshot.id, segmentId: "section-0", name: "Candidate inventory", expectedRevision: 0 }); expect(named).toMatchObject({ name: "Candidate inventory", revision: 1 });
    await expect(f.run("name", { snapshotId: snapshot.id, segmentId: "section-0", name: "Stale", expectedRevision: 0 })).rejects.toThrow(/revision/);
    expect(await f.run("group", { snapshotId: snapshot.id, groupId: "inventory", operation: "set", segmentIds: ["section-0"], name: "User-named evidence", expectedRevision: 0 })).toMatchObject({ revision: 1, segmentIds: ["section-0"] });
    expect(await f.run("analyze", { snapshotId: snapshot.id, groupId: "inventory" })).toMatchObject({ contentSha256: snapshot.contentSha256, examinedBytes: f.data.length, expectedBytes: f.data.length, coverageComplete: true, semanticMeaningInferred: false });
    f.data.fill(0, 0, 8); const old = await f.run("read-snapshot", { snapshotId: snapshot.id, segmentId: "section-0", length: 8, type: "u64le" }); expect(old).toMatchObject({ values: ["18446744073709551615"], freshness: "source-time-immutable" }); expect(f.state.leases).toBe(0);
  });
  it("finds patterns across transfer boundaries and resumes exact paged/group-bound search without duplicates", async () => {
    const f = await fixture(), { snapshot } = await f.capture(), args = { snapshotId: snapshot.id, pattern: { type: "utf8", value: "MAGIC" }, limit: 1 };
    const first = await f.run("search", args) as { matches: Array<{ offset: number }>; nextAfter: string }; expect(first.matches.map(value => value.offset)).toEqual([PROCESS_MEMORY_MAX_BYTES - 2]);
    const second = await f.run("search", { ...args, after: first.nextAfter }) as { matches: Array<{ offset: number }>; nextAfter: string }; expect(second.matches.map(value => value.offset)).toEqual([PROCESS_MEMORY_MAX_BYTES + 20]);
    expect(await f.run("search", { ...args, after: second.nextAfter })).toMatchObject({ matches: [], complete: true });
    await expect(f.run("search", { ...args, pattern: { type: "utf8", value: "DIFFERENT" }, after: first.nextAfter })).rejects.toThrow(/different bytes, pattern or group revision/); expect(f.state.leases).toBe(0);
  });
  it("requires full capture and complete actual receiver consumption/capacity, never an arbitrary 100m threshold", async () => {
    const f = await fixture({ exactContext: async (_brain, source) => proof(source) }); const captured = await f.capture("full");
    expect(captured.context).toMatchObject({ mode: "full", state: "admitted", snapshotSha256: captured.snapshot.contentSha256, contextRevision: "synthetic-current-context-1" });
    expect(captured.context.encodedBytes).toBeGreaterThan(f.data.length); expect(captured.context.requiredTokens).toBe(captured.context.remainingTokens); expect(captured.context.requiredTokens).toBeLessThan(100_000_000); expect(f.state.leases).toBe(0);
    f.dependencies.exactContext = async (_brain, source) => ({ receiver: "native-exact-context-v1", state: "insufficient-context", requestId: source.requestId, snapshotId: source.snapshotId, snapshotSha256: source.snapshotSha256,
      encodedBytes: source.encodedBytes, requiredTokens: source.encodedBytes + 2, remainingTokens: source.encodedBytes + 1, contextRevision: "synthetic-smaller-current-context", exactValues: false });
    expect(await f.run("context", { snapshotId: captured.snapshot.id, mode: "auto" })).toMatchObject({ mode: "segmented", state: "insufficient-context" });
    await expect(f.run("context", { snapshotId: captured.snapshot.id, mode: "full" })).rejects.toMatchObject({ output: { snapshot: { state: "complete" }, context: { mode: "segmented", state: "insufficient-context" } } });
  });
  it("rejects an echo-only full claim and releases a partially consumed context iterator", async () => {
    const f = await fixture({ exactContext: async (_brain, source) => ({ receiver: "native-exact-context-v1", state: "admitted", requestId: source.requestId, snapshotId: source.snapshotId, snapshotSha256: source.snapshotSha256,
      encodedBytes: source.encodedBytes, requiredTokens: 0, remainingTokens: 100000000, contextRevision: "not-actually-consumed", exactValues: true, encodingSha256: "a".repeat(64) }) });
    await expect(f.capture("full")).rejects.toThrow(/not completely consumed/); expect(f.state.leases).toBe(0);
    const snapshots = await f.run("snapshots", {}) as { snapshots: ProcessMemorySnapshot[] }; const snapshot = snapshots.snapshots[0]!;
    f.dependencies.exactContext = async (_brain, source) => { const stream = source.records()[Symbol.asyncIterator](); await stream.next(); await stream.next(); throw new Error("Synthetic receiver stopped mid-stream"); };
    await expect(f.run("context", { snapshotId: snapshot.id, mode: "full" })).rejects.toThrow(/stopped mid-stream/); expect(f.state.leases).toBe(0);
  });
  it("refuses unavailable full mode honestly while retaining a complete inspectable snapshot", async () => {
    const f = await fixture(); await expect(f.capture("full")).rejects.toMatchObject({ output: { snapshot: { state: "complete" }, context: { mode: "segmented", state: "unavailable" } } });
    expect(await f.run("snapshots", {})).toMatchObject({ snapshots: [{ state: "complete" }], liveAuthority: false }); expect(f.state.leases).toBe(0);
  });
  it("preserves protected/partial outcomes and never promotes incomplete data to full", async () => {
    const denied = await fixture(); denied.state.denied = true; await expect(denied.capture("full")).rejects.toMatchObject({ output: { snapshot: { state: "partial", capturedBytes: 0 }, sourceOutcome: { state: "protected", osCode: 5 } } });
    const f = await fixture(); f.state.partial = true; let captured: ProcessMemorySnapshot | undefined;
    try { await f.capture("full"); } catch (error) { captured = ((error as ProcessMemoryWorkspaceError).output as { snapshot: ProcessMemorySnapshot }).snapshot; }
    expect(captured).toMatchObject({ state: "partial", capturedBytes: PROCESS_MEMORY_MAX_BYTES / 2 });
    expect(await f.run("read-snapshot", { snapshotId: captured!.id, segmentId: "section-0", length: 8, type: "hex" })).toMatchObject({ values: "ffffffffffffffff" });
    await expect(f.run("context", { snapshotId: captured!.id, mode: "full" })).rejects.toThrow(/every requested byte/); expect(f.state.leases).toBe(0); expect(denied.state.leases).toBe(0);
  });
  it("routes changes through a fresh exact target and native preimage/no-replay path, leaving saved bytes immutable", async () => {
    const f = await fixture(), { snapshot } = await f.capture(), preimage = processMemoryHash(f.data.subarray(0, 4)), args = { snapshotId: snapshot.id, segmentId: "section-0", targetId: "explicit-fresh-lease", offset: 0, dataBase64: "V1hZWg==", expectedBeforeSha256: preimage };
    await expect(f.run("write-snapshot", { ...args, expectedBeforeSha256: "b".repeat(64) })).rejects.toThrow(/approved preimage/); expect(f.state.writes).toBe(0);
    f.state.changedIdentity = true; await expect(f.run("write-snapshot", args)).rejects.toThrow(/not the saved process incarnation/); expect(f.state.writes).toBe(0); f.state.changedIdentity = false;
    expect(await f.run("write-snapshot", args, "write-once")).toMatchObject({ writeMayHaveOccurred: true, retrySafe: false });
    await expect(f.run("write-snapshot", args, "write-once")).rejects.toThrow(/not repeated/); expect(f.state.writes).toBe(1);
    expect(await f.run("read-snapshot", { snapshotId: snapshot.id, segmentId: "section-0", length: 4, type: "hex" })).toMatchObject({ values: "ffffffff" }); expect(f.state.leases).toBe(0);
  });
  it("blocks revoked byte disclosure and corrupted retained pages, and declares only exact structured actions", async () => {
    const revoked = await fixture(); revoked.state.revokeAfterRead = true; await expect(revoked.capture()).rejects.toMatchObject({ output: { snapshot: { state: "partial", capturedBytes: 0 } } }); expect(revoked.state.leases).toBe(0);
    const f = await fixture(), { snapshot } = await f.capture(), directory = join(f.brain, "process-memory", snapshot.id), file = (await readdir(directory)).find(value => value.startsWith("0-"))!; await writeFile(join(directory, file), Buffer.alloc(PROCESS_MEMORY_MAX_BYTES, 0));
    await expect(f.run("read-snapshot", { snapshotId: snapshot.id, segmentId: "section-0", length: 8 })).rejects.toThrow(/checksum/); expect(f.state.leases).toBe(0);
    expect(Object.keys(processMemoryWorkspaceSchemas())).toEqual([...PROCESS_MEMORY_WORKSPACE_ACTIONS]); for (const schema of Object.values(processMemoryWorkspaceSchemas())) expect(schema.additionalProperties).toBe(false);
  });
});
