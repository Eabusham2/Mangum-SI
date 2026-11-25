/** Only inert fixture bytes/private SQLite custody. No process-memory or brain runtime. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ProcessMemoryWorkspace } from "../src/main/processMemoryWorkspace";
import { captureProcessMemoryWorkspace, mergeProcessMemoryWorkspace, rekeyProcessMemoryWorkspace, safeProcessMemoryWorkspacePath, validateProcessMemoryWorkspace } from "../src/main/processMemoryWorkspacePortability";
import { PROCESS_MEMORY_FORMAT, type ProcessMemoryReceipt } from "../src/shared/processMemory";
import type { ProcessMemorySnapshot } from "../src/shared/processMemoryWorkspace";
import { processMemoryHash } from "../src/main/processMemoryFormat";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { adoptLearningWorkspace, snapshotLearningWorkspace } from "../src/main/learningWorkspacePortability";
import { adoptFullMergeLearningWorkspace } from "../src/main/fullMergeLearningWorkspace";

const roots: string[] = [], services: ProcessMemoryWorkspace[] = [];
afterEach(async () => { for (const service of services.splice(0)) await service.shutdown(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const data = Buffer.from("Synthetic exact memory bytes; ordinary data, not an OS target.");
const fileHash = async (path: string) => createHash("sha256").update(await readFile(path)).digest("hex");
async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-memory-custody-"))); roots.push(root); const source = join(root, "source"); await mkdir(source);
  const adapter = { execute: vi.fn(async (_id: string, action: string, args: Record<string, unknown>, requestId: string): Promise<ProcessMemoryReceipt> => ({
    format: PROCESS_MEMORY_FORMAT, operationId: requestId, operation: action as "regions" | "read", requestSha256: "a".repeat(64), state: "complete", identity: { platform: "linux", pid: 123456, creation: "inert-source", executable: "/not-a-process", executableIdentity: "fixture:1" },
    requestedBytes: action === "read" ? Number(args.length) : 0, transferredBytes: action === "read" ? Number(args.length) : 0, writeMayHaveOccurred: false, retrySafe: true, compareAtomic: false,
    ...(action === "regions" ? { regions: [{ start: "0x1000", end: `0x${(0x1000 + data.length).toString(16)}`, readable: true, writable: true, executable: false }], endOfRegions: true, nextAddress: `0x${(0x1000 + data.length).toString(16)}` } : { dataBase64: data.toString("base64"), dataSha256: processMemoryHash(data) }) })) };
  const instance = (brainRoot: string, owner: string, live = true) => { const service = new ProcessMemoryWorkspace({ brainDirectory: async id => { if (id !== owner) throw new Error("Wrong owner"); return brainRoot; }, adapter,
    assertCurrent: async (_id, signal, kind) => { signal.throwIfAborted(); if (!live && kind === "live") throw new Error("No inherited live memory grant"); }, admit: async () => ({ release: () => undefined }), reserveWrite: async () => undefined }); services.push(service); return service; };
  const service = instance(source, "source"), result = await service.execute("source", "capture", { targetId: "explicit-inert-lease", mode: "partial" }, "capture", new AbortController().signal) as { snapshot: ProcessMemorySnapshot };
  const create = async (name: string) => { const path = join(root, name); await mkdir(path); return path; };
  return { root, source, snapshot: result.snapshot, adapter, service, instance, create };
}
function rows(root: string): ProcessMemorySnapshot[] { const db = new DatabaseSync(sqliteFilename(join(root, "process-memory", "workspace.sqlite3")), { readOnly: true }); try { return db.prepare("SELECT body FROM snapshots ORDER BY id").all().map(row => JSON.parse(String(row.body)) as ProcessMemorySnapshot); } finally { db.close(); } }

describe("DMA exact-value export/import/merge custody", () => {
  it("round-trips the real host archive twice without rewriting sealed originals or carrying live grants", async () => {
    const f = await fixture(), packageRoot = await f.create("package"), destination = await f.create("destination"), secondPackage = await f.create("second-package"), final = await f.create("final");
    const archive = await snapshotLearningWorkspace(f.source, packageRoot, "source"); expect(archive).toBeDefined(); await adoptLearningWorkspace(archive!, destination, "destination");
    await validateProcessMemoryWorkspace(destination, "destination"); const sealed = (await readdir(join(destination, "process-memory", "archives"))).filter(value => value.endsWith(".sqlite3")); expect(sealed).toHaveLength(1);
    const sealedBytes = await readFile(join(destination, "process-memory", "archives", sealed[0]!));
    const again = await snapshotLearningWorkspace(destination, secondPackage, "destination"); await adoptLearningWorkspace(again!, final, "final"); await validateProcessMemoryWorkspace(final, "final");
    expect(await readFile(join(final, "process-memory", "archives", sealed[0]!))).toEqual(sealedBytes); expect(rows(final)[0]).toMatchObject({ brainId: "final", inherited: true, liveAuthority: false });
    const snapshot = rows(final)[0]!, page = (await readdir(join(final, "process-memory", snapshot.id))).find(value => value.endsWith(".data"))!; expect(await readFile(join(final, "process-memory", snapshot.id, page))).toEqual(data);
    const inventory = new DatabaseSync(sqliteFilename(join(again!.root, "inventory.sqlite3")), { readOnly: true }); try { const names = inventory.prepare("SELECT path FROM files WHERE path LIKE 'process-memory/%'").all().map(row => String(row.path)); expect(names).toContain("process-memory/workspace.sqlite3"); expect(names.some(value => value.endsWith("-wal") || value.includes("host-process-access"))).toBe(false); } finally { inventory.close(); }
  });
  it("composes full-merge host custody through the actual parent archive hook without loading native state", async () => {
    const f = await fixture(), b = await f.create("b"), target = await f.create("target"); await captureProcessMemoryWorkspace(f.source, b, "source"); await rekeyProcessMemoryWorkspace(b, "source", "b");
    const db = new DatabaseSync(sqliteFilename(join(b, "process-memory", "workspace.sqlite3"))); try { db.exec("UPDATE segments SET name='Other parent grouping',revision=1"); } finally { db.close(); }
    await snapshotLearningWorkspace(f.source, join(f.source, "portable-learning-workspace"), "source"); await snapshotLearningWorkspace(b, join(b, "portable-learning-workspace"), "b");
    await mkdir(join(target, "engine")); await writeFile(join(target, "engine", "brain.json"), JSON.stringify({ connected_executions: { entries: [] } }));
    await adoptFullMergeLearningWorkspace({ targetBrainId: "target", targetDirectory: target, request: {} as never,
      parents: [{ brainId: "source", name: "source", generationSha256: "a".repeat(64), ancestry: [] }, { brainId: "b", name: "b", generationSha256: "b".repeat(64), ancestry: [] }],
      files: () => [], blobPath: () => { throw new Error("No native blob used"); }, materializeParent: async id => id === "source" ? f.source : b, checkpoint: async () => undefined, reserve: async () => undefined });
    await validateProcessMemoryWorkspace(target, "target"); expect(rows(target)).toHaveLength(2); expect(rows(target).every(row => row.inherited && !row.liveAuthority)).toBe(true);
    expect(f.adapter.execute.mock.calls.filter(call => call[1] === "read")).toHaveLength(1);
  });
  it("captures committed WAL plus every raw page, seals the exact original and rekeys only a dormant destination projection", async () => {
    const f = await fixture(), destination = await f.create("destination"), db = new DatabaseSync(sqliteFilename(join(f.source, "process-memory", "workspace.sqlite3")));
    try { db.exec("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0"); db.prepare("UPDATE segments SET name='WAL-only name',revision=1 WHERE snapshot_id=?").run(f.snapshot.id);
      const captured = await captureProcessMemoryWorkspace(f.source, destination, "source"); expect([...captured.keys()]).toContain("process-memory/workspace.sqlite3");
    } finally { db.close(); }
    const originalDb = new DatabaseSync(sqliteFilename(join(destination, "process-memory", "workspace.sqlite3")), { readOnly: true }); let originalBody: string;
    try { originalBody = String(originalDb.prepare("SELECT body FROM snapshots").get()!.body); } finally { originalDb.close(); }
    await rekeyProcessMemoryWorkspace(destination, "source", "destination");
    const snapshot = rows(destination)[0]!, original = snapshot.custody![0]!.workspaceSha256;
    expect(snapshot).toMatchObject({ brainId: "destination", inherited: true, liveAuthority: false, freshness: "source-time-immutable", custody: [{ brainId: "source", workspaceSha256: original, snapshotId: f.snapshot.id, contentSha256: f.snapshot.contentSha256 }] });
    expect(snapshot.contentSha256).not.toBe(f.snapshot.contentSha256); const archive = join(destination, "process-memory", "archives", `${original}.sqlite3`); expect(await fileHash(archive)).toBe(original);
    const old = new DatabaseSync(sqliteFilename(archive), { readOnly: true }); try { expect(String(old.prepare("SELECT body FROM snapshots").get()!.body)).toBe(originalBody!); expect(JSON.parse(originalBody!).brainId).toBe("source"); expect(old.prepare("SELECT name FROM segments").get()!.name).toBe("WAL-only name"); } finally { old.close(); }
    await validateProcessMemoryWorkspace(destination, "destination"); const calls = f.adapter.execute.mock.calls.length, reviewer = f.instance(destination, "destination", false);
    expect(await reviewer.execute("destination", "read-snapshot", { snapshotId: snapshot.id, segmentId: "section-0", length: data.length, type: "utf8" }, "review", new AbortController().signal)).toMatchObject({ values: data.toString(), liveAuthority: false });
    expect(f.adapter.execute).toHaveBeenCalledTimes(calls); await expect(reviewer.execute("destination", "capture", { targetId: "old-lease" }, "no-grant", new AbortController().signal)).rejects.toThrow(/No inherited/);
    const bytes = await fileHash(join(destination, "process-memory", "workspace.sqlite3")); await rekeyProcessMemoryWorkspace(destination, "source", "destination"); expect(await fileHash(join(destination, "process-memory", "workspace.sqlite3"))).toBe(bytes);
  });
  it("merges every distinct annotation variant, deduplicates proven identical ancestry and never modifies the source parents", async () => {
    const f = await fixture(), a = await f.create("a"), b = await f.create("b"), target = await f.create("owner");
    await captureProcessMemoryWorkspace(f.source, a, "source"); await captureProcessMemoryWorkspace(f.source, b, "source");
    await rekeyProcessMemoryWorkspace(a, "source", "owner"); await rekeyProcessMemoryWorkspace(b, "source", "owner");
    const db = new DatabaseSync(sqliteFilename(join(b, "process-memory", "workspace.sqlite3"))); try { db.prepare("UPDATE segments SET name='Distinct parent interpretation',revision=1").run(); } finally { db.close(); }
    const beforeA = await fileHash(join(a, "process-memory", "workspace.sqlite3")), beforeB = await fileHash(join(b, "process-memory", "workspace.sqlite3"));
    await mergeProcessMemoryWorkspace(a, target, "owner"); await mergeProcessMemoryWorkspace(b, target, "owner"); expect(rows(target)).toHaveLength(2);
    await mergeProcessMemoryWorkspace(a, target, "owner"); await mergeProcessMemoryWorkspace(b, target, "owner"); expect(rows(target)).toHaveLength(2);
    expect(await fileHash(join(a, "process-memory", "workspace.sqlite3"))).toBe(beforeA); expect(await fileHash(join(b, "process-memory", "workspace.sqlite3"))).toBe(beforeB);
    await validateProcessMemoryWorkspace(target, "owner"); for (const snapshot of rows(target)) { const file = (await readdir(join(target, "process-memory", snapshot.id))).find(value => value.endsWith(".data"))!; expect(await readFile(join(target, "process-memory", snapshot.id, file))).toEqual(data); expect(snapshot.liveAuthority).toBe(false); }
  });
  it("fails closed on altered raw bytes, missing archives, extra operational schema and filesystem links", async () => {
    const f = await fixture(), destination = await f.create("destination"); await captureProcessMemoryWorkspace(f.source, destination, "source"); await rekeyProcessMemoryWorkspace(destination, "source", "destination");
    const snapshot = rows(destination)[0]!, pageDirectory = join(destination, "process-memory", snapshot.id), page = (await readdir(pageDirectory)).find(value => value.endsWith(".data"))!;
    await writeFile(join(pageDirectory, page), Buffer.alloc(data.length)); await expect(validateProcessMemoryWorkspace(destination, "destination")).rejects.toThrow(/bytes\/hash/);
    const unsafe = await f.create("unsafe"); await symlink(join(f.source, "process-memory"), join(unsafe, "process-memory")); await expect(validateProcessMemoryWorkspace(unsafe, "source")).rejects.toThrow(/links|link/);
    const db = new DatabaseSync(sqliteFilename(join(f.source, "process-memory", "workspace.sqlite3"))); try { db.exec("CREATE TABLE live_context_grants(token TEXT)"); } finally { db.close(); }
    await expect(validateProcessMemoryWorkspace(f.source, "source")).rejects.toThrow(/unsupported schema/);
    expect(safeProcessMemoryWorkspacePath("process-memory/workspace.sqlite3")).toBe(true); expect(safeProcessMemoryWorkspacePath("process-memory/archives/" + "a".repeat(64) + ".sqlite3")).toBe(true);
    expect(safeProcessMemoryWorkspacePath("process-memory/../secrets.json")).toBe(false); expect(safeProcessMemoryWorkspacePath("process-memory/workspace.sqlite3-wal")).toBe(false);
  });
});
