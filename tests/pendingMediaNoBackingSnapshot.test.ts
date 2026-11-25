/** Real FILE-DATA census/roundtrip only. Dormant operation rows and picker
 * topology are synthetic; no Brain, Source, native registration or .omni
 * workflow is issued or qualified by these controls.
 */
import { createHash } from "node:crypto";
import { lstat, mkdir, mkdtemp, readFile, realpath, rm, statfs } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { expect, it } from "vitest";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { SpillPoolAuthority } from "../src/main/spillPoolAuthority";
import { checkedImaginationAttemptPointer } from "../src/main/ultraInheritedImagination";
import { collectPendingImaginationNamespace, verifyPendingImaginationCensus } from "../src/main/ultraStatePortability";
import { writeMutableFileIsolated } from "../src/main/mutableFileIsolation";
import type { DeviceResourceTopology } from "../src/shared/deviceResources";

const sha = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");

function dormantAttempt() {
  const rootBrainId = "pending-snapshot-test", rootExecutionId = "a".repeat(64), sourceActionId = "b".repeat(32);
  const rootActionId = sha(JSON.stringify(["inherited-new-effect-1", rootBrainId, rootExecutionId, sourceActionId])).slice(0, 32);
  const ref = (kind: string, action: string) => ({ sequence: 1, attentionEpoch: 0,
    sourceRef: `trace:ultra-inherited-imagination-${kind}:${action}`, sourceDigest: "c".repeat(64),
    rowDigest: "d".repeat(64), recordedAt: "synthetic dormant DATA" });
  const authorizationExecutionId = "11111111-2222-4333-8444-555555555555";
  const record = { format: "omni-ultra-inherited-imagination-attempt", version: 1, rootBrainId, rootExecutionId,
    rootTurnId: "test-turn", rootActionId, sourceBrainId: "test-source", sourceTurnId: "test-source-turn", sourceActionId,
    intentSha256: "e".repeat(64), choiceSha256: "f".repeat(64), generationFamilySha256: "1".repeat(64),
    authorizationExecutionId, authorizationIntentSha256: "2".repeat(64),
    operationId: sha(JSON.stringify(["native-inherited-imagination-data-1", rootBrainId, rootExecutionId, rootActionId, authorizationExecutionId])),
    stage: "started", sourceIntentRef: ref("intent", sourceActionId), rootIntentRef: ref("intent", rootActionId) };
  const attempt = { record, sourceRef: ref("attempt", sourceActionId), rootRef: ref("attempt", rootActionId) };
  checkedImaginationAttemptPointer(attempt);
  const declaration = { format: "omni-ultra-native-media-storage-data", version: 1,
    operationId: record.operationId, intentSha256: record.intentSha256, ordinal: 0,
    role: "canvas", state: "reserved", logicalPath: "intermediates/0.activity" };
  // Preserve an incomplete final row too; it is raw DATA, not another step.
  const raw = Buffer.from(JSON.stringify({ ...declaration, state: "planned" }) + "\n" +
    JSON.stringify(declaration) + '\n{"unfinished":');
  return { attempt, record, declaration, raw, namespace: `inherited-imagination/${rootExecutionId}/${rootActionId}` };
}

async function withPreparedAbsence(run: (f: ReturnType<typeof dormantAttempt> & {
  root: string; engine: string; authority: SpillPoolAuthority; db: DatabaseSync; path: string;
}) => Promise<void>) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-pending-no-backing-")));
  let registry: SharedResourceRegistry | undefined, authority: SpillPoolAuthority | undefined, db: DatabaseSync | undefined, succeeded = false;
  try {
    const disk = await statfs(root);
    if (disk.bavail * disk.bsize < 1024 ** 3) throw new Error("Actual test disk is below its 1GiB diagnostic floor.");
    const engine = join(root, "engine"), drive = join(root, "selected-test-directory"), ledger = join(root, "quota.sqlite3");
    await mkdir(engine); await mkdir(drive);
    registry = new SharedResourceRegistry(ledger); authority = new SpillPoolAuthority(ledger); db = new DatabaseSync(ledger);
    const device = await lstat(drive, { bigint: true });
    const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
      measuredAt: "synthetic DATA, not a capacity measurement", platform: "fixture", architecture: "fixture", links: [], warnings: [],
      measurementRequested: false, neuralModelConstructed: false, devices: [{ id: "storage:synthetic-test", label: "test directory",
        kind: "storage", backend: "filesystem", memoryGroupId: "volume:synthetic-test", totalBytes: 0, availableBytes: 0,
        allocatedBytes: null, reservedBytes: null, unifiedMemory: false, nativeComputeSupported: false, poolDirectory: drive,
        filesystemDeviceId: String(device.dev) }] };
    const data = dormantAttempt();
    await authority.selected([drive], topology, data.record.rootBrainId);
    const pool = db.prepare("SELECT pool_id,backing_path FROM drive_pools WHERE path=?").get(drive)!;
    const backing = join(String(pool.backing_path), "3".repeat(32)); await mkdir(backing);
    const parent = await lstat(backing, { bigint: true }), path = join(backing, "4".repeat(32) + ".activity");
    db.prepare("INSERT INTO native_media_data_retention VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)").run("synthetic-token", data.record.rootBrainId,
      data.record.operationId, data.record.intentSha256, data.namespace, 0, "canvas", String(pool.pool_id), path,
      String(parent.dev), String(parent.ino), null, "prepared");
    await writeMutableFileIsolated(join(engine, data.namespace, "pending-files.jsonl"), data.raw);
    await run({ ...data, root, engine, authority, db, path });
    succeeded = true;
  } finally {
    try { await authority?.retirePendingMediaDataReads(); authority?.close(); db?.close(); registry?.close(); }
    catch (error) { succeeded = false; throw error; }
    finally {
      console.info("PENDING_NO_BACKING_TREE", JSON.stringify({ root, retained: !succeeded, neuralAuthority: false }));
      if (succeeded) await rm(root, { recursive: true });
    }
  }
}

it("roundtrips a genuinely witnessed absence as sealed DATA without importing old read authority", () => withPreparedAbsence(async f => {
  const files = new Map<string, string>();
  const census = await collectPendingImaginationNamespace(f.engine, f.attempt, files, { pendingMediaData: f.authority });
  expect(census.generated?.size).toBe(1); expect(census.external?.files).toHaveLength(0);
  const [name, generated] = [...census.generated!][0]!;
  expect(name).toBe(`${f.namespace}/pending-no-backing.${sha(generated.contents)}.json`);
  expect(generated.bytes).toBe(generated.contents.byteLength); expect(generated.sha256).toBe(sha(generated.contents));
  const data = JSON.parse(Buffer.from(generated.contents).toString("utf8"));
  expect(data.storageDataSha256).toBe(sha(f.raw));
  expect(data.entries).toEqual([{ ordinal: 0, role: "canvas", logicalPath: "intermediates/0.activity" }]);
  const local = join(f.root, "local-data-snapshot"); await mkdir(local);
  for (const [relative, source] of files) await writeMutableFileIsolated(join(local, relative), await readFile(source));
  await writeMutableFileIsolated(join(local, name), generated.contents);
  const restoredFiles = new Map<string, string>();
  const restored = await collectPendingImaginationNamespace(local, f.attempt, restoredFiles, {});
  await verifyPendingImaginationCensus(restored); await verifyPendingImaginationCensus(census);
  expect(restored.external).toBeUndefined(); expect(restored.generated).toBeUndefined();
  expect([...restoredFiles.keys()].sort()).toEqual([...files.keys(), name].sort());
  expect(await readFile(join(local, f.namespace, "pending-files.jsonl"))).toEqual(f.raw);
  expect(await readFile(join(f.engine, f.namespace, "pending-files.jsonl"))).toEqual(f.raw);
  await expect(lstat(f.path)).rejects.toMatchObject({ code: "ENOENT" });
  await expect(lstat(join(local, f.namespace, "intermediates/0.activity"))).rejects.toMatchObject({ code: "ENOENT" });
  expect(f.db.prepare("SELECT state,identity FROM native_media_data_retention").get()).toEqual({ state: "prepared", identity: null });
}));

it("does not let historical absence DATA cover a changed or bound storage descriptor", () => withPreparedAbsence(async f => {
  const census = await collectPendingImaginationNamespace(f.engine, f.attempt, new Map(), { pendingMediaData: f.authority });
  const [name, generated] = [...census.generated!][0]!;
  const changed = Buffer.from(JSON.stringify({ ...f.declaration, state: "planned" }) + " \n" + JSON.stringify(f.declaration) + "\n");
  const stale = join(f.root, "stale-data-snapshot");
  await writeMutableFileIsolated(join(stale, f.namespace, "pending-files.jsonl"), changed);
  await writeMutableFileIsolated(join(stale, name), generated.contents);
  await expect(collectPendingImaginationNamespace(stale, f.attempt, new Map(), {})).rejects.toThrow("current installation-local DATA read authority");
  const bound = Buffer.from(JSON.stringify({ ...f.declaration, state: "planned" }) + "\n" +
    JSON.stringify(f.declaration) + "\n" + JSON.stringify({ ...f.declaration, state: "bound" }) + "\n");
  const forged = Buffer.from(JSON.stringify({ ...JSON.parse(Buffer.from(generated.contents).toString("utf8")), storageDataSha256: sha(bound) }) + "\n");
  const boundRoot = join(f.root, "bound-data-snapshot");
  await writeMutableFileIsolated(join(boundRoot, f.namespace, "pending-files.jsonl"), bound);
  await writeMutableFileIsolated(join(boundRoot, dirname(name), `pending-no-backing.${sha(forged)}.json`), forged);
  await expect(collectPendingImaginationNamespace(boundRoot, f.attempt, new Map(), {})).rejects.toThrow("cannot replace a bound/unknown original backing");
  expect(await readFile(join(f.engine, f.namespace, "pending-files.jsonl"))).toEqual(f.raw);
}));
