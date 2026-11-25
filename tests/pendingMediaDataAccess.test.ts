/** Actual local FILE-DATA reader over real temporary files/SQLite.
 * Picker topology and retained-operation rows are synthetic test DATA; this
 * does not issue/qualify a Brain, Source, registration, live effect, physical
 * RCC capacity, native directory dialog or complete archive workflow.
 */
import { createHash } from "node:crypto";
import { lstat, mkdir, mkdtemp, readFile, realpath, rm, statfs, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { expect, it } from "vitest";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { SpillPoolAuthority, PendingMediaDataFile, requireSpillPoolAuthority } from "../src/main/spillPoolAuthority";
import { checkedImaginationAttemptPointer, checkedImaginationStorageData } from "../src/main/ultraInheritedImagination";
import type { DeviceResourceTopology } from "../src/shared/deviceResources";

const sha = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
function attemptData() {
  const rootBrainId = "pending-data-test", rootExecutionId = "a".repeat(64), sourceActionId = "b".repeat(32);
  const rootActionId = sha(JSON.stringify(["inherited-new-effect-1", rootBrainId, rootExecutionId, sourceActionId])).slice(0, 32);
  const ref = (kind: string, action: string) => ({ sequence: 1, attentionEpoch: 0,
    sourceRef: `trace:ultra-inherited-imagination-${kind}:${action}`, sourceDigest: "c".repeat(64),
    rowDigest: "d".repeat(64), recordedAt: "synthetic dormant operation DATA" });
  const authorizationExecutionId = "11111111-2222-4333-8444-555555555555";
  const record = { format: "omni-ultra-inherited-imagination-attempt", version: 1, rootBrainId, rootExecutionId,
    rootTurnId: "test-turn", rootActionId, sourceBrainId: "test-source", sourceTurnId: "test-source-turn", sourceActionId,
    intentSha256: "e".repeat(64), choiceSha256: "f".repeat(64), generationFamilySha256: "1".repeat(64),
    authorizationExecutionId, authorizationIntentSha256: "2".repeat(64),
    operationId: sha(JSON.stringify(["native-inherited-imagination-data-1", rootBrainId, rootExecutionId, rootActionId, authorizationExecutionId])),
    stage: "started", sourceIntentRef: ref("intent", sourceActionId), rootIntentRef: ref("intent", rootActionId) };
  const attempt = { record, sourceRef: ref("attempt", sourceActionId), rootRef: ref("attempt", rootActionId) };
  checkedImaginationAttemptPointer(attempt);
  return { attempt, record, namespace: `inherited-imagination/${rootExecutionId}/${rootActionId}` };
}

async function withStorage(run: (fixture: {
  root: string; engine: string; authority: SpillPoolAuthority; db: DatabaseSync;
  attempt: ReturnType<typeof attemptData>["attempt"]; record: ReturnType<typeof attemptData>["record"];
  declarations: Map<number, ReturnType<typeof checkedImaginationStorageData>>; path: string; raw: Buffer;
}) => Promise<void>, prepared = false) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-pending-media-access-")));
  let registry: SharedResourceRegistry | undefined, authority: SpillPoolAuthority | undefined, db: DatabaseSync | undefined, succeeded = false;
  try {
    const disk = await statfs(root);
    if (disk.bavail * disk.bsize < 1024 ** 3) throw new Error("Actual test disk is below its 1GiB diagnostic floor.");
    const engine = join(root, "engine"), drive = join(root, "selected-test-directory");
    await mkdir(engine); await mkdir(drive);
    const ledger = join(root, "quota.sqlite3"); registry = new SharedResourceRegistry(ledger);
    authority = new SpillPoolAuthority(ledger); db = new DatabaseSync(ledger);
    const device = await lstat(drive, { bigint: true });
    const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
      measuredAt: "synthetic topology DATA; not a physical capacity measurement", platform: "fixture", architecture: "fixture",
      links: [], warnings: [], measurementRequested: false, neuralModelConstructed: false,
      devices: [{ id: "storage:synthetic-test", label: "test directory", kind: "storage", backend: "filesystem",
        memoryGroupId: "volume:synthetic-test", totalBytes: 0, availableBytes: 0, allocatedBytes: null, reservedBytes: null,
        unifiedMemory: false, nativeComputeSupported: false, poolDirectory: drive, filesystemDeviceId: String(device.dev) }] };
    const { attempt, record, namespace } = attemptData();
    await authority.selected([drive], topology, record.rootBrainId); // Actual selection API; synthetic caller, not a native dialog.
    const pool = db.prepare("SELECT pool_id,backing_path FROM drive_pools WHERE path=?").get(drive)!;
    const directory = join(String(pool.backing_path), "3".repeat(32)); await mkdir(directory);
    const path = join(directory, "4".repeat(32) + ".activity"), raw = Buffer.alloc(131079, 93);
    if (!prepared) await writeFile(path, raw);
    const parent = await lstat(directory, { bigint: true });
    const file = prepared ? undefined : await lstat(path, { bigint: true });
    db.prepare("INSERT INTO native_media_data_retention VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)").run("synthetic-token", record.rootBrainId,
      record.operationId, record.intentSha256, namespace, 0, "canvas", String(pool.pool_id), path,
      String(parent.dev), String(parent.ino), file ? `${file.dev}:${file.ino}` : null, prepared ? "prepared" : "bound");
    const declaration = checkedImaginationStorageData({ format: "omni-ultra-native-media-storage-data", version: 1,
      operationId: record.operationId, intentSha256: record.intentSha256, ordinal: 0, role: "canvas",
      state: prepared ? "reserved" : "bound", logicalPath: "intermediates/0.activity" }, attempt);
    await run({ root, engine, authority, db, attempt, record, declarations: new Map([[0, declaration]]), path, raw });
    succeeded = true;
  } finally {
    try { await authority?.retirePendingMediaDataReads(); authority?.close(); db?.close(); registry?.close(); }
    catch (error) { succeeded = false; throw error; }
    finally {
      console.info("PENDING_MEDIA_ACCESS_TREE", JSON.stringify({ root, retained: !succeeded, neuralAuthority: false }));
      if (succeeded) await rm(root, { recursive: true });
    }
  }
}

it("seals and copies exact external bytes through the actual current local reader", () => withStorage(async f => {
  const files = await f.authority.pendingMediaDataFiles(f.engine, f.attempt, f.declarations, new Set(), {});
  expect(files).toHaveLength(1);
  const file = files[0]!;
  expect(file.bytes).toBe(f.raw.length); expect(file.sha256).toBe(sha(f.raw));
  await file.requireCurrent({});
  const target = join(f.root, "independent-data.activity"), admissions: number[] = [];
  await file.copyTo(target, { checkDisk: async bytes => { admissions.push(bytes); } });
  expect(admissions).toEqual([f.raw.length]);
  expect(await readFile(target)).toEqual(f.raw);
  const [source, copied] = await Promise.all([lstat(f.path, { bigint: true }), lstat(target, { bigint: true })]);
  expect(source.dev === copied.dev && source.ino === copied.ino).toBe(false);
  expect(() => new PendingMediaDataFile({}, f.authority, {} as never)).toThrow("no caller issuer");
  expect(() => requireSpillPoolAuthority({ ...f.authority })).toThrow("actual installation-local");
}));

it("refuses a real access revocation during the copy's disk await before creating a destination", () => withStorage(async f => {
  const [file] = await f.authority.pendingMediaDataFiles(f.engine, f.attempt, f.declarations, new Set(), {});
  const target = join(f.root, "must-not-exist.activity");
  await expect(file!.copyTo(target, { checkDisk: async () => {
    f.db.prepare("DELETE FROM drive_access WHERE owner=?").run(f.record.rootBrainId);
  } })).rejects.toThrow("current local picker/access grant");
  await expect(lstat(target)).rejects.toMatchObject({ code: "ENOENT" });
  expect(await readFile(f.path)).toEqual(f.raw);
}));

it("rejects source-byte drift after capture rather than issuing a new seal", () => withStorage(async f => {
  const [file] = await f.authority.pendingMediaDataFiles(f.engine, f.attempt, f.declarations, new Set(), {});
  await writeFile(f.path, Buffer.alloc(f.raw.length, 94));
  await expect(file!.requireCurrent({})).rejects.toThrow("original sealed no-follow");
}));

it("retains an explicit prepared/no-file witness without inventing a zero-byte file", () => withStorage(async f => {
  const files = await f.authority.pendingMediaDataFiles(f.engine, f.attempt, f.declarations, new Set(), {});
  expect(files).toHaveLength(0);
  await f.authority.requirePendingMediaDataFiles(files, {});
  await expect(lstat(f.path)).rejects.toMatchObject({ code: "ENOENT" });
  await writeFile(f.path, "appeared later");
  await expect(f.authority.requirePendingMediaDataFiles(files, {})).rejects.toThrow("appeared after");
}, true));
