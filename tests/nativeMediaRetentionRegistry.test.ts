/** Main's actual SQLite DATA-retention/schema boundary only.
 * Rows are intentionally synthetic accounting DATA, not allocations, drive
 * grants, live registrations, Source/model or original-operation authority.
 */
import { createHash } from "node:crypto";
import { mkdtemp, realpath, rm, statfs } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { expect, it } from "vitest";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";

const owner = "11111111-2222-4333-8444-555555555555";
type DataGuards = {
  nativeMediaRetainsToken(token: string): boolean;
  nativeMediaRetainsIdentity(identity: string): boolean;
  requireRepositoryAgentRemovalRows(row: Record<string, unknown>, aliases: Record<string, unknown>[]): void;
};
async function withRegistry(run: (registry: SharedResourceRegistry, db: DatabaseSync, path: string) => Promise<void>) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-native-media-registry-"))), path = join(root, "quota.sqlite3");
  let registry: SharedResourceRegistry | undefined, db: DatabaseSync | undefined, succeeded = false;
  try {
    const space = await statfs(root);
    if (space.bavail * space.bsize < 1024 ** 3) throw new Error("Actual test disk is below the 1GiB diagnostic floor.");
    registry = new SharedResourceRegistry(path);
    db = new DatabaseSync(path);
    await run(registry, db, path);
    succeeded = true;
  } finally {
    try { db?.close(); registry?.close(); }
    catch (error) { succeeded = false; throw error; }
    finally {
      console.info("NATIVE_MEDIA_REGISTRY_TREE", JSON.stringify({ root, retained: !succeeded, neuralAuthority: false }));
      if (succeeded) await rm(root, { recursive: true });
    }
  }
}
function insertData(db: DatabaseSync, token: string, identity: string | null, state = "prepared") {
  db.prepare("INSERT INTO native_media_data_retention VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)").run(token, owner,
    "a".repeat(64), "b".repeat(64), `inherited-imagination/${"c".repeat(64)}/${"d".repeat(32)}`,
    0, "synthetic-file-data", null, "/synthetic/not-opened.activity", "1", "2", identity, state);
}

it("creates the shared closed DATA schema without foreign-key deletion or runtime authority", () => withRegistry(async (registry, db) => {
  const fields = db.prepare("PRAGMA table_info(native_media_data_retention)").all();
  expect(fields.map(row => row.name)).toEqual(["token", "owner", "operation_id", "intent_sha256", "namespace", "ordinal",
    "role", "pool_id", "path", "directory_dev", "directory_ino", "identity", "state"]);
  expect(db.prepare("PRAGMA foreign_key_list(native_media_data_retention)").all()).toEqual([]);
  expect(db.prepare("PRAGMA index_list(native_media_data_retention)").all().map(row => row.name))
    .toEqual(expect.arrayContaining(["native_media_retention_identity", "native_media_retention_owner_op"]));
  insertData(db, "data-only", null);
  expect(registry.activeRuntimeEpoch(owner)).toBeUndefined();
  expect(registry.status().globalRamCeilingBytes).toBeNull();
  expect(() => insertData(db, "wrong-state", null, "live-permission")).toThrow();
}));

it("preserves pending DATA across saved-owner removal and a real registry restart", () => withRegistry(async (registry, db, path) => {
  registry.observeSaved(owner, 1048576);
  insertData(db, "retained-token", "1:3", "bound");
  const original = db.prepare("SELECT * FROM native_media_data_retention").all();
  registry.beginRuntimeSession();
  registry.reconcileSavedOwners([]);
  registry.observeRemoved(owner);
  expect(db.prepare("SELECT * FROM native_media_data_retention").all()).toEqual(original);
  expect(db.prepare("SELECT * FROM owners WHERE owner=?").get(owner)).toBeUndefined();
  registry.close(); // Close the actual original registry before its new session.
  const reopened = new SharedResourceRegistry(path);
  try {
    reopened.beginRuntimeSession();
    expect(db.prepare("SELECT * FROM native_media_data_retention").all()).toEqual(original);
    expect(reopened.activeRuntimeEpoch(owner)).toBeUndefined();
  } finally { reopened.close(); }
}));

it("keeps exact token/inode protection even for malformed DATA without granting anything", () => withRegistry(async (registry, db) => {
  // Corrupt or older incomplete DATA must not be interpreted as permission,
  // but uncertainty is not grounds for deleting its referenced bytes.
  db.exec("PRAGMA ignore_check_constraints=ON");
  insertData(db, "uncertain-token", "1:4", "uncertain-corrupt-data");
  db.exec("PRAGMA ignore_check_constraints=OFF");
  const guard = registry as unknown as DataGuards;
  expect(guard.nativeMediaRetainsToken("uncertain-token")).toBe(true);
  expect(guard.nativeMediaRetainsIdentity("1:4")).toBe(true);
  expect(guard.nativeMediaRetainsToken("foreign-token")).toBe(false);
  expect(guard.nativeMediaRetainsIdentity("9:9")).toBe(false);
  expect(registry.activeRuntimeEpoch(owner)).toBeUndefined();
  expect(registry.status().activeRuntimeBudgets).toEqual([]);
}));

it("rejects protected alias DATA before either pre-removal or post-removal validators can accept it", () => withRegistry(async (registry, db) => {
  // Exercise the actual shared DATA validator, not a forged removal intent or
  // completion proof. The public removal methods still require their issuers.
  db.exec("CREATE TABLE files(identity TEXT PRIMARY KEY,bytes INTEGER,path TEXT,pool_group TEXT,physical INTEGER);" +
    "CREATE TABLE repository_agent_install_aliases(operation_id TEXT,token TEXT,identity TEXT,path TEXT,bytes INTEGER,sha256 TEXT,charge INTEGER,physical INTEGER,pool_group TEXT);" +
    "INSERT INTO policy VALUES('spill_used',0)");
  const alias = { token: "protected-alias", identity: "1:5", path: "/synthetic/not-opened.activity", bytes: 1,
    sha256: "e".repeat(64), charge: 1, physical: 1, pool_group: null };
  db.prepare("INSERT INTO repository_agent_install_aliases VALUES(?,?,?,?,?,?,?,?,?)").run("removal-data", alias.token,
    alias.identity, alias.path, alias.bytes, alias.sha256, alias.charge, alias.physical, alias.pool_group);
  const manifest = createHash("sha256").update(JSON.stringify(alias) + "\n").digest("hex");
  insertData(db, alias.token, alias.identity, "bound");
  const guard = registry as unknown as DataGuards;
  expect(() => guard.requireRepositoryAgentRemovalRows({ operation_id: "removal-data", state: "accounted", manifest_sha: manifest }, [alias]))
    .toThrow("original native media DATA disposition");
  expect(db.prepare("SELECT token FROM native_media_data_retention").get()).toEqual({ token: alias.token });
}));
