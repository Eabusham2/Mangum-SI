import { lstat, mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it } from "vitest";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { ConversationLedger } from "../src/main/conversationLedger";
import { captureMiniConnectedBirthHost, readMiniConnectedBirthHost } from "../src/main/miniConnectedBirthHost";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

const id = "joined-fixture", when = "2026-10-01T00:00:00.000Z";
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "connected-mini-birth-host-"))); roots.push(root);
  const storage = join(root, id); await mkdir(storage);
  const conversation = await ConversationLedger.open(storage, id), activity = await BrainActivityLedger.open(storage, id);
  let origin: BrainDocument;
  try {
    conversation.append([{ kind: "message", value: { id: "born-message", role: "human", content: "retained original", createdAt: when } }]);
    activity.appendJournals([{ id: "born-journal", kind: "system", summary: "first activity", createdAt: when }]);
    // Only the real host SQLite roles are exercised here; the native graph
    // descriptor remains opaque to this two-ledger boundary.
    origin = { releaseFormat: "stable-1.0", id, readiness: { state: "ready" },
      config: { ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: { formatVersion: 9, graphId: id, sha256: "a".repeat(64) } },
      provenance: { originKind: "merged-native" }, conversation: conversation.integrity(), activity: activity.integrity() } as unknown as BrainDocument;
  } finally { conversation.close(); activity.close(); }
  await writeFile(join(storage, "origin.json"), JSON.stringify(origin), { flag: "wx" });
  return { root, storage, origin, live: [join(storage, "conversation", "ledger.sqlite3"), BrainActivityLedger.databasePath(storage)] };
}

const witness = async (path: string) => ({ bytes: await readFile(path), ...(await lstat(path, { bigint: true })).isFile() && {
  inode: (await lstat(path, { bigint: true })).ino, changed: (await lstat(path, { bigint: true })).ctimeNs } });

describe("Connected Mini immutable host birth pair", () => {
  it("captures real same-owner ledgers without writing to live or later archived books", async () => {
    const { root, storage, origin, live } = await fixture();
    await expect(readMiniConnectedBirthHost(storage, origin)).rejects.toMatchObject({ code: "ENOENT" });
    const before = await Promise.all(live.map(witness));
    const pair = await captureMiniConnectedBirthHost(storage, origin);
    expect(pair).toEqual({ conversationLedgerPath: join(storage, "mini-connected-origin-host", "conversation", "ledger.sqlite3"),
      activityLedgerPath: join(storage, "mini-connected-origin-host", "activity", "ledger.sqlite3") });
    expect(await Promise.all(live.map(witness))).toEqual(before);
    const retained = [pair.conversationLedgerPath, pair.activityLedgerPath], archived = await Promise.all(retained.map(witness));
    const conversation = await ConversationLedger.open(storage, id), activity = await BrainActivityLedger.open(storage, id);
    let advanced: BrainDocument;
    try {
      conversation.append([{ kind: "message", value: { id: "later-message", role: "human", content: "not in the birth", createdAt: when } }]);
      activity.appendJournals([{ id: "later-journal", kind: "system", summary: "later activity", createdAt: when }]);
      advanced = { ...origin, conversation: conversation.integrity(), activity: activity.integrity() };
    } finally { conversation.close(); activity.close(); }
    await mkdir(join(storage, "mini-connected-origin-host", "engine"));
    await expect(readMiniConnectedBirthHost(storage, advanced)).rejects.toThrow(/origin|birth.*head/i);
    await expect(readMiniConnectedBirthHost(storage, origin)).resolves.toEqual(pair);
    await expect(captureMiniConnectedBirthHost(storage, origin)).resolves.toEqual(pair);
    expect(await Promise.all(retained.map(witness))).toEqual(archived);
    expect(await readdir(root)).toEqual([id]);
  });

  it("refuses a sidecar, a changed archived row and a partial pair without falling back to the live books", async () => {
    const { storage, origin } = await fixture(), pair = await captureMiniConnectedBirthHost(storage, origin);
    const sidecar = `${pair.conversationLedgerPath}-wal`;
    await writeFile(sidecar, "foreign");
    await expect(readMiniConnectedBirthHost(storage, origin)).rejects.toThrow(/sidecar|standalone/i);
    await rm(sidecar);
    const corrupt = new DatabaseSync(sqliteFilename(pair.conversationLedgerPath));
    try { corrupt.prepare("UPDATE entries SET payload_json = '{}' WHERE sequence = 1").run(); } finally { corrupt.close(); }
    await expect(readMiniConnectedBirthHost(storage, origin)).rejects.toThrow(/integrity|checksum/i);
    await rm(pair.activityLedgerPath);
    await expect(captureMiniConnectedBirthHost(storage, origin)).rejects.toThrow(/incomplete|pair/i);
    await expect(readMiniConnectedBirthHost(storage, origin)).rejects.not.toMatchObject({ code: "ENOENT" });
  });

  it("cannot prepare a birth pair from a later live generation even when the caller knows that live head", async () => {
    const { root, storage, origin } = await fixture();
    const conversation = await ConversationLedger.open(storage, id);
    let advanced: BrainDocument;
    try {
      conversation.append([{ kind: "message", value: { id: "after-first", role: "brain", content: "not immutable birth", createdAt: when } }]);
      advanced = { ...origin, conversation: conversation.integrity() };
    } finally { conversation.close(); }
    await expect(captureMiniConnectedBirthHost(storage, advanced)).rejects.toThrow(/origin|birth.*head/i);
    await expect(captureMiniConnectedBirthHost(storage, origin)).rejects.toThrow(/head|integrity/i);
    await expect(readMiniConnectedBirthHost(storage, origin)).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readdir(root)).toEqual([id]);
  });
});
