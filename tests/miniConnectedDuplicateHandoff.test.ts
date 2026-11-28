import { createHash } from "node:crypto";
import { lstat, mkdir, mkdtemp, readFile, readdir, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, expect, it } from "vitest";
import { FileToolService } from "../src/main/fileToolService";
import { adoptLearningWorkspace, snapshotLearningWorkspace } from "../src/main/learningWorkspacePortability";
import { TaskAttachmentStore } from "../src/main/taskAttachmentStore";
import type { TaskFileHandoff } from "../src/shared/fileTools";

const roots: string[] = [];
const sourceId = "original-mini", targetId = "duplicate-mini", turnId = "original-turn", requestId = "saved-handoff";
const hash = (value: string) => createHash("sha256").update(value).digest("hex");
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

async function handoffFixture(sqlite: boolean) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "connected-mini-handoff-copy-")));
  roots.push(root);
  const source = join(root, sourceId), destination = join(root, targetId), packageRoot = join(root, "workspace");
  await Promise.all([mkdir(source), mkdir(destination)]);
  const store = new TaskAttachmentStore(source, sourceId);
  let bytes = Buffer.from("Exact task handoff bytes\n");
  if (sqlite) {
    const path = join(root, "selected.sqlite3"), database = new DatabaseSync(path);
    try { database.exec("PRAGMA application_id=112233; CREATE TABLE example(value TEXT); INSERT INTO example VALUES ('original attached database');"); }
    finally { database.close(); }
    bytes = await readFile(path);
  }
  const handle = await store.stageBytes("attachment", { data: bytes, displayName: sqlite ? "data.sqlite3" : "note.txt",
    mimeType: "application/octet-stream", kind: "file", source: { kind: "local-file", selectedAt: "2026-10-10T10:00:00Z" } });
  await store.bindToTurn(turnId, [handle.id]);
  const tools = new FileToolService({ root: async () => source, attachmentPermission: async () => "test-file-permission",
    readTask: (_brain, turn, id, offset, count, signal) => store.readForTurn(turn, id, offset, count, signal),
    assertTaskSource: async (_brain, turn, binding, signal) => {
      const selected = await store.resolveForTurn(turn, binding.attachmentId!, signal);
      if (selected.manifestSha256 !== binding.manifestSha256) throw new Error("File handoff source changed.");
    }, checkResources: async () => undefined, reserveWrite: async () => undefined });
  let handoff: TaskFileHandoff;
  try {
    handoff = await tools.execute(sourceId, "materialize-task", { attachmentId: handle.id }, requestId, new AbortController().signal,
      { chatTurnId: turnId, policyRevision: "test-policy", assertCurrent: async () => undefined }) as TaskFileHandoff;
  } finally { await tools.close(); }
  const name = hash(JSON.stringify([sourceId, turnId, requestId])) + ".json";
  const snapshot = async () => {
    const archive = await snapshotLearningWorkspace(source, packageRoot, sourceId, { readOnlyFileHandoffs: true });
    if (!archive) throw new Error("Fixture lost the learning workspace inventory.");
    await adoptLearningWorkspace(archive, destination, targetId);
  };
  return { source, destination, handoff, name, bytes, snapshot };
}

it("copies a saved Mini handoff to dormant new-owner custody without creating source aliases", async () => {
  const { source, destination, handoff, name, snapshot } = await handoffFixture(false);
  const original = join(source, "attachments", "handoffs"), target = join(destination, "attachments", "handoffs");
  const names = (await readdir(original)).sort();
  const receipt = await readFile(join(original, name)), intent = await readFile(join(original, name + ".intent"));
  expect(names).not.toContain("custody");
  await snapshot();
  expect((await readdir(original)).sort()).toEqual(names);
  expect(await readFile(join(target, name))).toEqual(receipt);
  expect(await readFile(join(target, name + ".intent"))).toEqual(intent);
  expect(JSON.parse(await readFile(join(target, "custody", name), "utf8"))).toMatchObject({ ownerBrainId: targetId,
    sourceBrainId: sourceId, state: "completed-historical", authority: "historical-not-live", relativePath: handoff.relativePath });
});

it("retains attached SQLite handoff bytes without treating them as a live workspace database", async () => {
  const { source, destination, handoff, bytes, snapshot } = await handoffFixture(true);
  await snapshot();
  const original = join(source, handoff.relativePath), target = join(destination, handoff.relativePath);
  expect(await readFile(target)).toEqual(bytes);
  expect((await lstat(target, { bigint: true })).ino).not.toBe((await lstat(original, { bigint: true })).ino);
});
