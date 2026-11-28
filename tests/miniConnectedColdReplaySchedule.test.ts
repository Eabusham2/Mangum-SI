import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import { readSavedMiniConnectedReplayCount } from "../src/main/miniConnectedRuntimePlan";

const brainId = "saved-mini", graph = "a".repeat(64), jobId = "b".repeat(64);
const hash = (bytes: Buffer) => createHash("sha256").update(bytes).digest("hex");

async function fixture(base: string) {
  const storage = join(base, brainId), engine = join(storage, "engine"), cohort = `mini-connected-state/${"e".repeat(32)}`;
  const image = join(engine, cohort, "conversation.sqlite3"), metadata = join(engine, "brain.json");
  await mkdir(join(engine, cohort), { recursive: true });
  const db = new DatabaseSync(image);
  try {
    db.exec("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL); INSERT INTO meta VALUES('brain_id','saved-mini'),('format','omni-neural-conversation-ledger');");
    db.exec("CREATE TABLE mini_connected_replay_queue (singleton INTEGER PRIMARY KEY CHECK(singleton=1), payload TEXT NOT NULL)");
    db.prepare("INSERT INTO mini_connected_replay_queue VALUES(1,?)").run(JSON.stringify({ version: 2, brainId, pending: [{ jobId }], completed: [] }));
  } finally { db.close(); }
  const bytes = await readFile(image);
  const root = { format: "omni-mini-connected-engine", formatVersion: 1, brain_id: brainId, architectureSha256: graph,
    applicationState: { conversation: { path: `${cohort}/conversation.sqlite3`, bytes: bytes.length, sha256: hash(bytes) },
      ...Object.fromEntries(["replay", "working"].map(role => [role, { path: `${cohort}/${role}.sqlite3`, bytes: 4096, sha256: "c".repeat(64) }])) } };
  await writeFile(metadata, JSON.stringify(root));
  return { storage, metadata, image, root };
}

function mountedService(storage: string, formatVersion: number, loaded: boolean, onlineLearning = true) {
  const request = vi.fn(async () => ({ processed: true, jobComplete: true, pending: 0, jobId }));
  const start = vi.fn(async () => undefined);
  const state = { repository: { get: async () => ({ config: { onlineLearning, nativeArchitecture: { formatVersion, sha256: graph } } }),
    brainDirectory: () => storage, admitMetadataTransfer: async () => undefined }, engine: { request },
    instanceLifecycle: { canRun: () => true, isLoaded: () => loaded }, completedActionLearningOwner: brainId,
    nativeUnlearningSourcePauses: new Map(), pausedChatLearning: new Set(), backgroundLearningSuspendedForLaunch: false,
    chatParameterLearningRuntime: new Map(), chatSlowLearningTimers: new Map(), chatSlowLearning: new Map<string, Promise<void>>(),
    chatSlowLearningFailures: new Map(), preferredExperienceLearning: new Map(), preflightStart: start };
  const service = Object.assign(Object.create(BrainService.prototype), state) as BrainService;
  return { request, start, async invoke() { service.resumePendingChatLearning(brainId); await state.chatSlowLearning.get(brainId); } };
}

describe("mounted Connected Mini replay restart", () => {
  it("uses only the selected queue and schedules it only under the loaded foreground owner", async () => {
    const base = await mkdtemp(join(tmpdir(), "omni-cold-mini-queue-"));
    try {
      const { storage, metadata, root } = await fixture(base);
      // No link bank, descriptor, or other application images are opened by this count-only read.
      await expect(readSavedMiniConnectedReplayCount(storage, brainId, graph)).resolves.toBe(1);
      const dormant = mountedService(storage, 9, false), disabled = mountedService(storage, 9, true, false);
      await dormant.invoke(); await disabled.invoke();
      expect(dormant.request).not.toHaveBeenCalled(); expect(disabled.request).not.toHaveBeenCalled();
      const warm = mountedService(storage, 9, true);
      await warm.invoke();
      expect(warm.start).toHaveBeenCalledOnce();
      expect(warm.request.mock.calls[0]?.slice(0, 2)).toEqual(["consolidate_chat_learning", { brainId, onlineLearning: true, storagePath: storage }]);
      await writeFile(metadata, JSON.stringify({ ...root, connectedExecution: { retained: true } }));
      const paused = mountedService(storage, 9, true);
      await paused.invoke();
      expect(paused.start).not.toHaveBeenCalled(); expect(paused.request).not.toHaveBeenCalled();
    } finally { await rm(base, { recursive: true, force: true }); }
  });

  it("preserves standard metadata scheduling and rejects a changed selected Mini image", async () => {
    const base = await mkdtemp(join(tmpdir(), "omni-legacy-replay-"));
    try {
      const { storage, metadata, image } = await fixture(base);
      const content = await readFile(image);
      const last = content.length - 1;
      content[last] = content[last]! ^ 1;
      await writeFile(image, content);
      await expect(readSavedMiniConnectedReplayCount(storage, brainId, graph)).rejects.toThrow(/checksum/);
      await writeFile(metadata, JSON.stringify({ pending_chat_slow_learning: [{ jobId }] }));
      const legacy = mountedService(storage, 7, false);
      await legacy.invoke();
      expect(legacy.start).toHaveBeenCalledOnce(); expect(legacy.request).toHaveBeenCalledOnce();
    } finally { await rm(base, { recursive: true, force: true }); }
  });
});
