import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { FullBrainMergeCoordinator, fullMergeTargetDirectory, miniMergeSealedSqlitePath, type FullMergeAssemblyInput, type FullMergeHooks,
  type FullMergeRequest } from "../src/main/fullBrainMerge";

const cleanup: string[] = [];
afterEach(async () => { for (const path of cleanup.splice(0)) await rm(path, { recursive: true, force: true }); });

const sha = (data: string | Buffer): string => createHash("sha256").update(data).digest("hex");
const request = (): FullMergeRequest => ({ operationId: "merge-one", parentIds: ["a", "b"],
  name: "Connected", config: { ...DEFAULT_CONFIG, name: "Connected" } });

async function fixture(): Promise<{ root: string; hooks: FullMergeHooks; observations: FullMergeAssemblyInput[] }> {
  const root = await mkdtemp(join(tmpdir(), "omni-full-merge-"));
  cleanup.push(root);
  for (const parent of ["a", "b"]) {
    await mkdir(join(root, parent, "engine"), { recursive: true });
    await writeFile(join(root, parent, "engine", "core.safetensors"), "same-packed-weights");
    await writeFile(join(root, parent, "engine", "brain.json"), JSON.stringify({ brain_id: parent, revision: 1, config: { architecture_choice: "standard" } }));
    // Same event ID with different actual content must never be collapsed.
    await writeFile(join(root, parent, "history.json"), JSON.stringify([{ id: "shared-id", fact: parent }]));
  }
  const observations: FullMergeAssemblyInput[] = [];
  const hooks: FullMergeHooks = {
    withParentsFrozen: async (_ids, action) => action(),
    sealParent: async (id) => ({ brainId: id, name: id, ancestry: ["a".repeat(64)],
      generationSha256: sha(await readFile(join(root, id, "engine", "brain.json"))) }),
    validateSettings: async () => undefined,
    reserve: async () => undefined,
    assemble: async (input) => {
      observations.push(input);
      await mkdir(join(input.targetDirectory, "engine"), { recursive: true });
      await writeFile(join(input.targetDirectory, "brain.json"), JSON.stringify({ id: input.targetBrainId }));
      await writeFile(join(input.targetDirectory, "engine", "brain.json"), JSON.stringify({ regions: input.parents.map((p) => p.brainId) }));
    },
    verify: async (input) => {
      const all = [...input.files()];
      if (all.length < 6) throw new Error("Incomplete parent snapshot");
      for (const file of all) expect(sha(await readFile(input.blobPath(file.sha256)))).toBe(file.sha256);
    },
  };
  return { root, hooks, observations };
}

describe("complete native merge transaction", () => {
  it("keeps native Mini staging under the original operation with the real target basename", () => {
    const root = join(process.cwd(), "fixture-library");
    const config = { ...request().config, architectureChoice: "mini" as const };
    const mini = { ...request(), config };
    expect(fullMergeTargetDirectory(root, mini, "new-native-id")).toBe(join(root, ".full-merges", "merge-one", "target", "new-native-id"));
    expect(fullMergeTargetDirectory(root, request(), "new-native-id")).toBe(join(root, ".full-merges", "merge-one", "target"));
    expect(() => fullMergeTargetDirectory(root, mini, "../foreign")).toThrow(/identity/);
  });

  it("preserves exact sealed connected-parent SQLite images while routing to a private Mini assembly", async () => {
    const historyDirectory = "merge/nested-application-inputs";
    const olderPrefix = "merge/parents/previous-graph/merge/parents/older_graph/";
    const archivePath = `${historyDirectory}/source.graph/replay.sqlite3`;
    expect(miniMergeSealedSqlitePath(archivePath), archivePath).toBe(true);
    expect(miniMergeSealedSqlitePath(olderPrefix + archivePath)).toBe(true);
    expect(miniMergeSealedSqlitePath(`merge/parents/not.a.coordinator.id/${archivePath}`)).toBe(false);
    expect(miniMergeSealedSqlitePath(`${archivePath}\n`)).toBe(false);
    expect(miniMergeSealedSqlitePath(`${archivePath}-wal`)).toBe(false);
    expect(miniMergeSealedSqlitePath(`${historyDirectory}/source.graph/activity.sqlite3`)).toBe(false);
    expect(miniMergeSealedSqlitePath(`${olderPrefix}engine/state/replay.sqlite3`)).toBe(false);
    const root = await mkdtemp(join(tmpdir(), "omni-nested-mini-coordinator-"));
    cleanup.push(root);
    const originals = new Map<string, Map<string, Buffer>>();
    const roles = ["conversation", "replay", "working"] as const;
    const stateDirectory = `engine/mini-connected-state/${"a".repeat(32)}`;
    for (const parent of ["a", "b"]) {
      const directory = join(root, parent), expected = new Map<string, Buffer>();
      originals.set(parent, expected);
      const writeExact = async (relative: string, data: Buffer) => {
        const path = join(directory, relative);
        await mkdir(dirname(path), { recursive: true });
        await writeFile(path, data);
        expected.set(relative, data);
      };
      const state = [], historical = [];
      for (const role of roles) {
        const relative = `${stateDirectory}/${role}.sqlite3`, path = join(directory, relative);
        await mkdir(dirname(path), { recursive: true });
        const database = new DatabaseSync(path);
        try { database.exec("PRAGMA journal_mode=DELETE; PRAGMA application_id=112233; CREATE TABLE selected(payload TEXT)");
          database.prepare("INSERT INTO selected VALUES (?)").run(`fixture for ${parent} ${role}`);
        } finally { database.close(); }
        const data = await readFile(path), receipt = { bytes: data.length, sha256: sha(data) };
        expected.set(relative, data);
        await writeExact(olderPrefix + relative, data);
        state.push([role, { ...receipt, path: relative.slice(7) }] as const);
        const history = `source-graph/${role}.sqlite3`;
        for (const prefix of ["", olderPrefix]) await writeExact(`${prefix}${historyDirectory}/${history}`, data);
        historical.push([role, { ...receipt, path: history }] as const);
      }
      const applicationState = Object.fromEntries(state);
      const selected = { format: "omni-mini-connected-engine", formatVersion: 1, brain_id: parent,
        architectureSha256: sha(parent), applicationState };
      await writeFile(join(directory, "engine", "brain.json"), JSON.stringify(selected));
      const architectureSha256 = sha("source-graph");
      const historyRoot = Buffer.from(JSON.stringify({ ...selected, brain_id: "source-graph", architectureSha256 }));
      const sourceRootSha256 = sha(historyRoot);
      const manifest = Buffer.from(JSON.stringify({ format: "omni-mini-nested-application-inputs", version: 1,
        targetGraphSha256: selected.architectureSha256, authority: "dormant-original-images", sources: [{ brainId: "source-graph",
          architectureSha256, sourceRootSha256, historicalRoot: { path: "source-graph/brain.json", bytes: historyRoot.length,
            sha256: sourceRootSha256 }, sourceApplicationState: applicationState, historicalImages: Object.fromEntries(historical) }] }));
      for (const prefix of ["", olderPrefix]) {
        await writeExact(`${prefix}${historyDirectory}/source-graph/brain.json`, historyRoot);
        await writeExact(`${prefix}${historyDirectory}/manifest.json`, manifest);
      }
    }
    const rejected = new Error("Stopped fixture before any native brain is created");
    const hooks: FullMergeHooks = { withParentsFrozen: async (_ids, action) => action(),
      sealParent: async (brainId) => ({ brainId, name: brainId, ancestry: [], generationSha256: sha(brainId) }),
      validateSettings: async () => undefined, reserve: async () => undefined, verify: async () => { throw new Error("No reopen in this fixture"); },
      assemble: async input => {
        for (const parent of input.parents) {
          const files = new Map([...input.files(parent.brainId)].map(file => [file.path, file]));
          const materialized = await input.materializeParent(parent.brainId);
          for (const [relative, data] of originals.get(parent.brainId)!) {
            const selected = files.get(relative)!;
            expect(selected.sha256, relative).toBe(sha(data));
            expect(await readFile(input.blobPath(selected.sha256)), relative).toEqual(data);
            expect(await readFile(join(materialized, relative)), relative).toEqual(data);
          }
        }
        throw rejected;
      }
    };
    const coordinator = new FullBrainMergeCoordinator(root, hooks);
    await expect(coordinator.start({ ...request(), config: { ...request().config, architectureChoice: "mini" } })).rejects.toBe(rejected);
    for (const [parent, files] of originals) for (const [relative, data] of files)
      expect(await readFile(join(root, parent, relative)), relative).toEqual(data);
  });
  it("publishes a new instance, preserves parents, and deduplicates only exact bytes", async () => {
    const { root, hooks, observations } = await fixture();
    const before = await Promise.all(["a", "b"].map((id) => readFile(join(root, id, "engine", "brain.json"), "utf8")));
    const coordinator = new FullBrainMergeCoordinator(root, hooks);
    const done = await coordinator.start(request());
    expect(done.state).toBe("complete");
    expect(done.filesCopied).toBe(8); // six parent files and two sealed learning inventories
    expect(done.uniqueBlobBytes).toBeLessThan(done.copiedBytes);
    expect(done.targetBrainId).not.toBe("a");
    expect(observations).toHaveLength(1);
    expect(await Promise.all(["a", "b"].map((id) => readFile(join(root, id, "engine", "brain.json"), "utf8")))).toEqual(before);
    const index = (await readFile(join(root, done.targetBrainId, "merge", "parents.jsonl"), "utf8")).trim().split("\n").map((line) => JSON.parse(line));
    const histories = index.filter((row) => row.path === "history.json");
    expect(histories).toHaveLength(2);
    expect(histories[0].sha256).not.toBe(histories[1].sha256);
    const weights = index.filter((row) => row.path === "engine/core.safetensors");
    expect(weights[0].sha256).toBe(weights[1].sha256);
  });

  it("resumes a paused copy using the same operation and never exposes a partial instance", async () => {
    const { root, hooks } = await fixture();
    let coordinator: FullBrainMergeCoordinator;
    let interrupted = false;
    hooks.onProgress = (progress) => {
      if (progress.filesCopied > 0 && !interrupted) { interrupted = true; coordinator.pause(progress.operationId); }
    };
    coordinator = new FullBrainMergeCoordinator(root, hooks);
    await expect(coordinator.start(request())).rejects.toThrow("paused");
    const paused = await coordinator.status("merge-one");
    expect(paused.state).toBe("paused");
    expect(await readdir(root)).not.toContain(paused.targetBrainId);
    const resumed = await coordinator.start(request());
    expect(resumed.state).toBe("complete");
    expect(resumed.targetBrainId).toBe(paused.targetBrainId);
    expect(resumed.filesCopied).toBe(8);
  });

  it("rejects a changed parent and rejects changed reviewed settings on resume", async () => {
    const { root, hooks } = await fixture();
    let coordinator: FullBrainMergeCoordinator;
    hooks.onProgress = (progress) => { if (progress.state === "copying" && progress.filesCopied > 0) coordinator.pause(progress.operationId); };
    coordinator = new FullBrainMergeCoordinator(root, hooks);
    await expect(coordinator.start(request())).rejects.toThrow();
    await expect(coordinator.start({ ...request(), name: "Different" })).rejects.toThrow("review a new");
    // Preserve the original job request after rejection.
    await writeFile(join(root, "a", "engine", "brain.json"), JSON.stringify({ brain_id: "a", revision: 2, config: { architecture_choice: "standard" } }));
    await expect(coordinator.start(request())).rejects.toThrow("parent changed");
  });

  it("captures SQLite WAL rows consistently and keeps the source unchanged", async () => {
    const { root, hooks } = await fixture();
    const path = join(root, "a", "history.sqlite3");
    const db = new DatabaseSync(path);
    try {
      db.exec("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE events (body TEXT); INSERT INTO events VALUES ('first'),('second')");
      const done = await new FullBrainMergeCoordinator(root, hooks).start(request());
      const index = (await readFile(join(root, done.targetBrainId, "merge", "parents.jsonl"), "utf8")).trim().split("\n").map((line) => JSON.parse(line));
      const entry = index.find((row) => row.path === "history.sqlite3");
      const saved = new DatabaseSync(join(root, done.targetBrainId, "merge", "blobs", entry.sha256), { readOnly: true });
      try { expect(saved.prepare("SELECT body FROM events").all()).toEqual([{ body: "first" }, { body: "second" }]); } finally { saved.close(); }
      expect(db.prepare("SELECT COUNT(*) AS n FROM events").get()?.n).toBe(2);
      expect(index.some((row) => String(row.path).endsWith("-wal"))).toBe(false);
    } finally { db.close(); }
  });

  it("does not publish failed assembly and explicit cancellation removes only its staging directory", async () => {
    const { root, hooks } = await fixture();
    hooks.assemble = async () => { throw new Error("native integration failed"); };
    const coordinator = new FullBrainMergeCoordinator(root, hooks);
    await expect(coordinator.start(request())).rejects.toThrow("native integration failed");
    const state = await coordinator.status("merge-one");
    expect(await readdir(root)).not.toContain(state.targetBrainId);
    await coordinator.cancel("merge-one");
    expect(await readdir(root)).toEqual(expect.arrayContaining(["a", "b"]));
    expect(await readdir(join(root, ".full-merges"))).toEqual([]);
  });

  it("recovers post-publication receipt retries without duplicate assembly", async () => {
    const { root, hooks } = await fixture();
    const assemble = vi.spyOn(hooks, "assemble");
    const coordinator = new FullBrainMergeCoordinator(root, hooks);
    const first = await coordinator.start(request());
    const second = await coordinator.start(request());
    expect(second).toEqual(first);
    expect(assemble).toHaveBeenCalledTimes(1);
    await expect(coordinator.start({ ...request(), name: "A different reviewed destination" })).rejects.toThrow("request changed");
    expect((await coordinator.status(request().operationId)).state).toBe("complete");
    await expect(coordinator.cancel("merge-one")).rejects.toThrow("published");
  });

  it("revalidates copied state before publication and leaves all parents intact", async () => {
    const { root, hooks } = await fixture();
    const original = hooks.assemble;
    hooks.assemble = async (input) => {
      await original(input);
      const file = [...input.files()][0]!;
      await writeFile(input.blobPath(file.sha256), "tampered");
    };
    const coordinator = new FullBrainMergeCoordinator(root, hooks);
    await expect(coordinator.start(request())).rejects.toThrow("changed parent bytes");
    const state = await coordinator.status("merge-one");
    expect(await readdir(root)).not.toContain(state.targetBrainId);
    expect(await readFile(join(root, "a", "engine", "core.safetensors"), "utf8")).toBe("same-packed-weights");
  });
});
