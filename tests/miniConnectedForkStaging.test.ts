/** Uses only a retired, explicitly supplied disposable format-9 artifact.
 * The real Main repository must prepare both Roots and stock fork custody;
 * the test stops at the rebind actor boundary without any process/model. */
import { createHash } from "node:crypto";
import { renameSync } from "node:fs";
import { cp, mkdir, mkdtemp, readFile, readdir, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { requireDiskWrite } from "../src/main/diskSpace";
import { readSavedMiniConnectedBirthCheckpoint, readSavedMiniConnectedSource } from "../src/main/miniConnectedRuntimePlan";
import { readSavedMiniRuntimeShape } from "../src/main/savedRuntimeShape";
import { sqliteFilename } from "../src/main/sqliteFilename";
import { ToolPermissionStore } from "../src/main/toolPermissionStore";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

const saved = process.env.OMNI_MINI_CONNECTED_FORK_SAVED_FIXTURE;
const sha = (raw: Buffer | string) => createHash("sha256").update(raw).digest("hex");

it("fences the final synchronous publication with the installed parent policy", async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-fork-policy-")));
  try {
    const store = new ToolPermissionStore(root), brainId = "saved-parent";
    const original = await store.initializeIdentity(brainId, [{ toolId: "mcp.fixture.echo", label: "Fixture MCP", level: "auto", updatedAt: new Date(0).toISOString() }]);
    const policy = store.captureInstalledForkPolicy(brainId);
    const stage = join(root, "staged"), committed = join(root, "committed");
    await writeFile(stage, "exact host publication fixture");
    const other = new DatabaseSync(sqliteFilename(store.chatOutputReadPath()));
    try {
      other.exec("PRAGMA busy_timeout=0");
      policy.requireCurrent(() => {
        expect(() => other.exec("BEGIN IMMEDIATE")).toThrow(/locked/i);
        renameSync(stage, committed);
      });
      expect(await readFile(committed, "utf8")).toBe("exact host publication fixture");
      expect(await store.read(brainId, [])).toEqual(original);
      expect(() => store.captureInstalledForkPolicy("not-installed")).toThrow(/existing installed parent tool policy/i);
      expect(other.prepare("SELECT brain_id FROM permission_instances WHERE brain_id=?").get("not-installed")).toBeUndefined();
    } finally { other.close(); }
    await store.update(brainId, "mcp.fixture.echo", "Fixture MCP", "off", [], { requestId: "revoke-local-rule" });
    await writeFile(stage, "must not publish this stale policy");
    expect(() => policy.requireCurrent(() => { renameSync(stage, committed); })).toThrow(/installed.*policy changed/i);
    expect(await readFile(committed, "utf8")).toBe("exact host publication fixture");
  } finally { await rm(root, { recursive: true, force: true }); }
});

it.skipIf(!saved)("stages both original Roots of a ready Connected Mini under true fork custody and unwinds an uncommitted child", async () => {
  const source = await realpath(saved!), id = basename(source);
  const selected = await readSavedMiniConnectedSource(source, id), birth = await readSavedMiniConnectedBirthCheckpoint(source, id);
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-fork-data-")));
  try {
    const local = join(root, id);
    await cp(source, local, { recursive: true, filter: (path) => path !== join(source, "snapshots") });
    // The older archive fixture predated the exact fresh-ID outer origin seal.
    // Seal only the private test copy's inert JSON, not any native/ledger bytes.
    const originDocument = join(local, "origin.json"), currentDocument = join(local, "brain.json");
    const storedOrigin = JSON.parse(await readFile(originDocument, "utf8")), storedCurrent = JSON.parse(await readFile(currentDocument, "utf8"));
    if (storedOrigin.originChecksum === undefined && storedCurrent.originChecksum === undefined) {
      const { readiness: _readiness, provenance: _provenance, ...state } = storedOrigin;
      const originChecksum = sha(JSON.stringify(state));
      await writeFile(originDocument, JSON.stringify({ ...storedOrigin, originChecksum }));
      await writeFile(currentDocument, JSON.stringify({ ...storedCurrent, originChecksum }));
    }
    const repo = new BrainRepository(root);
    await repo.initialize();
    const parent = await repo.get(id, false);
    expect(parent).toMatchObject({ id, readiness: { state: "ready" }, config: { nativeArchitecture: { formatVersion: 9 } } });
    const original = await Promise.all(["brain.json", "origin.json", "engine/brain.json", "engine/mini-connected-origin.json",
      "conversation/ledger.sqlite3", "activity/ledger.sqlite3"].map(async path => [path, sha(await readFile(join(local, path)))] as const));
    const stop = new Error("The fixture stops before native connected rebind");
    let forkId: string | undefined;
    repo.attachMiniConnectedIdentityStager(async (input) => {
      forkId = input.brainId;
      expect(forkId).not.toBe(id);
      expect(input).toMatchObject({ repositoryRoot: root, sourceBrainId: id, sourceCurrentRootSha256: selected.selectedRootSha256,
        sourceOriginRootSha256: birth.metadataSha256, originalDescriptor: selected.descriptor });
      expect(sha(await readFile(join(input.currentDirectory, "engine", "brain.json")))).toBe(selected.selectedRootSha256);
      expect(sha(await readFile(join(input.originDirectory, "engine", "brain.json")))).toBe(birth.metadataSha256);
      const custody = JSON.parse(await readFile(join(repo.brainDirectory(forkId), ".omni-clone-owner.json"), "utf8"));
      expect(custody).toMatchObject({ kind: "fork", sourceId: id, targetId: forkId });
      await expect(repo.get(forkId, false)).rejects.toThrow(/copy is still being completed/i);
      throw stop;
    });
    const operation = { signal: new AbortController().signal, checkpoint: async () => undefined,
      checkDisk: async (directory: string, bytes: number) => {
        expect(bytes).toBeLessThan(64 * 1024 * 1024);
        return requireDiskWrite(directory, { operationWriteBytes: bytes });
      } };
    await expect(repo.fork(id, "Private staged child", operation)).rejects.toBe(stop);
    expect(forkId).toBeDefined();
    await expect(readFile(join(repo.brainDirectory(forkId!), "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });
    expect((await readdir(root)).filter(name => name.startsWith(".connected-mini-import-"))).toEqual([]);
    for (const [path, digest] of original) expect(sha(await readFile(join(local, path)))).toBe(digest);

    const first = forkId, alias = "connected-alias-fixture";
    await symlink(local, join(root, alias), process.platform === "win32" ? "junction" : "dir");
    await expect(repo.fork(alias, "Must not copy an alias", operation)).rejects.toThrow(/owned saved parent directory, not an alias/i);
    expect(forkId).toBe(first);

    const installed = await repo.updateToolPermission(id, "mcp.fixture.echo", "Fixture MCP", "auto", { requestId: "fixture-local-mcp-grant" });
    // The normal agent authority path reads this independently of the
    // fork's storage transaction; it must observe the installed revision.
    await expect(repo.toolPermissionSnapshot(id)).resolves.toEqual(installed);
    let revoked = false;
    const changingPolicy = { ...operation, async checkpoint(progress: Parameters<NonNullable<Parameters<BrainRepository["fork"]>[2]>["checkpoint"]>[0]) {
      if (progress?.phase !== "materializing") return;
      const next = await repo.updateToolPermission(id, "mcp.fixture.echo", "Fixture MCP", "off",
        { requestId: "fixture-local-mcp-revoke", expectedRevision: installed.revision });
      expect(next.revision).toBe(installed.revision + 1); revoked = true;
    } };
    await expect(repo.fork(id, "Must not copy stale permission", changingPolicy)).rejects.toThrow(/installed.*policy changed/i);
    expect(revoked).toBe(true);
    expect(forkId).toBe(first);
    expect((await readdir(root)).filter(name => name.startsWith(".connected-mini-import-"))).toEqual([]);

    // A retained frontier cannot be ignored just because format 9 is now forkable.
    const execution = join(local, "engine", ".execution");
    await mkdir(execution, { recursive: true });
    await writeFile(join(execution, "active.json"), JSON.stringify({ brainId: id, checkpointId: "c".repeat(32), manifestSha256: "a".repeat(64) }));
    await expect(repo.fork(id, "Must not copy a retained cursor", operation)).rejects.toThrow(/quiescent|retained execution|continuation/i);
    expect(forkId).toBe(first);
  } finally { await rm(root, { recursive: true, force: true }); }
});

it.skipIf(!saved)("stages Start from the controlling parent's exact saved Connected Mini child", async () => {
  const archive = await realpath(saved!), sourceId = basename(archive);
  const selected = await readSavedMiniConnectedSource(archive, sourceId), birth = await readSavedMiniConnectedBirthCheckpoint(archive, sourceId);
  const parent = selected.descriptor.regions[0]!, foreign = selected.descriptor.regions[1]!;
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-agent-start-data-")));
  try {
    const storage = join(root, sourceId), repo = new BrainRepository(root), time = new Date(0).toISOString();
    await cp(archive, storage, { recursive: true, filter: path => path !== join(archive, "snapshots") });
    await repo.initialize();
    // The test makes only an outer lineage in its private copy. All three
    // native identities are genuine previously produced saved files.
    const lineageRoot = "agent-start-shared-lineage";
    for (const region of [parent, foreign]) {
      const owner = repo.brainDirectory(region.sourceId);
      await mkdir(owner);
      await cp(join(storage, "engine", "mini-connected-sources", region.path), join(owner, "engine"), { recursive: true });
      const native = await readSavedMiniRuntimeShape(owner, region.sourceId);
      await writeFile(join(owner, "brain.json"), JSON.stringify({ schemaVersion: 1, releaseFormat: "stable-1.0", id: region.sourceId,
        name: region.sourceId, createdAt: time, updatedAt: time, readiness: { state: "ready", startedAt: time, completedAt: time },
        lineage: { rootId: lineageRoot, generation: 2 }, config: { ...DEFAULT_CONFIG, name: region.sourceId, architectureChoice: "mini",
          nativeArchitecture: native.descriptor, workingMemorySlots: native.descriptor.shape.workingMemoryItems, contextWindowTokens: native.currentContextTokens } }));
    }
    const livePath = join(storage, "brain.json"), originPath = join(storage, "origin.json");
    const live = JSON.parse(await readFile(livePath, "utf8")) as BrainDocument;
    const lineage = { ...live.lineage, parentId: parent.sourceId, rootId: lineageRoot, generation: 3 };
    const origin = { ...JSON.parse(await readFile(originPath, "utf8")) as BrainDocument, lineage };
    const { readiness: _readiness, provenance: _provenance, originChecksum: _old, ...immutable } = origin;
    const originChecksum = sha(JSON.stringify(immutable));
    await writeFile(originPath, JSON.stringify({ ...origin, originChecksum }));
    await writeFile(livePath, JSON.stringify({ ...live, lineage, originChecksum }));
    expect((await repo.get(sourceId, false)).lineage).toEqual(lineage);
    expect((await repo.get(parent.sourceId, false)).lineage).toMatchObject({ rootId: lineageRoot, generation: 2 });
    await repo.toolPermissionStore.replaceIdentity(sourceId, [{ toolId: "mcp.fixture.child", label: "Child rule", level: "ask", updatedAt: time }]);
    await repo.toolPermissionStore.replaceIdentity(parent.sourceId, [{ toolId: "mcp.fixture.controller-only", label: "Controller rule", level: "full", updatedAt: time }]);

    const stop = new Error("The Start fixture stops before native Connected Mini rebind");
    let stageCount = 0;
    repo.attachMiniConnectedIdentityStager(async input => {
      stageCount++;
      expect(input.sourceBrainId).toBe(sourceId);
      expect(input.originalDescriptor).toEqual(selected.descriptor);
      expect(sha(await readFile(join(input.currentDirectory, "engine", "brain.json")))).toBe(selected.selectedRootSha256);
      expect(sha(await readFile(join(input.originDirectory, "engine", "brain.json")))).toBe(birth.metadataSha256);
      const custody = JSON.parse(await readFile(join(repo.brainDirectory(input.brainId), ".omni-clone-owner.json"), "utf8"));
      expect(custody).toMatchObject({ kind: "fork", sourceId, targetId: input.brainId });
      throw stop; // No model or synthetic success receipt.
    });
    const operation = { signal: new AbortController().signal, checkpoint: async () => undefined,
      checkDisk: (directory: string, bytes: number) => requireDiskWrite(directory, { operationWriteBytes: bytes }) };
    await expect(repo.forkAgentContext(foreign.sourceId, sourceId, "Foreign Start", operation)).rejects.toThrow(/not this parent's agent/i);
    expect(stageCount).toBe(0);
    const execution = join(storage, "engine", ".execution");
    await mkdir(execution, { recursive: true });
    await writeFile(join(execution, "active.json"), JSON.stringify({ brainId: sourceId, checkpointId: "c".repeat(32), manifestSha256: "a".repeat(64) }));
    await expect.soft(repo.forkAgentContext(parent.sourceId, sourceId, "Retained Start", operation)).rejects.toThrow(/quiescent|retained execution|continuation/i);
    expect(stageCount).toBe(0);
    await rm(join(execution, "active.json"));
    await expect(repo.forkAgentContext(parent.sourceId, sourceId, "Owned Start", operation)).rejects.toBe(stop);
    expect(stageCount).toBe(1);
    expect((await repo.list()).map(row => row.id).sort()).toEqual([parent.sourceId, foreign.sourceId, sourceId].sort());
    expect(sha(await readFile(join(storage, "engine", "brain.json")))).toBe(selected.selectedRootSha256);
    expect(sha(await readFile(join(storage, "engine", "mini-connected-origin.json")))).toBe(birth.metadataSha256);
  } finally { await rm(root, { recursive: true, force: true }); }
});
