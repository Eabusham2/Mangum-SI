/** Synthetic source/receipt components only; no brain, engine, file watcher,
 * neural model, or real training is constructed or invoked. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LinkedVaultSync, type LinkedVaultSyncOptions } from "../src/main/linkedVaultSync";
import { LinkedObsidianVaultService } from "../src/main/linkedObsidianVault";
import { UnlearningSourceFenceStore } from "../src/main/unlearningSourceFenceStore";
import type { BrainDocument } from "../src/shared/types";

const id = "inert-linked-vault-brain";
const hash = (value: string) => createHash("sha256").update(value, "utf8").digest("hex");
const temporaryRoots: string[] = [], actualServices: LinkedObsidianVaultService[] = [], actualSyncs: LinkedVaultSync[] = [];
afterEach(async () => {
  for (const sync of actualSyncs.splice(0)) { sync.dispose(); await sync.settle(id); }
  for (const service of actualServices.splice(0)) service.dispose();
  for (const root of temporaryRoots.splice(0)) await rm(root, { recursive: true, force: true });
});
function deferred() {
  let release!: () => void;
  const promise = new Promise<void>(resolve => { release = resolve; });
  return { promise, release };
}

function fixture(textPolicy?: UnlearningSourceFenceStore) {
  const state = { loaded: true, permission: "auto", enabled: true, eligible: true, linked: true, autoSync: true,
    access: "private-link-access-epoch-1", sourceId: hash("stable-private-vault-identity"), revision: 1 };
  const notes = new Map([["Projects.md", "A saved note\n"]]);
  const requireLoaded = vi.fn(() => { if (!state.loaded) throw new Error("Explicit Load required"); });
  const authorize = vi.fn(async () => { if (!["auto", "full"].includes(state.permission)) throw new Error("Background Files/vault permission required"); });
  const status = vi.fn(async () => ({ linked: state.linked, enabled: state.enabled, eligible: state.eligible, autoSync: state.autoSync, revision: state.revision }));
  const accessRevision = vi.fn(async () => state.access);
  const snapshot = () => ({ vaultName: "Inert vault", revision: state.revision, sourceId: state.sourceId,
    notes: [...notes].map(([path, text]) => ({ path, bytes: Buffer.byteLength(text, "utf8"), sha256: hash(text) })) });
  const read = vi.fn(async (_brainId: string, path?: string, current?: () => Promise<void>): Promise<unknown> => {
    await current?.();
    if (path === undefined) return snapshot();
    const text = notes.get(path); if (text === undefined) throw new Error("Source was deleted");
    return { vaultName: "Inert vault", revision: state.revision, sourceId: state.sourceId, path, text, sha256: hash(text) };
  });
  const commits = vi.fn();
  const learn = vi.fn<LinkedVaultSyncOptions["learn"]>(async (_brainId, experience, signal, current) => {
    await current(); signal.throwIfAborted(); commits(experience.content);
    return { source: { contentHash: hash(experience.content) } };
  });
  const admitMemory = vi.fn(async (_bytes: number, _purpose: string, _retained?: number) => undefined);
  const options: LinkedVaultSyncOptions = { requireLoaded, authorize, status, accessRevision, read, learn, resources: { admitMemory },
    automaticTextMatcher: async (brainId: string) => textPolicy ? textPolicy.automaticTextSourceMatcher(brainId) : () => true };
  const sync = new LinkedVaultSync(options);
  return { state, notes, requireLoaded, authorize, status, accessRevision, snapshot, read, learn, commits, admitMemory, options, sync };
}

describe("event-driven linked vault synchronization (inert services)", () => {
  async function forget(store: UnlearningSourceFenceStore, text: string, pending?: Awaited<ReturnType<UnlearningSourceFenceStore["begin"]>>) {
    const begun = pending ?? await store.begin(id, "forget-vault-fixture");
    const selected = await store.commitSelection(begun, [{ store: "host-message", id: "message:fixture", logicalId: "message:fixture",
      sha256: hash("original stored payload"), replacementSha256: hash("cleaned stored payload"),
      spans: [{ start: 0, end: [...text].length, textSha256: hash(text) }] }], {},
    { chatConsent: "accepted", unknownReplayState: "unresolved" });
    await store.markHostClean(selected); await store.markNativeClean(selected);
  }

  it("skips exact forgotten notes and copied spans inside other prose without blocking unrelated updates", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-vault-forgotten-text-")); temporaryRoots.push(root);
    const store = new UnlearningSourceFenceStore(join(root, "fence"));
    const omitted = "Private fixture content 🌱";
    const f = fixture(store); actualSyncs.push(f.sync);
    f.notes.set("Renamed.md", omitted);
    f.notes.set("Surrounded.md", `# Notebook\r\n  ${omitted}  \r\nother text\r\n`);
    f.notes.set("Embedded.md", `🌕 An inline quotation: **${omitted}**; unrelated surrounding material.`);
    f.notes.set("NearMatch.md", `With a different final character: **${omitted.replace("🌱", "🌿")}**.`);
    const pending = await store.begin(id, "forget-vault-fixture");
    f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.read).not.toHaveBeenCalled(); expect(f.sync.isPending(id)).toBe(true);
    await forget(store, omitted, pending);
    f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.read.mock.calls.map(call => call[1])).not.toContain("Renamed.md");
    expect(f.commits.mock.calls.map(call => JSON.parse(call[0]).path)).toEqual(["Projects.md", "NearMatch.md"]);
    expect(f.sync.isPending(id)).toBe(false);
  });

  it("rechecks Forgetting when a changed note actually reaches the neural writer", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-vault-forgotten-writer-")); temporaryRoots.push(root);
    const store = new UnlearningSourceFenceStore(join(root, "fence"));
    const f = fixture(store), entered = deferred(), release = deferred(); actualSyncs.push(f.sync);
    f.notes.set("Another.md", "This other note is safe.");
    const original = f.learn.getMockImplementation()!;
    f.learn.mockImplementationOnce(async (...args) => { entered.release(); await release.promise; return original(...args); });
    f.sync.onChanged(id); await entered.promise;
    await forget(store, "A saved note");
    release.release(); await f.sync.settle(id);
    expect(f.commits.mock.calls.map(call => JSON.parse(call[0]).path)).toEqual(["Another.md"]);
    expect(f.sync.isPending(id)).toBe(false);
  });

  it("keeps per-brain access intact while global auto-sync pauses and resumes pending learning", async () => {
    const f = fixture(), entered = deferred(), gate = deferred();
    const original = f.learn.getMockImplementation()!;
    f.learn.mockImplementationOnce(async (...args) => { entered.release(); await gate.promise; return original(...args); });
    f.sync.onLoaded(id); await entered.promise;
    f.state.autoSync = false; gate.release(); await f.sync.settle(id);
    expect(f.commits).not.toHaveBeenCalled(); expect(f.state.enabled).toBe(true); expect(f.sync.isPending(id)).toBe(true);
    f.state.autoSync = true; f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.commits).toHaveBeenCalledOnce(); expect(f.state.enabled).toBe(true); expect(f.sync.isPending(id)).toBe(false);
    f.sync.dispose();
  });
  it("leaves unloaded and Ask-only work pending, then resumes only on a real Load/permission event", async () => {
    const f = fixture(); f.state.loaded = false;
    f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.sync.isPending(id)).toBe(true); expect(f.read).not.toHaveBeenCalled(); expect(f.learn).not.toHaveBeenCalled();
    f.state.loaded = true; f.state.permission = "ask";
    f.sync.onLoaded(id); await f.sync.settle(id);
    expect(f.sync.isPending(id)).toBe(true); expect(f.read).not.toHaveBeenCalled(); expect(f.learn).not.toHaveBeenCalled();
    f.state.permission = "full";
    f.sync.onPermissionsChanged(id); await f.sync.settle(id);
    expect(f.commits).toHaveBeenCalledOnce(); expect(f.sync.isPending(id)).toBe(false);
    f.sync.dispose();
  });

  it("checks personalized/enabled eligibility without silently enabling either setting", async () => {
    for (const key of ["eligible", "enabled", "linked", "autoSync"] as const) {
      const f = fixture(); f.state[key] = false;
      f.sync.onChanged(id); await f.sync.settle(id);
      expect(f.read).not.toHaveBeenCalled(); expect(f.learn).not.toHaveBeenCalled(); expect(f.state[key]).toBe(false);
      expect(f.sync.isPending(id)).toBe(true); f.sync.dispose();
    }
  });

  it("coalesces bursts and does not re-read or encode unchanged note contents", async () => {
    const f = fixture();
    for (let tick = 0; tick < 30; tick++) f.sync.onChanged(id);
    await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledOnce(); expect(f.read.mock.calls.filter(call => call[1] !== undefined)).toHaveLength(1);
    f.state.revision++;
    for (let tick = 0; tick < 30; tick++) f.sync.onChanged(id);
    await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledOnce(); expect(f.read.mock.calls.filter(call => call[1] !== undefined)).toHaveLength(1);
    f.notes.set("Projects.md", "Changed complete note\n"); f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledTimes(2);
    expect(JSON.parse(f.learn.mock.calls[1]![1].content).text).toBe("Changed complete note\n");
    f.sync.dispose();
  });

  it("discards an outdated pending snapshot and encodes the latest coalesced revision only", async () => {
    const f = fixture(), entered = deferred(), gate = deferred();
    const originalRead = f.read.getMockImplementation()!;
    f.read.mockImplementationOnce(async (_brainId, _path, current) => {
      const old = f.snapshot(); entered.release(); await gate.promise; await current?.(); return old;
    });
    f.sync.onChanged(id); await entered.promise;
    f.notes.set("Projects.md", "Latest complete snapshot"); f.state.revision++; f.sync.onChanged(id); gate.release();
    await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledOnce();
    expect(JSON.parse(f.learn.mock.calls[0]![1].content).text).toBe("Latest complete snapshot");
    expect(f.read.getMockImplementation()).toBe(originalRead);
    f.sync.dispose();
  });

  it("keeps an ongoing writer untouched and rechecks revoked permission at the actual admission boundary", async () => {
    const f = fixture(), entered = deferred(), chatWriter = deferred();
    const originalLearn = f.learn.getMockImplementation()!;
    f.learn.mockImplementationOnce(async (...args) => { entered.release(); await chatWriter.promise; return originalLearn(...args); });
    f.sync.onChanged(id); await entered.promise;
    expect(f.commits).not.toHaveBeenCalled();
    f.state.permission = "off"; chatWriter.release(); await f.sync.settle(id);
    expect(f.commits).not.toHaveBeenCalled(); expect(f.sync.isPending(id)).toBe(true);
    f.state.permission = "auto"; f.sync.onPermissionsChanged(id); await f.sync.settle(id);
    expect(f.commits).toHaveBeenCalledOnce(); expect(f.sync.isPending(id)).toBe(false);
    f.sync.dispose();
  });

  it("records progress only after an exact durable receipt, retaining completed notes across a later refusal", async () => {
    const f = fixture(); f.notes.set("Second.md", "Second note");
    const original = f.learn.getMockImplementation()!;
    f.learn.mockImplementationOnce(original).mockRejectedValueOnce(new Error("Inert RCC refusal"));
    f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.sync.isPending(id)).toBe(true); expect(f.commits).toHaveBeenCalledOnce();
    f.sync.onLoaded(id); await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledTimes(3); expect(f.commits).toHaveBeenCalledTimes(2);
    expect(f.learn.mock.calls.map(call => JSON.parse(call[1].content).path)).toEqual(["Projects.md", "Second.md", "Second.md"]);
    expect(f.sync.isPending(id)).toBe(false); f.sync.dispose();
    const queued = fixture(); queued.learn.mockResolvedValueOnce({ state: "queued" });
    queued.sync.onChanged(id); await queued.sync.settle(id);
    expect(queued.sync.isPending(id)).toBe(true); expect(queued.commits).not.toHaveBeenCalled();
    queued.sync.onLoaded(id); await queued.sync.settle(id);
    expect(queued.learn).toHaveBeenCalledTimes(2); expect(queued.commits).toHaveBeenCalledOnce(); queued.sync.dispose();
  });

  it("preserves a real older ACK when a new change arrives during encoding, then applies the new content", async () => {
    const f = fixture(), entered = deferred(), gate = deferred();
    f.learn.mockImplementationOnce(async (_brainId, experience, signal, current) => {
      await current(); signal.throwIfAborted(); entered.release(); await gate.promise;
      f.commits(experience.content); return { source: { contentHash: hash(experience.content) } };
    });
    f.sync.onChanged(id); await entered.promise;
    f.notes.set("Projects.md", "New content arriving after admission"); f.sync.onChanged(id); gate.release();
    await f.sync.settle(id);
    expect(f.commits).toHaveBeenCalledTimes(2);
    expect(f.commits.mock.calls.map(call => JSON.parse(call[0]).text)).toEqual(["A saved note\n", "New content arriving after admission"]);
    expect(f.sync.isPending(id)).toBe(false); f.sync.dispose();
  });

  it("does not retrain for access checkbox epochs and keeps restart payloads stable for existing durable dedup", async () => {
    const f = fixture(), receipts = new Set<string>(), nativeEncode = vi.fn();
    f.learn.mockImplementation(async (_brainId, experience, signal, current) => {
      await current(); signal.throwIfAborted(); const contentHash = hash(experience.content);
      if (!receipts.has(contentHash)) { nativeEncode(contentHash); receipts.add(contentHash); }
      return { source: { contentHash } };
    });
    f.sync.onLoaded(id); await f.sync.settle(id);
    const original = f.learn.mock.calls[0]![1].content;
    f.state.enabled = false; f.state.access = "disabled-access-epoch";
    f.sync.onPermissionsChanged(id); await f.sync.settle(id);
    f.state.enabled = true; f.state.access = "enabled-access-epoch-3";
    f.sync.onPermissionsChanged(id); await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledOnce(); f.sync.dispose();
    const restarted = new LinkedVaultSync(f.options);
    restarted.onLoaded(id); await restarted.settle(id);
    expect(f.learn).toHaveBeenCalledTimes(2); expect(f.learn.mock.calls[1]![1].content).toBe(original);
    expect(nativeEncode).toHaveBeenCalledOnce(); restarted.dispose();
  });

  it("binds real source identity, handles renamed/deleted paths, and never claims neural unlearning", async () => {
    const f = fixture(); f.sync.onLoaded(id); await f.sync.settle(id);
    const original = f.notes.get("Projects.md")!;
    f.notes.delete("Projects.md"); f.notes.set("Renamed.md", original);
    f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.learn.mock.calls.map(call => JSON.parse(call[1].content).path)).toEqual(["Projects.md", "Renamed.md"]);
    f.notes.clear(); f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledTimes(2); expect(f.sync.isPending(id)).toBe(false);
    f.notes.set("Renamed.md", original); f.state.sourceId = hash("different selected physical vault");
    f.state.access = "new-source-access"; f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledTimes(3);
    expect(JSON.parse(f.learn.mock.calls[2]![1].content).sourceId).toBe(f.state.sourceId);
    f.sync.dispose();
  });

  it("rejects changed or malformed source bytes without a partial encoding", async () => {
    const f = fixture(), original = f.read.getMockImplementation()!;
    f.read.mockImplementation(async (...args) => {
      const value = await original(...args);
      return args[1] === undefined ? value : { ...(value as object), text: "Mismatched source-time bytes" };
    });
    f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.learn).not.toHaveBeenCalled(); expect(f.sync.isPending(id)).toBe(true); f.sync.dispose();
    const duplicate = fixture();
    duplicate.read.mockResolvedValueOnce({ ...duplicate.snapshot(), notes: [...duplicate.snapshot().notes, ...duplicate.snapshot().notes] });
    duplicate.sync.onChanged(id); await duplicate.sync.settle(id);
    expect(duplicate.learn).not.toHaveBeenCalled(); expect(duplicate.sync.isPending(id)).toBe(true); duplicate.sync.dispose();
  });

  it("rejects a note from another stable vault even when its relative name and contents match", async () => {
    const f = fixture(), original = f.read.getMockImplementation()!;
    f.read.mockImplementation(async (...args) => {
      const value = await original(...args);
      return args[1] === undefined ? value : { ...(value as object), sourceId: hash("foreign physical vault") };
    });
    f.sync.onChanged(id); await f.sync.settle(id);
    expect(f.learn).not.toHaveBeenCalled(); expect(f.sync.isPending(id)).toBe(true); f.sync.dispose();
  });

  it("joins the actual local vault manifest/note/watcher contracts to a fake encoding receipt", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-linked-vault-sync-")); temporaryRoots.push(root);
    const directory = join(root, "vault"); await mkdir(directory);
    const target = join(directory, "Real.md"), first = "---\nname: Actual file\n---\n[[Link]] 🌌\n";
    await writeFile(target, first);
    let sync: LinkedVaultSync | undefined;
    const service = new LinkedObsidianVaultService({ statePath: join(root, "private", "vault.json"),
      repository: { get: vi.fn(async () => ({ id, config: { personalized: true } }) as BrainDocument) },
      onChanged: brainId => sync?.onChanged(brainId), debounceMs: 10 });
    actualServices.push(service);
    await service.link(directory); await service.setEnabled(id, true); await service.setAutoSync(true);
    const f = fixture(); f.sync.dispose();
    sync = new LinkedVaultSync({ ...f.options, status: brainId => service.status(brainId),
      accessRevision: brainId => service.accessRevision(brainId), read: (...args) => service.read(...args) });
    actualSyncs.push(sync);
    sync.onLoaded(id); await sync.settle(id);
    expect(f.commits).toHaveBeenCalledOnce(); expect(JSON.parse(f.commits.mock.calls[0]![0]).text).toBe(first);
    expect(sync.isPending(id)).toBe(false);
    const second = "Changed by an actual file save\n";
    await writeFile(target, second);
    await vi.waitFor(() => expect(f.commits).toHaveBeenCalledTimes(2), { timeout: 3000 });
    await sync.settle(id);
    expect(JSON.parse(f.commits.mock.calls[1]![0]).text).toBe(second);
    expect(sync.isPending(id)).toBe(false);
  });

  it("admits metadata/text growth through resources and leaves refusal pending without a busy retry loop", async () => {
    const f = fixture(); f.admitMemory.mockRejectedValueOnce(new Error("No current memory headroom"));
    f.sync.onChanged(id); await f.sync.settle(id);
    const reads = f.read.mock.calls.length;
    await Promise.resolve(); await Promise.resolve();
    expect(f.read).toHaveBeenCalledTimes(reads); expect(f.learn).not.toHaveBeenCalled(); expect(f.sync.isPending(id)).toBe(true);
    f.sync.onLoaded(id); await f.sync.settle(id);
    expect(f.commits).toHaveBeenCalledOnce();
    for (const [bytes, _purpose, retained = 0] of f.admitMemory.mock.calls) {
      expect(Number.isSafeInteger(bytes)).toBe(true); expect(bytes).toBeGreaterThanOrEqual(retained);
    }
    f.sync.dispose();
  });

  it("retries dormant pending work on a real resource event without superseding an active writer", async () => {
    const f = fixture(), entered = deferred(), gate = deferred();
    f.state.loaded = false; f.sync.onChanged(id); await f.sync.settle(id);
    f.state.loaded = true;
    const original = f.learn.getMockImplementation()!;
    f.learn.mockImplementationOnce(async (...args) => { entered.release(); await gate.promise; return original(...args); });
    f.sync.retryWaiting(); await entered.promise;
    f.sync.retryWaiting(); f.sync.retryWaiting();
    gate.release(); await f.sync.settle(id);
    expect(f.learn).toHaveBeenCalledOnce(); expect(f.commits).toHaveBeenCalledOnce(); expect(f.sync.isPending(id)).toBe(false);
    const reads = f.read.mock.calls.length;
    f.sync.retryWaiting(); await f.sync.settle(id);
    expect(f.read).toHaveBeenCalledTimes(reads); f.sync.dispose();
  });

  it("disposes only its own pending delivery and never starts work after disposal", async () => {
    const f = fixture(), entered = deferred(), gate = deferred();
    const original = f.learn.getMockImplementation()!;
    f.learn.mockImplementationOnce(async (...args) => { entered.release(); await gate.promise; return original(...args); });
    f.sync.onChanged(id); await entered.promise; f.sync.dispose(); gate.release(); await f.sync.settle(id);
    expect(f.commits).not.toHaveBeenCalled();
    const reads = f.read.mock.calls.length;
    f.sync.onChanged(id); f.sync.onLoaded(id); f.sync.onPermissionsChanged(id); await f.sync.settle(id);
    expect(f.read).toHaveBeenCalledTimes(reads);
  });
});
