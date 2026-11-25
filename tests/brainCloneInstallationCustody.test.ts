import { createHash, randomUUID } from "node:crypto";
import { lstat, mkdir, mkdtemp, open, readFile, readdir, realpath, rename, rm, symlink, unlink, writeFile, type FileHandle } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrainCloneCustody, BrainCloneTargetExistsError, requireBrainCloneHandle, requireBrainCloneRemovalIntent, requireBrainCloneRemovalProof,
  type BrainCloneHandle, type BrainCloneRemovalIntent, type BrainCloneRemovalProof } from "../src/main/brainCloneCustody";

// Real private files only: no Repository/Registry/source/model is manufactured.
// Accounting callbacks exercise the typed removal boundary, not actual quota retirement.
describe("file-only installation cleanup custody", () => {
  let root: string;
  beforeEach(async () => { root = await realpath(await mkdtemp(join(tmpdir(), "omni-installation-custody-"))); });
  afterEach(async () => { vi.restoreAllMocks(); await rm(root, { recursive: true, force: true }); });
  const journal = async (operation: BrainCloneHandle) => {
    const path = join(root, ".clone-operations", `${operation.binding().operationId}.json`);
    return { path, value: JSON.parse(await readFile(path, "utf8")) };
  };
  const absent = async (path: string) => expect(lstat(path)).rejects.toMatchObject({ code: "ENOENT" });
  const allowFileOnlyRemoval = async (intent: BrainCloneRemovalIntent) => { requireBrainCloneRemovalIntent(intent); intent.require(); return true; };

  it("reserves a same-original non-UUID import without weakening fork/duplicate or taking a collision", async () => {
    const custody = new BrainCloneCustody(root), id = "original.saved-id";
    const operation = await custody.beginImport(id, id);
    requireBrainCloneHandle(operation);
    expect(operation.binding()).toMatchObject({ sourceId: id, targetId: id, kind: "import", root });
    expect(Object.isFrozen(operation.binding())).toBe(true);
    expect(Object.isFrozen(operation.binding().targetIdentity)).toBe(true);
    await writeFile(join(root, id, "original.txt"), "unchanged file-only import");
    await expect(custody.beginImport(id, id)).rejects.toBeInstanceOf(BrainCloneTargetExistsError);
    const uuid = randomUUID();
    await expect(custody.begin(uuid, uuid, "duplicate")).rejects.toThrow(/identity is invalid/);
    await expect(custody.begin("source", "not-a-uuid", "fork")).rejects.toThrow(/identity is invalid/);
    expect(await readFile(join(root, id, "original.txt"), "utf8")).toBe("unchanged file-only import");
    await operation.writerUnwound(); expect(await operation.abort()).toEqual({ state: "removed" });
  });

  it("pins the immutable actual operation while mutable accounting selectors require writer unwind and cleanup ACK", async () => {
    let proof: BrainCloneRemovalProof | undefined;
    const removed = vi.fn(async (actual: BrainCloneRemovalProof) => { requireBrainCloneRemovalProof(actual); actual.require(); proof = actual; return false; });
    const operation = await new BrainCloneCustody(root, { beforeRemove: allowFileOnlyRemoval, removedProof: removed }).beginImport("same", "same");
    const initial = operation.binding(), expected = "a".repeat(64);
    await expect(operation.referenceAccounting(randomUUID())).rejects.toThrow(/another operation/);
    await operation.referenceAccounting(initial.operationId); await operation.expectPublication(expected);
    expect(operation.binding()).toBe(initial);
    expect(operation.binding()).not.toHaveProperty("expectedFinalDocumentSha256");
    expect((await journal(operation)).value).toMatchObject({ accountingOperationId: initial.operationId, expectedFinalDocumentSha256: expected });
    await writeFile(join(root, "same", "brain.json"), "incomplete");
    await expect(operation.abort()).rejects.toThrow(/writer must unwind/);
    expect(removed).not.toHaveBeenCalled(); expect(await readFile(join(root, "same", "brain.json"), "utf8")).toBe("incomplete");
    await operation.writerUnwound();
    await expect(operation.expectPublication(expected)).rejects.toThrow(/no longer accepts/);
    expect(await operation.abort()).toEqual({ state: "retained" });
    await absent(join(root, "same")); expect(removed).toHaveBeenCalledOnce();
    expect(proof!.binding()).toMatchObject({ ...initial, accountingOperationId: initial.operationId }); proof!.require();
    expect((await journal(operation)).value.removal).toEqual({ stage: "removed", method: "quarantine" });
    expect(() => requireBrainCloneHandle({ binding: () => initial })).toThrow(/actual privately issued/);
    expect(() => requireBrainCloneRemovalProof({ binding: () => proof!.binding(), require: () => undefined })).toThrow(/actual privately issued/);
    const recovered = vi.fn(async (actual: BrainCloneRemovalProof) => { actual.require(); expect(actual.binding()).toEqual(proof!.binding()); return true; });
    await new BrainCloneCustody(root, { isOwnerAlive: () => false, removedProof: recovered }).recover();
    expect(recovered).toHaveBeenCalledOnce(); await absent((await journalPath(initial.operationId)));
    expect(() => proof!.require()).toThrow(); // A retired journal is not a reusable deletion grant.
  });
  const journalPath = async (id: string) => join(root, ".clone-operations", `${id}.json`);

  it("resolves the exact final-document write before abort and never invokes auxiliary removal after a lost publication ACK", async () => {
    const removed = vi.fn(async () => undefined), removedProof = vi.fn(async () => true);
    const operation = await new BrainCloneCustody(root, { removed, removedProof }).beginImport("original", "original");
    await operation.referenceAccounting(operation.binding().operationId);
    const raw = Buffer.from('{"id":"original","config":{"storagePoolBytes":1234},"whitespace":"  €𐐀\\n"}\n');
    await operation.expectPublication(createHash("sha256").update(raw).digest("hex"));
    await writeFile(join(root, "original", "brain.json"), raw);
    // Simulates an actual final replace which succeeded before its caller ACK.
    expect((await journal(operation)).value.phase).toBe("copying");
    expect(await operation.abort()).toEqual({ state: "published" });
    expect(await operation.abort()).toEqual({ state: "published" });
    expect(await readFile(join(root, "original", "brain.json"))).toEqual(raw);
    expect(removed).not.toHaveBeenCalled(); expect(removedProof).not.toHaveBeenCalled();
    expect(await readdir(join(root, ".clone-operations"))).toEqual([]);
  });

  it("recovers only the exact durable quarantine after partial removal, without requiring a deleted ownership marker", async () => {
    const operation = await new BrainCloneCustody(root).beginImport("original", "original");
    await operation.referenceAccounting(operation.binding().operationId);
    await writeFile(join(root, "original", "remaining.txt"), "still-owned partial bytes");
    const selected = await journal(operation), held = join(root, ".clone-operations", `discard-${operation.binding().operationId}`);
    await rename(join(root, "original"), held);
    // Exact durable step reached before recursive removal began.
    await writeFile(selected.path, JSON.stringify({ ...selected.value, removal: { stage: "quarantined", method: "quarantine" } }));
    await unlink(join(held, ".omni-clone-owner.json"));
    const removed = vi.fn(async (proof: BrainCloneRemovalProof) => { proof.require(); expect(proof.binding().accountingOperationId).toBe(operation.binding().operationId); return true; });
    await new BrainCloneCustody(root, { isOwnerAlive: () => false, beforeRemove: allowFileOnlyRemoval, removedProof: removed }).recover();
    expect(removed).toHaveBeenCalledOnce(); await absent(held); await absent(selected.path);
    expect(await readdir(root)).toEqual([".clone-operations"]);
  });

  it("does not interpret owner session/PID data as permission while the real owner may still be alive", async () => {
    const operation = await new BrainCloneCustody(root, { beforeRemove: allowFileOnlyRemoval }).beginImport("original", "original");
    await operation.referenceAccounting(operation.binding().operationId); await operation.writerUnwound();
    const removed = vi.fn(async () => true);
    await new BrainCloneCustody(root, { isOwnerAlive: () => true, removedProof: removed }).recover();
    expect(removed).not.toHaveBeenCalled(); expect(await new BrainCloneCustody(root).pending("original")).toBe(true);
    await operation.abort(); // No accountant installed: bytes removed, durable receipt retained.
    expect((await journal(operation)).value.removal.stage).toBe("removed");
  });

  it("retains an accounted installation on ambiguous publication and on a reused target instead of freeing its charge", async () => {
    const removed = vi.fn(async () => true), warning = vi.fn();
    const custody = new BrainCloneCustody(root, { removedProof: removed });
    const operation = await custody.beginImport("original", "original");
    await operation.referenceAccounting(operation.binding().operationId); await operation.expectPublication("b".repeat(64));
    const user = join(root, "user-document.json"); await writeFile(user, "never delete through a link");
    await symlink(user, join(root, "original", "brain.json")); await operation.writerUnwound();
    await expect(operation.abort()).rejects.toThrow(/not a private regular/); expect(removed).not.toHaveBeenCalled();
    expect(await readFile(user, "utf8")).toBe("never delete through a link");
    await rename(join(root, "original"), join(root, "retained-original")); await mkdir(join(root, "original"));
    await writeFile(join(root, "original", "replacement.txt"), "unrelated replacement");
    await new BrainCloneCustody(root, { isOwnerAlive: () => false, removedProof: removed, warning }).recover();
    expect(warning).toHaveBeenCalled(); expect(removed).not.toHaveBeenCalled();
    expect(await readFile(join(root, "original", "replacement.txt"), "utf8")).toBe("unrelated replacement");
    expect((await journal(operation)).value.accountingOperationId).toBe(operation.binding().operationId);
  });

  it("revokes an actual removal proof when a replacement appears before the accounting transaction", async () => {
    let captured: BrainCloneRemovalProof | undefined;
    const removed = vi.fn(async (proof: BrainCloneRemovalProof) => {
      proof.require(); captured = proof;
      await mkdir(join(root, "original")); await writeFile(join(root, "original", "new.txt"), "preserve replacement");
      proof.require(); return true;
    });
    const operation = await new BrainCloneCustody(root, { beforeRemove: allowFileOnlyRemoval, removedProof: removed }).beginImport("original", "original");
    await operation.referenceAccounting(operation.binding().operationId); await operation.writerUnwound();
    await expect(operation.abort()).rejects.toThrow(/no longer absent/);
    expect(captured).toBeDefined(); expect(() => captured!.require()).toThrow(/no longer absent/);
    expect(await readFile(join(root, "original", "new.txt"), "utf8")).toBe("preserve replacement");
    expect((await journal(operation)).value.removal.stage).toBe("removed");
  });

  it("bounds the actual record read when its file grows after the opened size check", async () => {
    const operation = await new BrainCloneCustody(root).beginImport("original", "original");
    const selected = await journal(operation), before = await readFile(selected.path), probe = await open(selected.path, "r");
    const prototype = Object.getPrototypeOf(probe) as FileHandle, nativeRead = prototype.read;
    await probe.close();
    let suppliedBufferBytes = 0, readToEof = false, injected = false;
    vi.spyOn(prototype, "readFile").mockImplementation(async () => { readToEof = true; throw new Error("Unbounded readFile is forbidden in this control."); });
    vi.spyOn(prototype, "read").mockImplementation(async function (this: FileHandle, ...args: unknown[]) {
      if (!injected) {
        injected = true; suppliedBufferBytes = (args[0] as Buffer).byteLength;
        await writeFile(selected.path, Buffer.concat([before, Buffer.alloc(65_536, 32)]));
      }
      return Reflect.apply(nativeRead, this, args);
    });
    await expect(operation.validate()).rejects.toThrow(/changed while reading/);
    expect(injected).toBe(true); expect(readToEof).toBe(false);
    expect(suppliedBufferBytes).toBe(before.length); expect(suppliedBufferBytes).toBeLessThanOrEqual(16_384);
    expect((await lstat(join(root, "original"))).isDirectory()).toBe(true);
  });

  it("keeps every original byte before quarantine when pre-removal accounting fate is unavailable, then removes only after actual intent approval", async () => {
    let authorized = false;
    const beforeRemove = vi.fn(async (intent: BrainCloneRemovalIntent) => {
      requireBrainCloneRemovalIntent(intent); intent.require(); return authorized;
    });
    const afterRemoval = vi.fn(async (proof: BrainCloneRemovalProof) => { proof.require(); return true; });
    const operation = await new BrainCloneCustody(root, { beforeRemove, removedProof: afterRemoval }).beginImport("original", "original");
    await operation.referenceAccounting(operation.binding().operationId);
    const path = join(root, "original", "opaque.txt"), original = Buffer.from("  unfinished unchanged €𐐀\n");
    await writeFile(path, original); await operation.writerUnwound();
    expect(await operation.abort()).toEqual({ state: "retained" });
    expect(await readFile(path)).toEqual(original); expect(afterRemoval).not.toHaveBeenCalled();
    expect((await journal(operation)).value).not.toHaveProperty("removal");
    expect((await readdir(join(root, ".clone-operations"))).filter(name => name.startsWith("discard-"))).toEqual([]);
    expect(() => requireBrainCloneRemovalIntent({ binding: () => operation.binding(), require: () => undefined })).toThrow(/actual privately issued/);
    authorized = true;
    expect(await operation.abort()).toEqual({ state: "removed" });
    expect(beforeRemove).toHaveBeenCalledTimes(2); expect(afterRemoval).toHaveBeenCalledOnce(); await absent(join(root, "original"));
    const noHook = await new BrainCloneCustody(root, { removedProof: afterRemoval }).beginImport("absent-hook", "absent-hook");
    await noHook.referenceAccounting(noHook.binding().operationId); await writeFile(join(root, "absent-hook", "data.txt"), original);
    await noHook.writerUnwound(); expect(await noHook.abort()).toEqual({ state: "retained" });
    expect(await readFile(join(root, "absent-hook", "data.txt"))).toEqual(original); expect(afterRemoval).toHaveBeenCalledOnce();
  });

  it("rejects a final-document write during accounting admission without rebasing and resolves its real publication on the next retry", async () => {
    const final = Buffer.from('{"id":"original","receipt":"actual final file-only commit","value":1.0}\n');
    const document = join(root, "original", "brain.json"), removed = vi.fn(async () => true);
    const beforeRemove = vi.fn(async (intent: BrainCloneRemovalIntent) => {
      intent.require();
      await writeFile(document, final); // A real late final write, not a receipt flag.
      return true;
    });
    const operation = await new BrainCloneCustody(root, { beforeRemove, removedProof: removed }).beginImport("original", "original");
    await operation.referenceAccounting(operation.binding().operationId);
    await operation.expectPublication(createHash("sha256").update(final).digest("hex"));
    await writeFile(document, "old incomplete document"); await operation.writerUnwound();
    await expect(operation.abort()).rejects.toThrow(/publication\/custody file changed/);
    expect(beforeRemove).toHaveBeenCalledOnce(); expect(removed).not.toHaveBeenCalled();
    expect(await readFile(document)).toEqual(final); expect((await journal(operation)).value).not.toHaveProperty("removal");
    expect((await readdir(join(root, ".clone-operations"))).filter(name => name.startsWith("discard-"))).toEqual([]);
    expect(await operation.abort()).toEqual({ state: "published" });
    expect(beforeRemove).toHaveBeenCalledOnce(); expect(removed).not.toHaveBeenCalled();
    expect(await readFile(document)).toEqual(final); expect(await readdir(join(root, ".clone-operations"))).toEqual([]);
  });

  it("cannot complete an explicit import before its final host document is bound and verified", async () => {
    const custody = new BrainCloneCustody(root), operation = await custody.beginImport("original", "original");
    await expect(operation.complete()).rejects.toThrow(/exact final-document selector/);
    expect((await journal(operation)).value.phase).toBe("copying"); expect(await custody.pending("original")).toBe(true);
    const raw = Buffer.from('{"id":"original","name":"Data-only bound publication"}\n'), path = join(root, "original", "brain.json");
    await operation.expectPublication(createHash("sha256").update(raw).digest("hex"));
    await expect(operation.complete()).rejects.toThrow(/differs from its publication selector/);
    await writeFile(path, raw); await operation.complete();
    expect(await operation.abort()).toEqual({ state: "published" }); expect(await readFile(path)).toEqual(raw);
    expect(await custody.pending("original")).toBe(false); expect(await readdir(join(root, ".clone-operations"))).toEqual([]);
  });
});
