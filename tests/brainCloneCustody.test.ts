import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rename, rm, symlink, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrainCloneCustody } from "../src/main/brainCloneCustody";

const MARKER = ".omni-clone-owner.json";
describe("owned incomplete copy custody (fake files, no engine)", () => {
  let root: string;
  beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "omni-clone-custody-")); });
  afterEach(async () => { await rm(root, { recursive: true, force: true }); });
  const absent = async (path: string) => expect(readFile(path)).rejects.toMatchObject({ code: "ENOENT" });
  const journal = async () => {
    const name = (await readdir(join(root, ".clone-operations"))).find(value => value.endsWith(".json"))!;
    const path = join(root, ".clone-operations", name);
    return { path, value: JSON.parse(await readFile(path, "utf8")) };
  };
  it("reserves only a new exact target and ordinary cancellation removes its own partial bytes", async () => {
    const targetId = randomUUID(), removed = vi.fn(async () => undefined);
    const custody = new BrainCloneCustody(root, { removed });
    const operation = await custody.begin("source", targetId, "duplicate");
    await writeFile(join(root, targetId, "brain.json"), '{"fixture":"partial"}');
    expect(await custody.pending(targetId)).toBe(true);
    await operation.abort();
    await absent(join(root, targetId, "brain.json"));
    expect(removed).toHaveBeenCalledExactlyOnceWith(targetId);
    expect(await readdir(join(root, ".clone-operations"))).toEqual([]);
  });
  it("recovers an abandoned partial instance and leaves original and unrelated files intact", async () => {
    const targetId = randomUUID();
    await mkdir(join(root, "source")); await writeFile(join(root, "source", "brain.json"), "original");
    await mkdir(join(root, "user-instance")); await writeFile(join(root, "user-instance", "brain.json"), "user");
    const custody = new BrainCloneCustody(root);
    await custody.begin("source", targetId, "duplicate");
    await writeFile(join(root, targetId, "brain.json"), "partial metadata");
    await mkdir(join(root, targetId, ".engine-fixture.clone-next"));
    await writeFile(join(root, targetId, ".engine-fixture.clone-next", "fake.bin"), "not a model");
    await new BrainCloneCustody(root, { isOwnerAlive: () => false }).recover();
    await absent(join(root, targetId, "brain.json"));
    expect(await readFile(join(root, "source", "brain.json"), "utf8")).toBe("original");
    expect(await readFile(join(root, "user-instance", "brain.json"), "utf8")).toBe("user");
  });
  it("never recovers an operation while its owner may still be alive", async () => {
    const targetId = randomUUID();
    const custody = new BrainCloneCustody(root, { isOwnerAlive: () => true });
    await custody.begin("source", targetId, "fork"); await writeFile(join(root, targetId, "brain.json"), "active");
    await custody.recover();
    expect(await readFile(join(root, targetId, "brain.json"), "utf8")).toBe("active");
    expect(await custody.pending(targetId)).toBe(true);
  });
  it("commits before removing custody and a late abort cannot remove the completed instance", async () => {
    const targetId = randomUUID(), custody = new BrainCloneCustody(root, { isOwnerAlive: () => false });
    const operation = await custody.begin("source", targetId, "duplicate");
    await writeFile(join(root, targetId, "brain.json"), "complete");
    await operation.complete(); await operation.abort(); await custody.recover();
    expect(await readFile(join(root, targetId, "brain.json"), "utf8")).toBe("complete");
    expect(await custody.pending(targetId)).toBe(false);
    await absent(join(root, targetId, MARKER));
  });
  it("does not make staged fork metadata visible after its Main publication authority has expired", async () => {
    const targetId = randomUUID(), custody = new BrainCloneCustody(root);
    const operation = await custody.begin("source", targetId, "fork");
    await writeFile(join(root, targetId, "brain.json"), "unpublished fixture data");
    await expect(operation.complete(async () => { throw new Error("The reviewed pairing expired."); }))
      .rejects.toThrow("The reviewed pairing expired.");
    expect(await custody.pending(targetId)).toBe(true);
    await operation.writerUnwound();
    expect(await operation.abort()).toMatchObject({ state: "removed" });
    await absent(join(root, targetId, "brain.json"));
  });
  it("preserves committed output after a crash between commit and metadata cleanup", async () => {
    const targetId = randomUUID(), custody = new BrainCloneCustody(root);
    await custody.begin("source", targetId, "duplicate"); await writeFile(join(root, targetId, "brain.json"), "complete");
    const saved = await journal(); await writeFile(saved.path, JSON.stringify({ ...saved.value, phase: "complete" }));
    await new BrainCloneCustody(root, { isOwnerAlive: () => false }).recover();
    expect(await readFile(join(root, targetId, "brain.json"), "utf8")).toBe("complete");
    await absent(saved.path); await absent(join(root, targetId, MARKER));
  });
  it("preserves a reused target directory instead of trusting its former name", async () => {
    const targetId = randomUUID(), warning = vi.fn();
    await new BrainCloneCustody(root).begin("source", targetId, "duplicate");
    await rename(join(root, targetId), join(root, "retained-old-target"));
    await mkdir(join(root, targetId)); await writeFile(join(root, targetId, "brain.json"), "user replacement");
    await new BrainCloneCustody(root, { isOwnerAlive: () => false, warning }).recover();
    expect(await readFile(join(root, targetId, "brain.json"), "utf8")).toBe("user replacement");
    expect(warning).toHaveBeenCalled(); expect((await journal()).value.targetId).toBe(targetId);
  });
  it("does not take ownership of an existing user target", async () => {
    const targetId = randomUUID(); await mkdir(join(root, targetId)); await writeFile(join(root, targetId, "brain.json"), "user");
    await expect(new BrainCloneCustody(root).begin("source", targetId, "duplicate")).rejects.toThrow("already exists");
    expect(await readFile(join(root, targetId, "brain.json"), "utf8")).toBe("user");
  });
  it("cleans an empty prepared target, but never recursively removes an unmarked populated one", async () => {
    const targetId = randomUUID(); await new BrainCloneCustody(root).begin("source", targetId, "duplicate");
    const saved = await journal(); await writeFile(saved.path, JSON.stringify({ ...saved.value, phase: "prepared" }));
    await unlink(join(root, targetId, MARKER)); await writeFile(join(root, targetId, "user.txt"), "keep");
    await new BrainCloneCustody(root, { isOwnerAlive: () => false }).recover();
    expect(await readFile(join(root, targetId, "user.txt"), "utf8")).toBe("keep");
    await unlink(join(root, targetId, "user.txt"));
    await new BrainCloneCustody(root, { isOwnerAlive: () => false }).recover();
    await absent(saved.path); expect(await readdir(root)).not.toContain(targetId);
  });
  it("finishes cleanup after an interruption following exact-target quarantine", async () => {
    const targetId = randomUUID(); await new BrainCloneCustody(root).begin("source", targetId, "duplicate");
    await writeFile(join(root, targetId, "brain.json"), "partial");
    const saved = await journal(), held = join(root, ".clone-operations", `discard-${saved.value.operationId}`);
    await rename(join(root, targetId), held);
    await new BrainCloneCustody(root, { isOwnerAlive: () => false }).recover();
    expect(await readdir(join(root, ".clone-operations"))).toEqual([]);
  });
  it("keeps the receipt while installation-private cleanup is unavailable, then retires it", async () => {
    const targetId = randomUUID(); await new BrainCloneCustody(root).begin("source", targetId, "duplicate");
    await new BrainCloneCustody(root, { isOwnerAlive: () => false, removed: async () => false }).recover();
    expect(await readdir(root)).not.toContain(targetId); const saved = await journal();
    const removed = vi.fn(async () => true);
    await new BrainCloneCustody(root, { isOwnerAlive: () => false, removed }).recover();
    expect(removed).toHaveBeenCalledExactlyOnceWith(targetId); await absent(saved.path);
  });
  it("preserves malformed custody and refuses marker path traversal", async () => {
    const targetId = randomUUID(), custody = new BrainCloneCustody(root, { isOwnerAlive: () => false });
    await custody.begin("source", targetId, "duplicate");
    const marker = join(root, targetId, MARKER), value = JSON.parse(await readFile(marker, "utf8"));
    await writeFile(marker, JSON.stringify({ ...value, operationId: "../../user" }));
    await expect(custody.pending(targetId)).rejects.toThrow("Invalid clone visibility custody");
    await custody.recover(); expect(await readdir(root)).toContain(targetId);
  });
  it("preserves an empty directory when interruption occurred before durable identity ownership", async () => {
    const targetId = randomUUID(); await new BrainCloneCustody(root).begin("source", targetId, "duplicate");
    const saved = await journal();
    const { targetIdentity: _identity, ...prepared } = saved.value;
    await writeFile(saved.path, JSON.stringify({ ...prepared, phase: "prepared" }));
    await unlink(join(root, targetId, MARKER));
    await new BrainCloneCustody(root, { isOwnerAlive: () => false }).recover();
    expect(await readdir(root)).toContain(targetId);
    expect((await journal()).value.targetIdentity).toBeUndefined();
  });
  it("refuses a symlinked marker without following or deleting its destination", async () => {
    const targetId = randomUUID(); await new BrainCloneCustody(root).begin("source", targetId, "duplicate");
    const marker = join(root, targetId, MARKER), other = join(root, "user.json");
    await writeFile(other, await readFile(marker)); await unlink(marker); await symlink(other, marker);
    await new BrainCloneCustody(root, { isOwnerAlive: () => false }).recover();
    expect(await readdir(root)).toContain(targetId); expect(JSON.parse(await readFile(other, "utf8")).targetId).toBe(targetId);
  });
});
