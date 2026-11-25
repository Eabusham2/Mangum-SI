/** Real local note files/watchers with metadata-only fake brains. No neural runs. */
import { createHash } from "node:crypto";
import { link, mkdir, mkdtemp, readFile, readdir, rename, rm, stat, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LinkedObsidianVaultService, type LinkedObsidianVaultManifest, type LinkedObsidianVaultNote } from "../src/main/linkedObsidianVault";
import type { BrainDocument } from "../src/shared/types";
import type { UserProfileResourceAdmission } from "../src/main/userProfileService";

const roots: string[] = [], services: LinkedObsidianVaultService[] = [];
afterEach(async () => { for (const service of services.splice(0)) service.dispose(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const hash = (text: string) => createHash("sha256").update(text).digest("hex");
async function fixture(resources: UserProfileResourceAdmission = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-linked-vault-")); roots.push(root);
  const directory = join(root, "vault"); await mkdir(directory);
  const flags = new Map([["personal", true], ["other", false]]), onChanged = vi.fn();
  const options = { statePath: join(root, "private", "link.json"), repository: { get: vi.fn(async (id: string) => ({ id, config: { personalized: flags.get(id) ?? false } }) as BrainDocument) }, resources, onChanged, debounceMs: 20 };
  const service = new LinkedObsidianVaultService(options); services.push(service);
  return { root, directory, flags, onChanged, options, service,
    reopen() { const value = new LinkedObsidianVaultService(options); services.push(value); return value; } };
}

describe("private linked Obsidian note scope", () => {
  it("rejects a stale reviewed settings change, including an Off→On→Off race", async () => {
    const f = await fixture(); await f.service.link(f.directory);
    const before = await f.service.status("personal");
    await f.service.setEnabled("personal", true); await f.service.setEnabled("personal", false);
    const guard = { expectedRevision: before.revision, assertCurrent: async () => undefined };
    await expect(f.service.setEnabled("personal", true, guard)).rejects.toThrow("changed");
    await expect(f.service.setAutoSync(true, guard)).rejects.toThrow("changed");
    await expect(f.service.unlink(guard)).rejects.toThrow("changed");
    expect(await f.service.status("personal")).toMatchObject({ linked: true, enabled: false, autoSync: false });
  });
  it("stores access separately for each AI and global auto-sync never grants or revokes that access", async () => {
    const f = await fixture(); f.flags.set("second-personal", true);
    await writeFile(join(f.directory, "note.md"), "Current note");
    await f.service.link(f.directory);
    expect(await f.service.status()).toMatchObject({ autoSync: false });
    await f.service.setEnabled("personal", true);
    await f.service.setAutoSync(true);
    expect(await f.service.status("personal")).toMatchObject({ enabled: true, autoSync: true });
    expect(await f.service.status("second-personal")).toMatchObject({ enabled: false, autoSync: true });
    await expect(f.service.read("second-personal", "note.md")).rejects.toThrow(/Enable vault access/);
    const authority = await f.service.accessRevision("personal");
    await f.service.setAutoSync(false);
    expect(await f.service.accessRevision("personal")).toBe(authority);
    expect(await f.service.read("personal", "note.md")).toMatchObject({ text: "Current note" });
    await f.service.write("personal", { path: "note.md", text: "Manual edit", expectedHash: hash("Current note") });
    await f.service.setEnabled("second-personal", true); await f.service.setEnabled("personal", false);
    expect(await f.service.status("personal")).toMatchObject({ enabled: false, autoSync: false });
    expect(await f.service.status("second-personal")).toMatchObject({ enabled: true, autoSync: false });
    f.service.dispose();
    const restored = f.reopen();
    expect(await restored.status("personal")).toMatchObject({ enabled: false, autoSync: false });
    expect(await restored.status("second-personal")).toMatchObject({ enabled: true, autoSync: false });
  });
  it("preserves previously enabled sync when opening the earlier combined-switch format", async () => {
    const f = await fixture(); await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    f.service.dispose();
    const saved = JSON.parse(await readFile(f.options.statePath, "utf8")); delete saved.autoSync;
    await writeFile(f.options.statePath, JSON.stringify(saved));
    const restored = f.reopen();
    expect(await restored.status("personal")).toMatchObject({ enabled: true, autoSync: true });
    expect(await restored.status("other")).toMatchObject({ enabled: false, autoSync: true });
  });
  it("links an empty folder, persists privately and restores a watcher without importing a facts copy", async () => {
    const f = await fixture(); expect(await f.service.link(f.directory)).toMatchObject({ linked: true, vaultName: "vault", enabled: false });
    await f.service.setEnabled("personal", true);
    expect((await f.service.read("personal") as LinkedObsidianVaultManifest).notes).toEqual([]);
    f.service.dispose(); const restored = f.reopen();
    expect(await restored.status("personal")).toMatchObject({ linked: true, eligible: true, enabled: true });
    await writeFile(join(f.directory, "saved.md"), "A saved note");
    f.onChanged.mockClear(); await writeFile(join(f.directory, "saved.md"), "A later saved note");
    await vi.waitFor(() => expect(f.onChanged).toHaveBeenCalledWith("personal"), { timeout: 3000 });
    expect(await readdir(join(f.root, "private"))).toEqual(["link.json"]);
    if (process.platform !== "win32") { expect((await stat(join(f.root, "private"))).mode & 0o777).toBe(0o700); expect((await stat(f.options.statePath)).mode & 0o777).toBe(0o600); }
  });
  it("requires the current personalized mode and explicit per-brain access for reads/writes", async () => {
    const f = await fixture(); await f.service.link(f.directory); await writeFile(join(f.directory, "note.md"), "Private text");
    await expect(f.service.read("personal", "note.md")).rejects.toThrow(/Enable vault access/);
    await expect(f.service.setEnabled("other", true)).rejects.toThrow(/Enable vault access/);
    await f.service.setEnabled("personal", true); expect(f.onChanged).toHaveBeenCalledWith("personal");
    f.flags.set("personal", false);
    await expect(f.service.read("personal", "note.md")).rejects.toThrow(/Enable vault access/);
    await expect(f.service.write("personal", { path: "note.md", text: "No", expectedHash: hash("Private text") })).rejects.toThrow(/Enable vault access/);
    expect(await readFile(join(f.directory, "note.md"), "utf8")).toBe("Private text");
  });
  it("returns a live contained manifest with exact hashes and untouched Unicode/frontmatter/wikilinks", async () => {
    const f = await fixture(); await mkdir(join(f.directory, "Folder")); await mkdir(join(f.directory, ".obsidian"));
    const text = "\ufeff---\r\nname: Example\r\n---\r\n\t[[Other]] 🌌\n";
    await writeFile(join(f.directory, "Folder", "Note.md"), text); await writeFile(join(f.directory, ".obsidian", "private.md"), "Excluded");
    await writeFile(join(f.directory, "image.png"), "Excluded attachment"); await writeFile(join(f.directory, "board.canvas"), "Excluded Canvas");
    await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    const manifest = await f.service.read("personal") as LinkedObsidianVaultManifest;
    expect(manifest.notes).toEqual([{ path: "Folder/Note.md", bytes: Buffer.byteLength(text), sha256: hash(text) }]);
    expect(manifest.sourceId).toMatch(/^[a-f0-9]{64}$/); expect(JSON.stringify(manifest).includes(f.root)).toBe(false);
    expect(await f.service.read("personal", "Folder/Note.md")).toMatchObject({ path: "Folder/Note.md", text, sha256: hash(text), sourceId: manifest.sourceId });
    await rename(join(f.directory, "Folder", "Note.md"), join(f.directory, "Folder", "Renamed.txt"));
    expect((await f.service.read("personal") as LinkedObsidianVaultManifest).notes[0]?.path).toBe("Folder/Renamed.txt");
  });
  it("keeps scope epochs separate from content revisions and stable source identity across checkbox changes", async () => {
    const f = await fixture(); await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    const authority = await f.service.accessRevision("personal"), before = await f.service.read("personal") as LinkedObsidianVaultManifest;
    await f.service.write("personal", { path: "new.md", text: "new note", expectedHash: null });
    expect(await f.service.accessRevision("personal")).toBe(authority); expect((await f.service.status("personal")).revision).toBeGreaterThan(before.revision);
    await f.service.setEnabled("personal", false); expect(await f.service.accessRevision("personal")).not.toBe(authority);
    await f.service.setEnabled("personal", true);
    expect((await f.service.read("personal") as LinkedObsidianVaultManifest).sourceId).toBe(before.sourceId);
    await f.service.unlink(); expect(await f.service.status("personal")).toMatchObject({ linked: false, enabled: false });
    await expect(f.service.read("personal")).rejects.toThrow(/Enable vault access/);
  });
  it("requires optimistic hashes, creates without overwrite, and preserves an existing note's permissions", async () => {
    const f = await fixture(); await writeFile(join(f.directory, "note.md"), "Original", { mode: 0o640 });
    await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    const note = await f.service.read("personal", "note.md") as LinkedObsidianVaultNote;
    await expect(f.service.write("personal", { path: "note.md", text: "Wrong", expectedHash: "0".repeat(64) })).rejects.toThrow(/no longer matches/);
    await expect(f.service.write("personal", { path: "note.md", text: "Wrong", expectedHash: null })).rejects.toThrow(/no longer matches/);
    await expect(f.service.write("personal", { path: "note.md", text: "Current", expectedHash: note.sha256 })).resolves.toMatchObject({ path: "note.md", sha256: hash("Current") });
    expect(await readFile(join(f.directory, "note.md"), "utf8")).toBe("Current");
    if (process.platform !== "win32") expect((await stat(join(f.directory, "note.md"))).mode & 0o777).toBe(0o640);
    await expect(f.service.write("personal", { path: "new.txt", text: "New", expectedHash: null })).resolves.toMatchObject({ sha256: hash("New") });
    expect((await readdir(f.directory)).sort()).toEqual(["new.txt", "note.md"]);
  });
  it("rechecks caller permission before returning private reads and immediately before write effects", async () => {
    const f = await fixture(); await writeFile(join(f.directory, "note.md"), "Original"); await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    let calls = 0; const revoke = async () => { if (++calls > 1) throw new Error("permission revoked"); };
    await expect(f.service.read("personal", "note.md", revoke)).rejects.toThrow(/permission revoked/);
    calls = 0; await expect(f.service.write("personal", { path: "note.md", text: "Denied", expectedHash: hash("Original") }, revoke)).rejects.toThrow(/permission revoked/);
    expect(await readFile(join(f.directory, "note.md"), "utf8")).toBe("Original"); expect(await readdir(f.directory)).toEqual(["note.md"]);
    // The permission callback can inspect its own current scope without a lock cycle.
    await expect(f.service.read("personal", "note.md", async () => { await f.service.accessRevision("personal"); })).resolves.toMatchObject({ text: "Original" });
  });
  it.skipIf(process.platform === "win32")("rejects traversal, hidden/config, symlink and hardlinked note access", async () => {
    const f = await fixture(); await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    const outside = join(f.root, "outside.md"); await writeFile(outside, "Outside"); await symlink(outside, join(f.directory, "linked.md"));
    await link(outside, join(f.directory, "hardlinked.md"));
    for (const path of ["../outside.md", "/outside.md", "C:\\outside.md", ".obsidian/settings.md", "Folder/../note.md", "board.canvas", "note.txt:secret"]) {
      await expect(f.service.read("personal", path)).rejects.toThrow();
      await expect(f.service.write("personal", { path, text: "Denied", expectedHash: null })).rejects.toThrow();
    }
    await expect(f.service.read("personal", "linked.md")).rejects.toThrow();
    await expect(f.service.read("personal", "hardlinked.md")).rejects.toThrow();
    expect(await readFile(outside, "utf8")).toBe("Outside");
  });
  it("preserves a newer human save made during the final asynchronous permission check", async () => {
    const f = await fixture(), target = join(f.directory, "note.md"); await writeFile(target, "Original");
    await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    let assertions = 0;
    await expect(f.service.write("personal", { path: "note.md", text: "AI replacement", expectedHash: hash("Original") }, async () => {
      if (++assertions === 2) await writeFile(target, "Newer human save during permission check");
    })).rejects.toThrow(/no longer matches/);
    expect(await readFile(target, "utf8")).toBe("Newer human save during permission check");
    expect(await readdir(f.directory)).toEqual(["note.md"]);
  });
  it("uses resource admission for large notes rather than imposing the old text-size allowance", async () => {
    const memory = vi.fn(async (_bytes: number, _purpose: string, _retained?: number) => undefined), f = await fixture({ admitMemory: memory });
    await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    const text = "🌌 multiline\n".repeat(110_000);
    await f.service.write("personal", { path: "large.md", text, expectedHash: null });
    expect((await f.service.read("personal", "large.md") as LinkedObsidianVaultNote).text).toBe(text);
    expect(memory.mock.calls.some(([bytes]) => bytes > 1_000_000)).toBe(true);
  });
  it("does not misreport a committed note as failed if subsequent metadata refresh is denied", async () => {
    let denyMetadata = false;
    const f = await fixture({ checkWrite: async () => { if (denyMetadata) throw new Error("metadata resource pressure"); } });
    await f.service.link(f.directory); await f.service.setEnabled("personal", true);
    let assertions = 0;
    const saved = await f.service.write("personal", { path: "saved.md", text: "Saved even if refresh is blocked", expectedHash: null }, async () => { if (++assertions > 1) denyMetadata = true; });
    expect(saved.warning).toMatch(/note was saved/i); expect(await readFile(join(f.directory, "saved.md"), "utf8")).toBe("Saved even if refresh is blocked");
    denyMetadata = false;
  });
  it("debounces actual saved-note events and never notifies a brain that is no longer personalized", async () => {
    const f = await fixture(); await f.service.link(f.directory); await f.service.setEnabled("personal", true); await Promise.resolve(); f.onChanged.mockClear();
    const before = (await f.service.status("personal")).revision;
    await writeFile(join(f.directory, "watched.md"), "first"); await writeFile(join(f.directory, "watched.md"), "second");
    await vi.waitFor(() => expect(f.onChanged).toHaveBeenCalledWith("personal"), { timeout: 3000 });
    expect((await f.service.status("personal")).revision).toBeGreaterThan(before);
    f.flags.set("personal", false); f.onChanged.mockClear(); await writeFile(join(f.directory, "watched.md"), "third");
    await vi.waitFor(async () => expect((await f.service.status("personal")).revision).toBeGreaterThan(before + 1), { timeout: 3000 });
    expect(f.onChanged).not.toHaveBeenCalled();
  });
});
