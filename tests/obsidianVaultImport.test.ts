import * as fs from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { TextDecoder } from "node:util";
import type { Dir } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ObsidianVaultImportError, readObsidianVault } from "../src/main/obsidianVaultImport";
import { UserProfileService } from "../src/main/userProfileService";

vi.mock("node:fs/promises", async importOriginal => {
  const original = await importOriginal<typeof import("node:fs/promises")>();
  return { ...original, open: vi.fn(original.open), opendir: vi.fn(original.opendir), lstat: vi.fn(original.lstat) };
});
const native = await vi.importActual<typeof import("node:fs/promises")>("node:fs/promises");
const roots: string[] = [];
afterEach(async () => {
  vi.mocked(fs.open).mockReset().mockImplementation(native.open);
  vi.mocked(fs.opendir).mockReset().mockImplementation(native.opendir);
  vi.mocked(fs.lstat).mockReset().mockImplementation(native.lstat);
  for (const root of roots.splice(0)) await native.rm(root, { recursive: true, force: true });
});
async function fixture() {
  const root = await fs.mkdtemp(join(tmpdir(), "omni-obsidian-import-")); roots.push(root);
  const vault = join(root, "My notes"); await fs.mkdir(vault);
  return { root, vault };
}
async function failure(operation: Promise<unknown>, code: ObsidianVaultImportError["code"], secrets: string[] = []) {
  const error = await operation.then(() => undefined, value => value);
  expect(error).toBeInstanceOf(ObsidianVaultImportError);
  expect(error.code).toBe(code);
  for (const secret of secrets) expect(error.message.includes(secret)).toBe(false);
}

describe("read-only explicit Obsidian text vault import", () => {
  it("preserves frontmatter, wikilinks, Unicode, BOM and raw Canvas/Base text with relative filename headers", async () => {
    const f = await fixture(); await fs.mkdir(join(f.vault, "Folder"));
    const markdown = '\ufeff---\r\nname: "Explicit user fact"\r\n---\r\n\t[[Folder/Other#Heading|label]] and ![[photo.png]] 🌌\n  indentation  \n';
    const canvas = '{"nodes":[{"type":"file","file":"../../outside.md"},{"type":"link","url":"https://example.invalid"}]}\n';
    const base = 'filters:\n  and:\n    - file.ext == "md"\n';
    await fs.writeFile(join(f.vault, "First.MD"), markdown);
    await fs.writeFile(join(f.vault, "Folder", "Other.markdown"), "other note\n");
    await fs.writeFile(join(f.vault, "plain.txt"), "plain text\n");
    await fs.writeFile(join(f.vault, "board.canvas"), canvas);
    await fs.writeFile(join(f.vault, "library.base"), base);
    const result = await readObsidianVault(f.vault);
    expect(result).toMatchObject({ vaultName: "My notes", noteCount: 5, skippedFileCount: 0, excludedDirectoryCount: 0 });
    expect(result.text).toContain(`## File: "First.MD"\n\n${markdown}\n\n`);
    expect(result.text).toContain('## File: "Folder/Other.markdown"\n\nother note\n');
    expect(result.text).toContain(canvas); expect(result.text).toContain(base);
    expect(result.text.includes(f.root)).toBe(false);
    expect(await fs.readFile(join(f.vault, "First.MD"), "utf8")).toBe(markdown);
    expect(await fs.readFile(join(f.vault, "board.canvas"), "utf8")).toBe(canvas);
    expect(await readObsidianVault(f.vault)).toEqual(result);
  });
  it("excludes hidden/config folders and reports unsupported attachments without reading their contents", async () => {
    const f = await fixture();
    for (const name of [".obsidian", ".git", ".trash", "node_modules"]) {
      await fs.mkdir(join(f.vault, name));
      await fs.writeFile(join(f.vault, name, "not-imported.md"), Buffer.from([0xff, 0xfe]));
    }
    await fs.writeFile(join(f.vault, "read.md"), "Actual note");
    await fs.writeFile(join(f.vault, ".private.md"), Buffer.from([0xff]));
    await fs.writeFile(join(f.vault, "photo.png"), Buffer.from([0xff]));
    await fs.writeFile(join(f.vault, "document.pdf"), Buffer.from([0xff]));
    await fs.writeFile(join(f.vault, "empty.txt"), " \t\r\n");
    const result = await readObsidianVault(f.vault);
    expect(result).toMatchObject({ noteCount: 1, skippedFileCount: 4, excludedDirectoryCount: 4 });
    expect(result.text).toContain("Actual note");
    expect(vi.mocked(fs.open).mock.calls.every(([path]) => !String(path).includes("not-imported.md"))).toBe(true);
  });
  it.skipIf(process.platform === "win32")("skips file/directory symlinks and hardlinks without opening outside notes", async () => {
    const f = await fixture(); const outside = join(f.root, "outside"); await fs.mkdir(outside);
    const secret = "outside-vault-secret"; await fs.writeFile(join(outside, "secret.md"), secret);
    await fs.writeFile(join(f.vault, "keep.md"), "Allowed");
    await fs.symlink(join(outside, "secret.md"), join(f.vault, "linked.md"));
    await fs.symlink(outside, join(f.vault, "linked-folder"));
    await fs.link(join(outside, "secret.md"), join(f.vault, "hardlinked.md"));
    const result = await readObsidianVault(f.vault);
    expect(result).toMatchObject({ noteCount: 1, skippedFileCount: 3 });
    expect(result.text.includes(secret)).toBe(false);
    expect(vi.mocked(fs.open).mock.calls.some(([path]) => String(path).includes("secret.md"))).toBe(false);
    const rootLink = join(f.root, "vault-link"); await fs.symlink(f.vault, rootLink);
    await failure(readObsidianVault(rootLink), "invalid", [f.root, secret]);
  });
  it("rejects invalid UTF-8 and never returns an earlier partial note snapshot", async () => {
    const f = await fixture();
    await fs.writeFile(join(f.vault, "a.md"), "An earlier valid note");
    await fs.writeFile(join(f.vault, "z.md"), Buffer.from([0xc3, 0x28]));
    await failure(readObsidianVault(f.vault), "invalid", [f.root, "An earlier valid note", "z.md"]);
    expect(await fs.readFile(join(f.vault, "a.md"), "utf8")).toBe("An earlier valid note");
  });
  it("imports text beyond the former character and byte limits when resources admit its complete working set", async () => {
    const f = await fixture(); const large = "🌌".repeat(800_001);
    await fs.writeFile(join(f.vault, "a.md"), "First note");
    await fs.writeFile(join(f.vault, "z.md"), large);
    let peak = 0, retained = 0;
    const imported = await readObsidianVault(f.vault, { admitMemory: async (bytes, _purpose, alreadyRetained = 0) => {
      expect(Number.isSafeInteger(bytes)).toBe(true);
      expect(bytes).toBeGreaterThanOrEqual(alreadyRetained);
      peak = Math.max(peak, bytes); retained = Math.max(retained, alreadyRetained);
    } });
    expect(imported.noteCount).toBe(2);
    expect(imported.text).toContain(`## File: "z.md"\n\n${large}\n\n`);
    expect(peak).toBeGreaterThan(imported.text.length * 2);
    expect(retained).toBeGreaterThan(large.length * 2);
    expect(await fs.readFile(join(f.vault, "z.md"), "utf8")).toBe(large);
    expect((await fs.readdir(f.vault)).sort()).toEqual(["a.md", "z.md"]);
  });
  it("uses resource refusal rather than a text cap and never returns or edits partial notes", async () => {
    const f = await fixture(); const large = "x".repeat(300_000);
    await fs.writeFile(join(f.vault, "a.md"), "First secret note");
    await fs.writeFile(join(f.vault, "z.md"), large);
    let refused = false;
    await failure(readObsidianVault(f.vault, { admitMemory: async bytes => {
      if (bytes > 256 * 1024) { refused = true; throw new Error(`${f.root}: private allocation detail`); }
    } }), "resources", [f.root, "First secret note", "private allocation detail"]);
    expect(refused).toBe(true);
    expect(await fs.readFile(join(f.vault, "a.md"), "utf8")).toBe("First secret note");
    expect(await fs.readFile(join(f.vault, "z.md"), "utf8")).toBe(large);
    await failure(readObsidianVault(f.vault, { admitMemory: async (_bytes, purpose) => {
      if (purpose === "join complete vault text") throw new Error("No room for the final complete result");
    } }), "resources", [f.root, "First secret note"]);
  });
  it("checks initial admission before opening files and revalidates notes after the final admission callback", async () => {
    const f = await fixture(), target = join(f.vault, "read.md");
    await fs.writeFile(target, "Original note");
    await failure(readObsidianVault(f.vault, { admitMemory: async () => { throw new Error("No available RAM"); } }), "resources");
    expect(fs.open).not.toHaveBeenCalled(); expect(fs.opendir).not.toHaveBeenCalled();
    await failure(readObsidianVault(f.vault, { admitMemory: async (_bytes, purpose) => {
      if (purpose === "return complete vault snapshot") await native.writeFile(target, "Changed in final admission");
    } }), "changed", [f.root, "Original note", "Changed in final admission"]);
  });
  it("stages text without saving, then preserves it through explicit profile Save and get-user-info", async () => {
    const f = await fixture(); const source = "---\nname: User supplied\n---\n[[My idea]]\n  Keep this formatting 🌌\n";
    await fs.writeFile(join(f.vault, "knowledge.md"), source);
    const profile = new UserProfileService(join(f.root, "user-profile"));
    const imported = await readObsidianVault(f.vault);
    await expect(profile.get()).resolves.toEqual({ revision: 0, fields: {} });
    const saved = await profile.save({ expectedRevision: 0, fields: { preferredName: "Entered", notes: imported.text } });
    expect(saved.fields.notes).toContain(source);
    await expect(new UserProfileService(join(f.root, "user-profile")).getUserInfo()).resolves.toMatchObject({
      revision: 1, fields: { preferredName: "Entered", notes: imported.text }, source: "explicit-user-profile", scope: "this-installation"
    });
    expect(await fs.readFile(join(f.vault, "knowledge.md"), "utf8")).toBe(source);
  });
  it("rejects edits while a note is being read", async () => {
    const f = await fixture(); const target = join(f.vault, "changing.md"); await fs.writeFile(target, "Original note");
    const resolved = await fs.realpath(target);
    vi.mocked(fs.open).mockImplementation(async (...args) => {
      const handle = await native.open(...args);
      if (args[0] === resolved) {
        const read = handle.read.bind(handle); let changed = false;
        Object.defineProperty(handle, "read", { configurable: true, value: async (...values: unknown[]) => {
          const result = await Reflect.apply(read, handle, values);
          if (!changed) { changed = true; await native.writeFile(target, "Changed while reading"); }
          return result;
        } });
      }
      return handle;
    });
    await failure(readObsidianVault(f.vault), "changed", [f.root, "Original note", "Changed while reading"]);
  });
  it.skipIf(process.platform === "win32")("rejects an ordinary subdirectory swap before opening its notes", async () => {
    const f = await fixture(); const folder = join(f.vault, "folder"), outside = join(f.root, "outside");
    await fs.mkdir(folder); await fs.mkdir(outside);
    await fs.writeFile(join(folder, "safe.md"), "Allowed original");
    await fs.writeFile(join(outside, "secret.md"), "Outside secret");
    const resolved = await fs.realpath(folder); let swapped = false;
    vi.mocked(fs.open).mockImplementation(async (...args) => {
      if (args[0] === resolved && !swapped) {
        swapped = true; await native.rename(folder, join(f.vault, "old-folder"));
        await native.symlink(outside, folder);
      }
      return native.open(...args);
    });
    await failure(readObsidianVault(f.vault), "changed", [f.root, "Outside secret"]);
    expect(vi.mocked(fs.open).mock.calls.some(([path]) => String(path).endsWith("secret.md"))).toBe(false);
  });
  it("imports a listing beyond the former entry ceiling with resource-admitted lightweight metadata", async () => {
    const f = await fixture(); let entries = 0, peak = 0;
    await fs.writeFile(join(f.vault, "keep.md"), "A complete note");
    const template = join(f.root, "attachment-template.bin"); await fs.writeFile(template, "unsupported");
    const stamp = await native.lstat(template, { bigint: true });
    const resolved = await native.realpath(f.vault);
    vi.mocked(fs.lstat).mockImplementation(((path, options) => String(path).startsWith(join(resolved, "attachment-"))
      ? Promise.resolve(stamp) : native.lstat(path, options)) as typeof fs.lstat);
    const close = vi.fn(async () => undefined);
    vi.mocked(fs.opendir).mockResolvedValueOnce({ read: async () => {
      entries++;
      return entries <= 30_000 ? { name: `attachment-${entries}.bin` } : entries === 30_001 ? { name: "keep.md" } : null;
    }, close } as unknown as Dir);
    const result = await readObsidianVault(f.vault, { admitMemory: async bytes => { peak = Math.max(peak, bytes); } });
    expect(result).toMatchObject({ noteCount: 1, skippedFileCount: 30_000 });
    expect(result.text).toContain("A complete note");
    expect(entries).toBe(30_002); expect(close).toHaveBeenCalledOnce();
    expect(peak).toBeGreaterThan(30_000 * 512);
    expect(vi.mocked(fs.open).mock.calls.some(([path]) => String(path).includes("attachment-"))).toBe(false);
  });
  it("traverses beyond the former depth ceiling without accumulating live directory handles", async () => {
    const f = await fixture(); let path = f.vault;
    const names: string[] = [];
    for (let depth = 0; depth < 75; depth++) {
      names.push("d"); path = join(path, "d"); await fs.mkdir(path);
    }
    await fs.writeFile(join(path, "deep.md"), "Deep complete note");
    let live = 0, maximum = 0;
    vi.mocked(fs.open).mockImplementation(async (...args) => {
      const handle = await native.open(...args), close = handle.close.bind(handle);
      live++; maximum = Math.max(maximum, live);
      Object.defineProperty(handle, "close", { configurable: true, value: async () => { try { await close(); } finally { live--; } } });
      return handle;
    });
    vi.mocked(fs.opendir).mockImplementation(async (...args) => {
      const stream = await native.opendir(...args), close = stream.close.bind(stream);
      live++; maximum = Math.max(maximum, live);
      Object.defineProperty(stream, "close", { configurable: true, value: async () => { try { await close(); } finally { live--; } } });
      return stream;
    });
    const result = await readObsidianVault(f.vault);
    expect(result.text).toContain(`## File: "${names.join("/")}/deep.md"\n\nDeep complete note`);
    expect(result.noteCount).toBe(1);
    expect(maximum).toBeLessThanOrEqual(2); expect(live).toBe(0);
  });
  it("reports intrinsic platform allocation failures as resources without exposing paths", async () => {
    const f = await fixture(); await fs.writeFile(join(f.vault, "read.md"), "Unchanged note");
    vi.mocked(fs.opendir).mockRejectedValueOnce(Object.assign(new RangeError(`Cannot allocate ${f.root}`), { code: "ERR_STRING_TOO_LONG" }));
    await failure(readObsidianVault(f.vault), "resources", [f.root]);
    expect(await fs.readFile(join(f.vault, "read.md"), "utf8")).toBe("Unchanged note");
    const decode = vi.spyOn(TextDecoder.prototype, "decode").mockImplementationOnce(() => {
      throw new RangeError(`Decoder allocation unavailable at ${f.root}`);
    });
    try { await failure(readObsidianVault(f.vault), "resources", [f.root]); }
    finally { decode.mockRestore(); }
  });
  it("skips repeated directory identities rather than recursing around an alias cycle", async () => {
    const f = await fixture(); await fs.mkdir(join(f.vault, "repeated"));
    await fs.writeFile(join(f.vault, "keep.md"), "Only once");
    const resolved = await native.realpath(f.vault), stamp = await native.lstat(resolved, { bigint: true });
    vi.mocked(fs.lstat).mockImplementation(((path, options) => String(path) === join(resolved, "repeated")
      ? Promise.resolve(stamp) : native.lstat(path, options)) as typeof fs.lstat);
    const result = await readObsidianVault(f.vault);
    expect(result).toMatchObject({ noteCount: 1, excludedDirectoryCount: 1 });
    expect(vi.mocked(fs.opendir).mock.calls).toHaveLength(1);
  });
  it("reports empty/unavailable/invalid selections with safe coded messages", async () => {
    const f = await fixture(); await fs.writeFile(join(f.vault, "blank.md"), " \r\n\t");
    await failure(readObsidianVault(f.vault), "empty", [f.root]);
    await failure(readObsidianVault(join(f.root, "missing-secret-folder")), "unavailable", [f.root, "missing-secret-folder"]);
    await failure(readObsidianVault(join(f.vault, "blank.md")), "invalid", [f.root, "blank.md"]);
    await failure(readObsidianVault("relative-vault"), "invalid", ["relative-vault"]);
  });
});
