import { execFile } from "node:child_process";
import { copyFile, lstat, mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { promisify } from "node:util";
import { describe, expect, it } from "vitest";

const run = promisify(execFile);
const source = resolve("scripts/portable-mac-exchange.c");

async function fixture() {
  const tmp = await mkdtemp(join(tmpdir(), "omni-mac-exchange-test-"));
  const root = await realpath(tmp);
  try {
    const helper = join(root, "helper"), old = "Omni AGI Studio.app", staged = ".omni-staged.app";
    await run("/usr/bin/xcrun", ["clang", "-std=c11", "-Wall", "-Wextra", "-Werror", source, "-o", helper]);
    await mkdir(join(root, old)); await mkdir(join(root, staged)); await mkdir(join(root, "data"));
    await writeFile(join(root, old, "receipt"), "before");
    await writeFile(join(root, staged, "receipt"), "after");
    await writeFile(join(root, "data", "saved"), "private saved state");
    const args = async (oldLeaf = old, stagedLeaf = staged, directory = root) => {
      const [parent, first, second] = await Promise.all([
        lstat(root, { bigint: true }), lstat(join(root, oldLeaf), { bigint: true }), lstat(join(root, stagedLeaf), { bigint: true })
      ]);
      return [directory, oldLeaf, stagedLeaf, String(parent.dev), String(parent.ino), String(first.ino), String(second.ino)];
    };
    const content = (leaf: string) => readFile(join(root, leaf, "receipt"), "utf8");
    return { tmp, root, helper, old, staged, args, content };
  } catch (error) {
    await rm(tmp, { recursive: true, force: true });
    throw error;
  }
}

describe.skipIf(process.platform !== "darwin")("native macOS portable bundle exchange", () => {
  it("exchanges both exact directories in one operation, rejects a stale replay, and can restore the verified old pair", async () => {
    const f = await fixture();
    try {
      const original = await f.args();
      await run(f.helper, original);
      expect(await f.content(f.old)).toBe("after");
      expect(await f.content(f.staged)).toBe("before");
      expect(await readFile(join(f.root, "data", "saved"), "utf8")).toBe("private saved state");
      await expect(run(f.helper, original)).rejects.toThrow(/identity/);
      expect(await f.content(f.old)).toBe("after");
      await run(f.helper, await f.args());
      expect(await f.content(f.old)).toBe("before");
    } finally { await rm(f.tmp, { recursive: true, force: true }); }
  });

  it("refuses a symlinked bundle or parent and rejects a path embedded in a leaf", async () => {
    const f = await fixture();
    try {
      const alias = "Fake.app", parentAlias = join(f.root, "parent-link");
      await symlink(join(f.root, f.staged), join(f.root, alias));
      await symlink(f.root, parentAlias);
      await expect(run(f.helper, await f.args(f.old, alias))).rejects.toThrow(/identity/);
      await expect(run(f.helper, await f.args(f.old, f.staged, parentAlias))).rejects.toThrow(/parent/);
      const escape = await f.args(); escape[2] = `data/../${f.staged}`;
      await expect(run(f.helper, escape)).rejects.toThrow(/arguments/);
      expect(await f.content(f.old)).toBe("before");
      expect(await f.content(f.staged)).toBe("after");
    } finally { await rm(f.tmp, { recursive: true, force: true }); }
  });

  it("puts the real Mach-O helper in the pinned Electron signer's nested-binary walk", async () => {
    const f = await fixture();
    try {
      const contents = join(f.root, f.old, "Contents"), tools = join(contents, "Resources", "tools");
      await mkdir(tools, { recursive: true });
      const packaged = join(tools, "omni-portable-exchange");
      await copyFile(f.helper, packaged);
      const load = createRequire(import.meta.url);
      const signing = load(join(dirname(load.resolve("@electron/osx-sign")), "util.js")) as { walkAsync(root: string): Promise<string[]> };
      expect(await signing.walkAsync(contents)).toContain(packaged);
    } finally { await rm(f.tmp, { recursive: true, force: true }); }
  });
});
