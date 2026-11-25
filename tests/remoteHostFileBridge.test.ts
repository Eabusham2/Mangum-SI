import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, writeFile, rm, symlink } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createRemoteHostFileBridge, selectedRemoteUpload } from "../src/main/remoteHostFileBridge";
vi.mock("../src/main/diskSpace", () => ({ requireDiskWrite: vi.fn(async () => undefined) }));
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const context = { clientId: "client", requestId: "request", dialogId: "dialog", signal: new AbortController().signal };
async function fixture() { const root = await mkdtemp(join(tmpdir(), "omni-host-files-")); roots.push(root); return root; }
describe("explicit client file custody for remote hosting", () => {
  it("streams only the selected file/tree and refuses symlinks or source replacement", async () => {
    const root = await fixture(); await mkdir(join(root, "nested")); await writeFile(join(root, "nested", "a.txt"), "content");
    const selection = await selectedRemoteUpload(root); if (selection.kind !== "directory") throw new Error("expected directory");
    const files = []; for await (const value of selection.files) files.push(value);
    expect(files.map(value => value.relativePath)).toEqual(["nested/a.txt"]);
    expect(await new Response(await files[0]!.open()).text()).toBe("content");
    await writeFile(join(root, "nested", "a.txt"), "changed-size"); await expect(files[0]!.open()).rejects.toThrow("changed");
    if (process.platform !== "win32") {
      const link = join(root, "linked"); await symlink(join(root, "nested", "a.txt"), link);
      await expect(selectedRemoteUpload(link)).rejects.toThrow("symbolic");
    }
  });
  it("never treats the server's drive picker as a client file upload", async () => {
    const dialogs = { open: vi.fn(), save: vi.fn(), message: vi.fn() }, bridge = createRemoteHostFileBridge(dialogs);
    await expect(bridge.open({}, { ...context, channel: "omni:catalog:select-spill-pools" })).rejects.toThrow("server storage");
    expect(dialogs.open).not.toHaveBeenCalled();
    const handoff = createRemoteHostFileBridge(dialogs, { importBundle: () => "/inert/brain.omni" });
    await expect(handoff.open({}, { ...context, channel: "omni:data:other" })).rejects.toThrow("exact import");
  });
  it("does not replace a saved file until the complete download passes its byte count and checksum", async () => {
    const root = await fixture(), target = join(root, "saved.omni"); await writeFile(target, "original");
    const dialogs = { open: vi.fn(), save: vi.fn(async (_options: Record<string, unknown>) => ({ canceled: false, filePath: target })), message: vi.fn() };
    const bridge = createRemoteHostFileBridge(dialogs), destination = await bridge.save({ defaultPath: "/server/private/brain.omni" }, context);
    if (destination.canceled) throw new Error("expected destination");
    const metadata = { ...context, downloadId: "download", name: "brain.omni", bytes: 3, sha256: createHash("sha256").update("abc").digest("hex") };
    await expect(destination.write(new Response("bad"), metadata)).rejects.toThrow("integrity");
    expect(await readFile(target, "utf8")).toBe("original");
    await destination.write(new Response("abc"), metadata); expect(await readFile(target, "utf8")).toBe("abc");
    expect(dialogs.save.mock.calls[0]![0]).toMatchObject({ defaultPath: "brain.omni" });
  });
});
