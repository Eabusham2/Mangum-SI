import { mkdtemp, writeFile, chmod, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { readRemoteHostBootstrap } from "../src/main/remoteHostBootstrap";
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
describe("optional full-host startup configuration", () => {
  it("does nothing in the existing normal mode", async () => {
    expect(await readRemoteHostBootstrap({ OMNI_REMOTE_HOST_TOKEN_FILE: "/missing/unread" })).toBeUndefined();
  });
  it("accepts only explicit private token-file configuration and a valid loopback service port", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-host-bootstrap-")); roots.push(root); const path = join(root, "token");
    await writeFile(path, "a".repeat(64), { mode: 0o600 });
    expect(await readRemoteHostBootstrap({ OMNI_REMOTE_HOST: "1", OMNI_REMOTE_HOST_TOKEN_FILE: path })).toEqual({ port: 7820, token: "a".repeat(64) });
    await expect(readRemoteHostBootstrap({ OMNI_REMOTE_HOST: "1", OMNI_REMOTE_HOST_TOKEN_FILE: path, OMNI_REMOTE_HOST_PORT: "0" })).rejects.toThrow("port");
    await expect(readRemoteHostBootstrap({ OMNI_REMOTE_HOST: "1", OMNI_REMOTE_HOST_TOKEN_FILE: "relative" })).rejects.toThrow("absolute");
    if (process.platform !== "win32") {
      await chmod(path, 0o644); await expect(readRemoteHostBootstrap({ OMNI_REMOTE_HOST: "1", OMNI_REMOTE_HOST_TOKEN_FILE: path })).rejects.toThrow("private");
      await chmod(path, 0o600); const link = join(root, "link"); await symlink(path, link);
      await expect(readRemoteHostBootstrap({ OMNI_REMOTE_HOST: "1", OMNI_REMOTE_HOST_TOKEN_FILE: link })).rejects.toThrow("unlinked");
    }
  });
});
