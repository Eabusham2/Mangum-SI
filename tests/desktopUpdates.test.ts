import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DesktopUpdateService, desktopUpdateAssetName } from "../src/main/desktopUpdates";
import { assertDesktopUpdateKeepsSavedData, desktopUpdateMode, prepareDesktopUpdateInstall, registerDesktopUpdatesIpc } from "../src/main/desktopUpdateIntegration";
import { IPC } from "../src/shared/ipc";

const repository = "https://github.com/Eabusham2/Omni-AGI/releases/download/v2.1.0/";
const archiveName = "Omni.AGI.Studio-2.1.0-Windows-arm64.zip";
const archive = "verified portable update payload";
const hash = (data: string) => createHash("sha256").update(data).digest("hex");
const sha = (data: string) => `sha256:${hash(data)}`;
const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });

async function fixture(options: { payload?: string; manifestHash?: string; redirect?: string; tag?: string;
  prerelease?: boolean; managed?: boolean; tagCommit?: string; annotated?: boolean } = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-update-test-")); roots.push(root);
  const name = options.managed ? "Omni.AGI.Studio-2.1.0-Linux-arm64.deb" : archiveName;
  const manifest = JSON.stringify({ schemaVersion: 1, product: "Omni AGI Studio", version: "2.1.0", tag: "v2.1.0",
    sourceCommit: "a".repeat(40), artifactCount: 1,
    artifacts: [{ name, bytes: archive.length, sha256: options.manifestHash ?? hash(archive) }] });
  const asset = (name: string, data: string) => ({ state: "uploaded", name, size: data.length,
    digest: sha(data), browser_download_url: repository + name });
  const fetchUpdate = vi.fn(async (url: string | URL) => {
    const href = String(url);
    if (href.endsWith("/latest")) return Response.json({ tag_name: options.tag ?? "v2.1.0", draft: false,
      prerelease: options.prerelease ?? false, assets: [asset("RELEASE-MANIFEST.json", manifest), asset(name, archive)] });
    const gitObject = { type: "commit", sha: options.tagCommit ?? "a".repeat(40) };
    if (href.endsWith("/git/ref/tags/v2.1.0")) return Response.json({ ref: "refs/tags/v2.1.0",
      object: options.annotated ? { type: "tag", sha: "b".repeat(40) } : gitObject });
    if (href.endsWith(`/git/tags/${"b".repeat(40)}`)) return Response.json({ sha: "b".repeat(40), object: gitObject });
    if (href.endsWith("RELEASE-MANIFEST.json")) return new Response(manifest);
    if (href.endsWith(name)) return options.redirect ? Response.redirect(options.redirect) : new Response(options.payload ?? archive);
    if (href === "https://release-assets.githubusercontent.com/asset") return new Response(archive);
    throw new Error(`Unexpected fetch: ${href}`);
  });
  const launch = vi.fn(async () => undefined), discard = vi.fn(async () => undefined);
  const prepare = vi.fn(async (_candidate: unknown, path: string) => {
    expect(await readFile(path, "utf8")).toBe(archive);
    return { launch, discard };
  });
  const requestQuit = vi.fn();
  const openPackage = vi.fn(async () => "");
  const storePath = join(root, "preferences.json");
  const service = new DesktopUpdateService({ currentVersion: "2.0.0", mode: options.managed ? "linux-managed" : "windows-portable", arch: "arm64",
    stagingRoot: join(root, "cache"), preferencesPath: storePath, fetch: fetchUpdate, requestQuit,
    prepareInstall: options.managed ? (candidate, path) => prepareDesktopUpdateInstall(candidate, path,
      { executable: "/opt/Omni AGI Studio/omni-agi-studio", resources: root, parentPid: 12345, openPackage }) : prepare });
  return { service, fetchUpdate, prepare, launch, discard, requestQuit, root, storePath, openPackage };
}

describe("desktop stable release updates", () => {
  it("selects the package for the current platform, architecture and installation mode", () => {
    expect(desktopUpdateAssetName("windows-portable", "arm64", "2.1.0")).toBe(archiveName);
    expect(desktopUpdateAssetName("windows-installed", "arm64", "2.1.0")).toBe(archiveName);
    expect(desktopUpdateAssetName("mac", "x64", "2.1.0")).toBe("Omni.AGI.Studio-2.1.0-macOS-x64.zip");
    expect(desktopUpdateAssetName("linux-appimage", "x64", "2.1.0")).toBe("Omni.AGI.Studio-2.1.0-Linux-x86_64.AppImage");
    expect(desktopUpdateAssetName("linux-managed", "x64", "2.1.0")).toBe("Omni.AGI.Studio-2.1.0-Linux-amd64.deb");
    expect(desktopUpdateAssetName("linux-portable", "x64", "2.1.0")).toBe("Omni.AGI.Studio-2.1.0-Linux-x64.tar.gz");
  });

  it("checks, downloads from the official CDN, and launches only after the saved shutdown", async () => {
    const f = await fixture({ redirect: "https://release-assets.githubusercontent.com/asset" });
    expect(await f.service.check()).toMatchObject({ phase: "available", availableVersion: "2.1.0" });
    expect(f.prepare).not.toHaveBeenCalled();
    expect(await f.service.download()).toMatchObject({ phase: "ready", progress: 100 });
    expect(f.prepare).not.toHaveBeenCalled();
    expect(await f.service.install()).toMatchObject({ phase: "installing" });
    expect(f.requestQuit).toHaveBeenCalledOnce();
    expect(f.launch).not.toHaveBeenCalled();
    expect(await f.service.performAfterShutdown()).toBe(true);
    expect(f.launch).toHaveBeenCalledOnce();
  });

  it("requires an agreed asset digest and refuses changed downloads or external redirects", async () => {
    const split = await fixture({ manifestHash: "b".repeat(64) });
    expect(await split.service.check()).toMatchObject({ phase: "error" });
    for (const params of [{ payload: archive.replace("verified", "modified") }, { redirect: "https://fake.example/asset" }]) {
      const f = await fixture(params);
      expect(await f.service.check()).toMatchObject({ phase: "available" });
      expect(await f.service.download()).toMatchObject({ phase: "error" });
      expect(f.prepare).not.toHaveBeenCalled();
      expect(await readdir(join(f.root, "cache"))).toEqual([]);
      expect(f.fetchUpdate.mock.calls.map(([url]) => String(url))).not.toContain("https://fake.example/asset");
    }
  });

  it("checks the exact source commit behind both annotated and lightweight tags", async () => {
    const good = await fixture({ annotated: true });
    expect(await good.service.check()).toMatchObject({ phase: "available" });
    const moved = await fixture({ tagCommit: "c".repeat(40) });
    expect(await moved.service.check()).toMatchObject({ phase: "error", message: expect.stringMatching(/source commit|tag/i) });
  });

  it("cleans only expired updater-owned downloads, without touching recent ones or recovery folders", async () => {
    const f = await fixture(), cache = join(f.root, "cache");
    const marker = ".omni-update-download.json";
    await mkdir(cache);
    for (const folder of ["download-a1b2c3", "download-d4e5f6", "download-g7h8i9", ".omni-desktop-update-backup"]) {
      const path = join(cache, folder);
      await mkdir(path);
      await writeFile(join(path, archiveName), archive);
      if (folder !== "download-g7h8i9") await writeFile(join(path, marker), JSON.stringify({ format: "omni-desktop-update-download",
        version: 1, file: archiveName, createdAt: Date.now() - (folder === "download-d4e5f6" ? 1_000 : 14 * 86_400_000) }));
    }
    try { await f.service.start(); }
    finally { f.service.close(); }
    expect((await readdir(cache)).sort()).toEqual([".omni-desktop-update-backup", "download-d4e5f6", "download-g7h8i9"]);
  });

  it("does not offer an older or prerelease build on the stable channel", async () => {
    for (const args of [{ tag: "v1.10.0" }, { tag: "v2.1.0-rc.2", prerelease: true }]) {
      const f = await fixture(args);
      expect(await f.service.check()).toMatchObject({ phase: "current" });
      expect(f.fetchUpdate).toHaveBeenCalledOnce();
    }
  });

  it("discards the prepared installer if the checkpoint vetoes quit, without losing the download", async () => {
    const f = await fixture();
    await f.service.check(); await f.service.download(); await f.service.install();
    await f.service.cancelInstall("Finish work first.");
    expect(await f.service.performAfterShutdown()).toBe(false);
    expect(f.discard).toHaveBeenCalledOnce();
    expect(f.service.get()).toMatchObject({ phase: "ready", message: "Finish work first." });
  });

  it("waits for saved shutdown before opening a system-managed update package", async () => {
    const f = await fixture({ managed: true });
    await f.service.check(); await f.service.download(); await f.service.install();
    expect(f.requestQuit).toHaveBeenCalledOnce();
    expect(f.openPackage).not.toHaveBeenCalled();
    await f.service.performAfterShutdown();
    expect(f.openPackage).toHaveBeenCalledExactlyOnceWith(expect.stringContaining("Linux-arm64.deb"));
  });

  it("revalidates the on-disk payload before any installer receives it", async () => {
    const f = await fixture();
    await f.service.check(); await f.service.download();
    const [staged] = await readdir(join(f.root, "cache"));
    await writeFile(join(f.root, "cache", staged!, archiveName), "x".repeat(archive.length));
    expect(await f.service.install()).toMatchObject({ phase: "error" });
    expect(f.prepare).not.toHaveBeenCalled();
    expect(f.requestQuit).not.toHaveBeenCalled();
  });

  it("persists the automatic-check choice independently of manual checks", async () => {
    const f = await fixture();
    expect((await f.service.setAutomatic(false)).automatic).toBe(false);
    expect(JSON.parse(await readFile(f.storePath, "utf8"))).toEqual({ automatic: false });
    expect(await f.service.check()).toMatchObject({ phase: "available", automatic: false });
  });

  it("detects a portable workspace and a plain ZIP without mistaking either for NSIS", async () => {
    const { root } = await fixture();
    const input = { platform: "win32", packaged: true, executable: join(root, "Omni AGI Studio.exe"), portableWorkspace: false };
    expect(desktopUpdateMode(input)).toBe("windows-portable");
    await writeFile(join(root, "Uninstall Omni AGI Studio.exe"), "inert");
    expect(desktopUpdateMode(input)).toBe("windows-installed");
    expect(desktopUpdateMode({ ...input, portableWorkspace: true })).toBe("windows-portable");
    expect(desktopUpdateMode({ ...input, packaged: false })).toBeUndefined();
  });

  it("routes an extracted Linux release on removable media to portable staging, not to the system package manager", () => {
    if (process.platform === "win32") return; // Native path handling follows the real host separator.
    const input = { platform: "linux", packaged: true, portableWorkspace: false };
    expect(desktopUpdateMode({ ...input, executable: "/run/media/user/drive/Omni AGI Studio-2.0.0-Linux-x64/omni-agi-studio" })).toBe("linux-portable");
    expect(desktopUpdateMode({ ...input, executable: "/opt/Omni AGI Studio/omni-agi-studio" })).toBe("linux-managed");
    expect(desktopUpdateMode({ ...input, executable: "/usr/bin/omni-agi-studio" })).toBeUndefined();
  });

  it("preserves a portable data folder and refuses custom saved roots inside the payload being swapped", async () => {
    const { root } = await fixture(), install = join(root, "omni");
    await mkdir(join(install, "resources"), { recursive: true });
    const executable = join(install, "Omni AGI Studio.exe");
    for (const mode of ["windows-installed", "windows-portable"] as const) {
      await expect(assertDesktopUpdateKeepsSavedData(mode, executable, [join(install, "data", "brains")])).resolves.toBeUndefined();
      await expect(assertDesktopUpdateKeepsSavedData(mode, executable, [join(install, "resources", "brain-store")])).rejects.toThrow(/saved data/i);
    }
    await expect(assertDesktopUpdateKeepsSavedData("linux-portable", join(install, "omni-agi-studio"),
      [join(install, "data", "brains")])).rejects.toThrow(/saved data/i);
  });

  it("refuses installer paths from IPC and demands trusted renderer and explicit confirmation", async () => {
    const f = await fixture();
    const handlers = new Map<string, (event: unknown, ...args: unknown[]) => unknown>();
    const ipc = { handle: vi.fn((channel: string, handler: (event: unknown, ...args: unknown[]) => unknown) => handlers.set(channel, handler)),
      removeHandler: vi.fn((channel: string) => handlers.delete(channel)) };
    const trusted = {};
    const confirmInstall = vi.fn(async () => false);
    const dispose = registerDesktopUpdatesIpc({ ipc, service: f.service, confirmInstall,
      requireTrustedSender: event => { if (event !== trusted) throw Error("not the Studio frame"); } });
    const install = handlers.get(IPC.desktopUpdates.install)!;
    expect(() => install({}, "/tmp/input.exe")).toThrow("not the Studio frame");
    expect(() => install(trusted, "/tmp/input.exe")).toThrow("Unexpected desktop update request arguments");
    expect(confirmInstall).not.toHaveBeenCalled();
    await f.service.check(); await f.service.download();
    await expect(install(trusted)).resolves.toMatchObject({ phase: "ready" });
    expect(confirmInstall).toHaveBeenCalledOnce();
    expect(f.prepare).not.toHaveBeenCalled();
    dispose();
    expect(handlers.size).toBe(0);
  });
});
