import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { link, mkdir, mkdtemp, readFile, readdir, rm, stat, statfs, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DesktopUpdateService, desktopUpdateAssetName, type DesktopUpdateMode } from "../src/main/desktopUpdates";
import { assertDesktopUpdateKeepsSavedData, desktopUpdateMode, prepareDesktopUpdateInstall, registerDesktopUpdatesIpc } from "../src/main/desktopUpdateIntegration";
import { IPC } from "../src/shared/ipc";

vi.mock("node:fs/promises", async original => {
  const actual = await original<typeof import("node:fs/promises")>();
  return { ...actual, link: vi.fn(actual.link), statfs: vi.fn(actual.statfs) };
});
const noHardlinks = () => Object.assign(new Error("Hardlinks unsupported"), { code: "ENOTSUP" });
const repository = "https://github.com/Eabusham2/Omni-AGI/releases/download/v2.1.0/";
const archiveName = "Omni.AGI.Studio-2.1.0-Windows-arm64.zip";
const archive = "verified portable update payload";
const hash = (data: string) => createHash("sha256").update(data).digest("hex");
const sha = (data: string) => `sha256:${hash(data)}`;
const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });

async function fixture(options: { payload?: string; manifestHash?: string; redirect?: string; tag?: string;
  prerelease?: boolean; managed?: boolean; tagCommit?: string; annotated?: boolean; mode?: DesktopUpdateMode;
  portablePackage?: boolean; macSigning?: string; inPlaceSupported?: boolean; targetRecovery?: boolean; disabledReason?: string;
  productName?: "Magnum AI"; feedProduct?: string; feedRepository?: string; assetPrefix?: string } = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-update-test-")); roots.push(root);
  const mode = options.mode ?? (options.managed ? "linux-managed" : "windows-portable");
  const prefix = options.assetPrefix ?? (options.productName ? "Magnum.AI" : "Omni.AGI.Studio");
  const suffix = { "windows-installed": "Windows-arm64.zip", "windows-portable": "Windows-arm64.zip",
    mac: "macOS-arm64.zip", "mac-manual": "macOS-arm64.dmg", "mac-portable-workspace": "macOS-arm64.zip",
    "linux-appimage": "Linux-arm64.AppImage", "linux-managed": "Linux-arm64.deb", "linux-portable": "Linux-arm64.tar.gz",
    "linux-portable-workspace": "Linux-arm64.tar.gz" }[mode];
  const name = `${prefix}-2.1.0-${suffix}`;
  const downloadRoot = options.feedRepository ?? (options.productName ? "https://github.com/Eabusham2/Magnum-AI/releases/download/v2.1.0/" : repository);
  const manifest = JSON.stringify({ schemaVersion: 1, product: options.feedProduct ?? options.productName ?? "Omni AGI Studio", version: "2.1.0", tag: "v2.1.0",
    sourceCommit: "a".repeat(40), artifactCount: 1,
    ...(options.macSigning ? { platformStatus: { macOS: { arm64: { signing: options.macSigning } } } } : {}),
    artifacts: [{ name, bytes: archive.length, sha256: options.manifestHash ?? hash(archive) }] });
  const asset = (name: string, data: string) => ({ state: "uploaded", name, size: data.length,
    digest: sha(data), browser_download_url: downloadRoot + name });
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
  const workspace = join(root, "workspace"), output = join(root, "packages");
  const chooseDirectory = vi.fn(async (): Promise<string | undefined> => output);
  const inspectRecovery = vi.fn(async () => options.targetRecovery === true);
  const portablePackage = { chooseDirectory, protectedRoots: [workspace], ...(options.inPlaceSupported ? { inspectRecovery } : {}) };
  if (options.portablePackage) {
    await mkdir(join(workspace, "data", "brains"), { recursive: true });
    await mkdir(output);
    await writeFile(join(workspace, "data", "brains", "saved"), "newer saved brain");
    await writeFile(join(workspace, "omni-portable.json"), "original marker");
    await writeFile(join(workspace, "portable-workspace.json"), "original sealed manifest");
    await writeFile(join(workspace, "runtime"), "original runtime");
  }
  const service = new DesktopUpdateService({ currentVersion: "2.0.0", mode, arch: "arm64",
    productName: options.productName,
    stagingRoot: join(root, "cache"), preferencesPath: storePath, fetch: fetchUpdate, requestQuit,
    disabledReason: options.disabledReason,
    ...(options.portablePackage ? { portablePackage } : {}),
    prepareInstall: options.managed ? (candidate, path) => prepareDesktopUpdateInstall(candidate, path,
      { executable: "/opt/Omni AGI Studio/omni-agi-studio", resources: root, parentPid: 12345, openPackage }) : prepare });
  return { service, fetchUpdate, prepare, launch, discard, requestQuit, root, storePath, openPackage, workspace, output, chooseDirectory, name, inspectRecovery };
}

describe("desktop stable release updates", () => {
  it.each([
    ["windows-installed", "Magnum.AI-2.1.0-Windows-arm64.zip"],
    ["windows-portable", "Magnum.AI-2.1.0-Windows-arm64.zip"],
    ["mac", "Magnum.AI-2.1.0-macOS-arm64.zip"],
    ["mac-manual", "Magnum.AI-2.1.0-macOS-arm64.dmg"],
    ["linux-appimage", "Magnum.AI-2.1.0-Linux-arm64.AppImage"],
    ["linux-managed", "Magnum.AI-2.1.0-Linux-arm64.deb"],
    ["linux-portable", "Magnum.AI-2.1.0-Linux-arm64.tar.gz"],
    ["mac-portable-workspace", "Magnum.AI-2.1.0-macOS-arm64.zip"],
    ["linux-portable-workspace", "Magnum.AI-2.1.0-Linux-arm64.tar.gz"]
  ] as const)("selects only the sister repository's exact %s asset", async (mode, name) => {
    const f = await fixture({ productName: "Magnum AI", mode, portablePackage: true, macSigning: "signed-and-notarized" });
    expect(desktopUpdateAssetName(mode, "arm64", "2.1.0", "Magnum AI")).toBe(name);
    expect(await f.service.check()).toMatchObject({ phase: "available", releaseUrl: "https://github.com/Eabusham2/Magnum-AI/releases/tag/v2.1.0" });
    expect(await f.service.download()).toMatchObject({ phase: "ready" });
    expect(f.fetchUpdate.mock.calls.map(([url]) => String(url))).toEqual([
      "https://api.github.com/repos/Eabusham2/Magnum-AI/releases/latest",
      "https://github.com/Eabusham2/Magnum-AI/releases/download/v2.1.0/RELEASE-MANIFEST.json",
      "https://api.github.com/repos/Eabusham2/Magnum-AI/git/ref/tags/v2.1.0",
      `https://github.com/Eabusham2/Magnum-AI/releases/download/v2.1.0/${name}`
    ]);
    if (mode.endsWith("-workspace")) {
      expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/saved/i) });
      expect(await readdir(f.output)).toEqual([name]);
    } else {
      expect(await f.service.install()).toMatchObject({ phase: "installing", message: expect.stringContaining("Magnum AI") });
      expect(f.prepare.mock.calls[0]?.[0]).toMatchObject({ productName: "Magnum AI", name });
    }
    f.service.close();
  });

  it.each([
    { feedProduct: "Omni AGI Studio" },
    { assetPrefix: "Omni.AGI.Studio" },
    { assetPrefix: "Magnum-AI" },
    { feedRepository: repository }
  ])("rejects a foreign identity or noncanonical public Magnum asset (%j)", async mismatch => {
    const f = await fixture({ productName: "Magnum AI", ...mismatch });
    expect(await f.service.check()).toMatchObject({ phase: "error" });
    expect(f.prepare).not.toHaveBeenCalled();
    expect(f.requestQuit).not.toHaveBeenCalled();
    f.service.close();
  });

  it("keeps Magnum source-commit and download-digest validation mandatory", async () => {
    for (const invalid of [{ tagCommit: "c".repeat(40) }, { manifestHash: "b".repeat(64) }]) {
      const f = await fixture({ productName: "Magnum AI", ...invalid });
      expect(await f.service.check()).toMatchObject({ phase: "error" });
      f.service.close();
    }
    const f = await fixture({ productName: "Magnum AI", payload: archive.replace("verified", "modified") });
    expect(await f.service.check()).toMatchObject({ phase: "available" });
    expect(await f.service.download()).toMatchObject({ phase: "error" });
    expect(f.prepare).not.toHaveBeenCalled();
    f.service.close();
  });

  it("uses the target's real x64 architecture labels and rejects unrecognized update identities", () => {
    expect(desktopUpdateAssetName("linux-appimage", "x64", "3.0.1", "Magnum AI")).toBe("Magnum.AI-3.0.1-Linux-x86_64.AppImage");
    expect(desktopUpdateAssetName("linux-managed", "x64", "3.0.1", "Magnum AI")).toBe("Magnum.AI-3.0.1-Linux-amd64.deb");
    expect(desktopUpdateAssetName("linux-portable", "x64", "3.0.1", "Magnum AI")).toBe("Magnum.AI-3.0.1-Linux-x64.tar.gz");
    expect(() => desktopUpdateAssetName("windows-portable", "x64", "3.0.1", "Magnum.AI")).toThrow(/product identity/i);
  });

  it("prunes only expired Magnum downloads in the Magnum cache", async () => {
    const f = await fixture({ productName: "Magnum AI" }), cache = join(f.root, "cache");
    for (const [folder, file] of [["download-a1b2c3", "Magnum.AI-2.1.0-Windows-arm64.zip"], ["download-d4e5f6", archiveName]]) {
      const path = join(cache, folder!);
      await mkdir(path, { recursive: true });
      await writeFile(join(path, file!), archive);
      await writeFile(join(path, ".omni-update-download.json"), JSON.stringify({ format: "omni-desktop-update-download", version: 1,
        file, createdAt: Date.now() - 14 * 86_400_000 }));
    }
    try { await f.service.start(); } finally { f.service.close(); }
    expect(await readdir(cache)).toEqual(["download-d4e5f6"]);
    expect(await readFile(join(cache, "download-d4e5f6", archiveName), "utf8")).toBe(archive);
  });

  it("detects Magnum installed paths without accepting an Omni uninstaller", async () => {
    const { root } = await fixture();
    const input = { platform: "win32", packaged: true, executable: join(root, "Magnum AI.exe"), portableWorkspace: false, productName: "Magnum AI" };
    await writeFile(join(root, "Uninstall Omni AGI Studio.exe"), "inert");
    expect(desktopUpdateMode(input)).toBe("windows-portable");
    await writeFile(join(root, "Uninstall Magnum AI.exe"), "inert");
    expect(desktopUpdateMode(input)).toBe("windows-installed");
    if (process.platform !== "win32") {
      expect(desktopUpdateMode({ ...input, platform: "linux", executable: "/opt/Magnum AI/magnum-ai" })).toBe("linux-managed");
      expect(desktopUpdateMode({ ...input, platform: "linux", executable: "/opt/Omni AGI Studio/omni-agi-studio" })).toBeUndefined();
    }
  });

  it("cannot check or install upstream updates when the product has no release source", async () => {
    const disabledReason = "Magnum updates require a configured Magnum release source. Install a verified Magnum package manually.";
    const f = await fixture({ disabledReason });
    await writeFile(f.storePath, JSON.stringify({ automatic: true }));
    await f.service.start();
    for (const state of [await f.service.check(), await f.service.download(), await f.service.savePackage(),
      await f.service.install(), await f.service.setAutomatic(true)]) {
      expect(state).toMatchObject({ phase: "disabled", automatic: false, message: disabledReason });
      expect(state.releaseUrl).toBeUndefined();
    }
    expect(f.fetchUpdate).not.toHaveBeenCalled();
    expect(f.prepare).not.toHaveBeenCalled();
    expect(f.requestQuit).not.toHaveBeenCalled();
    expect(await readFile(f.storePath, "utf8")).toBe('{"automatic":true}');
    await expect(readdir(join(f.root, "cache"))).rejects.toMatchObject({ code: "ENOENT" });
    f.service.close();
  });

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

  it.each([["linux", "linux-portable-workspace"], ["darwin", "mac-portable-workspace"]] as const)("offers only a separately saved package for a marked %s workspace", (platform, mode) => {
    const executable = platform === "darwin" ? "/tmp/work/Omni AGI Studio.app/Contents/MacOS/Omni AGI Studio" : "/tmp/work/omni-agi-studio";
    expect(desktopUpdateMode({ platform, packaged: true, executable, portableWorkspace: true })).toBe(mode);
  });

  it("refuses a native installer even if a sealed workspace is mistakenly routed as an ordinary app", async () => {
    const f = await fixture({ mode: "mac-portable-workspace", portablePackage: true });
    await expect(prepareDesktopUpdateInstall({ mode: "mac", arch: "arm64", name: f.name, version: "2.1.0",
      sourceCommit: "a".repeat(40), size: archive.length, sha256: hash(archive), url: repository + f.name }, join(f.output, f.name),
    { sealedPortableWorkspace: true, executable: join(f.workspace, "Omni AGI Studio.app/Contents/MacOS/Omni AGI Studio"),
      resources: f.workspace, parentPid: process.pid, openPackage: f.openPackage })).rejects.toThrow(/sealed portable workspace/i);
    expect(f.openPackage).not.toHaveBeenCalled();
  });

  it.each([["linux-portable-workspace", "Omni.AGI.Studio-2.1.0-Linux-arm64.tar.gz"],
    ["mac-portable-workspace", "Omni.AGI.Studio-2.1.0-macOS-arm64.zip"]] as const)("saves a verified %s package without changing or quitting the workspace", async (mode, name) => {
    const f = await fixture({ mode, portablePackage: true });
    expect(await f.service.check()).toMatchObject({ phase: "available", portablePackage: true });
    expect(await f.service.download()).toMatchObject({ phase: "ready", portablePackage: true });
    expect(await f.service.install()).toMatchObject({ phase: "ready" });
    expect(await readdir(f.output)).toEqual([]);
    expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/saved/i) });
    expect(await readdir(f.output)).toEqual([name]);
    expect(await readFile(join(f.output, name), "utf8")).toBe(archive);
    expect(f.prepare).not.toHaveBeenCalled();
    expect(f.requestQuit).not.toHaveBeenCalled();
    expect(await readFile(join(f.workspace, "omni-portable.json"), "utf8")).toBe("original marker");
    expect(await readFile(join(f.workspace, "portable-workspace.json"), "utf8")).toBe("original sealed manifest");
    expect(await readFile(join(f.workspace, "runtime"), "utf8")).toBe("original runtime");
    expect(await readFile(join(f.workspace, "data", "brains", "saved"), "utf8")).toBe("newer saved brain");
  });

  it("refuses to save a changed download even after verification at download time", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true });
    await f.service.check();
    expect(await f.service.download()).toMatchObject({ phase: "ready" });
    const [staged] = await readdir(join(f.root, "cache"));
    await writeFile(join(f.root, "cache", staged!, f.name), "x".repeat(archive.length));
    expect(await f.service.savePackage()).toMatchObject({ phase: "error" });
    expect(await readdir(f.output)).toEqual([]);
    expect(f.requestQuit).not.toHaveBeenCalled();
  });

  it("saves complete private package bytes without hardlinks, retaining Mac quarantine", async () => {
    const f = await fixture({ mode: "mac-portable-workspace", portablePackage: true });
    await f.service.check(); await f.service.download();
    vi.mocked(link).mockRejectedValueOnce(noHardlinks());
    expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/package saved/i) });
    const path = join(f.output, f.name);
    expect(await readdir(f.output)).toEqual([f.name]);
    expect(await readFile(path, "utf8")).toBe(archive);
    if (process.platform !== "win32") expect((await stat(path)).mode & 0o777).toBe(0o600);
    if (process.platform === "darwin") {
      const { stdout } = await promisify(execFile)("/usr/bin/xattr", ["-p", "com.apple.quarantine", path]);
      expect(stdout.trim()).toMatch(/^0081;[0-9a-f]+;Omni AGI Studio;$/);
    }
  });

  it("does not overwrite a racing package on a destination without hardlinks", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true });
    await f.service.check(); await f.service.download();
    vi.mocked(link).mockImplementationOnce(async (_source, target) => {
      await writeFile(target, "racing local file", { flag: "wx" });
      throw noHardlinks();
    });
    expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/already exists/i) });
    expect(await readdir(f.output)).toEqual([f.name]);
    expect(await readFile(join(f.output, f.name), "utf8")).toBe("racing local file");
  });

  it("never leaves changed package bytes under the published name when hardlinks are unavailable", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true });
    await f.service.check(); await f.service.download();
    vi.mocked(link).mockImplementationOnce(async (source) => {
      await writeFile(source, "x".repeat(archive.length)); throw noHardlinks();
    });
    expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/could not save/i) });
    expect(await readdir(f.output)).toEqual([]);
  });

  it("requires space for the fallback copy after staging the package on the destination", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true });
    await f.service.check(); await f.service.download();
    vi.mocked(link).mockRejectedValueOnce(noHardlinks());
    const actual = await vi.importActual<typeof import("node:fs/promises")>("node:fs/promises");
    const disk = await actual.statfs(f.output, { bigint: true });
    vi.mocked(statfs).mockResolvedValueOnce(Object.assign(disk, { bavail: 0n }));
    try {
      expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/could not save|disk space/i) });
      expect(await readdir(f.output)).toEqual([]);
    } finally { vi.mocked(statfs).mockReset(); }
  });

  it("leases the exact verified portable download for extraction and never hands off an in-place installer", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true });
    await f.service.check();
    expect(await f.service.download()).toMatchObject({ phase: "ready", portableCopy: true });
    await expect(f.service.withVerifiedPortableDownload("2.3.0", async () => null)).rejects.toThrow(/verified.*download/i);
    const consume = vi.fn(async (candidate: { sourceCommit: string }, file: string) => {
      expect(candidate.sourceCommit).toBe("a".repeat(40));
      expect(await readFile(file, "utf8")).toBe(archive);
      expect(await f.service.performAfterShutdown()).toBe(false);
      return readFile(file, "utf8");
    });
    await expect(f.service.withVerifiedPortableDownload("2.1.0", consume)).resolves.toBe(archive);
    expect(f.requestQuit).not.toHaveBeenCalled();
    expect(f.prepare).not.toHaveBeenCalled();
  });

  it("reserves in-app macOS portable copying for releases with signed-and-notarized evidence", async () => {
    for (const signing of ["unsigned-signed-ready", "signed-and-notarized"]) {
      const f = await fixture({ mode: "mac-portable-workspace", portablePackage: true, macSigning: signing });
      await f.service.check();
      const state = await f.service.download();
      expect(state.phase).toBe("ready");
      expect(state.portableCopy ?? false).toBe(signing === "signed-and-notarized");
    }
  });

  it.each([false, true])("offers in-place replacement only once the verified target declares recovery: %s", async targetRecovery => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true, inPlaceSupported: true, targetRecovery });
    const available = await f.service.check();
    expect(available).toMatchObject({ phase: "available", portableCopy: true });
    expect(available.portableInPlace).toBeUndefined();
    expect(f.inspectRecovery).not.toHaveBeenCalled();
    const ready = await f.service.download();
    expect(ready).toMatchObject({ phase: "ready", portableCopy: true });
    expect(ready.portableInPlace).toBe(targetRecovery ? true : undefined);
    if (!targetRecovery) {
      expect(await f.service.install()).toMatchObject({ phase: "ready" });
      expect(f.prepare).not.toHaveBeenCalled();
      expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/saved/i) });
      expect(await readFile(join(f.output, f.name), "utf8")).toBe(archive);
    }
  });

  it("keeps the verified archive savable after preparation fails before quit", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true, inPlaceSupported: true, targetRecovery: true });
    await f.service.check();
    expect(await f.service.download()).toMatchObject({ phase: "ready", portableInPlace: true });
    f.prepare.mockRejectedValueOnce(new Error("Simulated unsupported filesystem for the in-place swap."));
    const fallback = await f.service.install();
    expect(fallback).toMatchObject({ phase: "ready", portableCopy: true, message: expect.stringMatching(/save.*verified package/i) });
    expect(fallback.portableInPlace).toBeUndefined();
    expect(f.requestQuit).not.toHaveBeenCalled();
    expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/saved/i) });
    expect(await readFile(join(f.output, f.name), "utf8")).toBe(archive);
  });

  it("does not return to verified ready if preparation finds a substituted archive", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true, inPlaceSupported: true, targetRecovery: true });
    await f.service.check();
    expect(await f.service.download()).toMatchObject({ phase: "ready", portableInPlace: true });
    f.prepare.mockImplementationOnce(async (_candidate, path) => {
      await writeFile(path, "x".repeat(archive.length));
      throw new Error("Simulated package substitution during preparation.");
    });
    expect(await f.service.install()).toMatchObject({ phase: "error" });
    expect(f.service.get().portableInPlace).toBeUndefined();
    expect(f.requestQuit).not.toHaveBeenCalled();
    expect(await f.service.savePackage()).toMatchObject({ phase: "error" });
    expect(await readdir(f.output)).toEqual([]);
  });

  it("leaves the verified download ready after cancellation or a destination collision", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true });
    await f.service.check(); await f.service.download();
    f.chooseDirectory.mockResolvedValueOnce(undefined);
    expect(await f.service.savePackage()).toMatchObject({ phase: "ready" });
    expect(await readdir(f.output)).toEqual([]);
    await writeFile(join(f.output, f.name), "existing local file");
    expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/already exists/i) });
    expect(await readFile(join(f.output, f.name), "utf8")).toBe("existing local file");
    expect(await readdir(f.output)).toEqual([f.name]);
  });

  it("refuses to export into the sealed workspace, including by way of a folder alias", async () => {
    const f = await fixture({ mode: "linux-portable-workspace", portablePackage: true });
    await f.service.check(); await f.service.download();
    const alias = join(f.root, "workspace-alias");
    await symlink(f.workspace, alias, process.platform === "win32" ? "junction" : "dir");
    f.chooseDirectory.mockResolvedValueOnce(alias);
    expect(await f.service.savePackage()).toMatchObject({ phase: "ready", message: expect.stringMatching(/outside/i) });
    expect((await readdir(f.workspace)).sort()).toEqual(["data", "omni-portable.json", "portable-workspace.json", "runtime"]);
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
    const savePackage = handlers.get(IPC.desktopUpdates.savePackage)!;
    expect(() => savePackage({}, "/tmp/input.tar.gz")).toThrow("not the Studio frame");
    expect(() => savePackage(trusted, "/tmp/input.tar.gz")).toThrow("Unexpected desktop update request arguments");
    await f.service.check(); await f.service.download();
    await expect(install(trusted)).resolves.toMatchObject({ phase: "ready" });
    expect(confirmInstall).toHaveBeenCalledOnce();
    expect(f.prepare).not.toHaveBeenCalled();
    dispose();
    expect(handlers.size).toBe(0);
  });
});
