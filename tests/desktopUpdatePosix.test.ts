import { createRequire } from "node:module";
import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import { chmod, cp, link, lstat, mkdir, mkdtemp, readFile, readdir, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { copyStagedPortableRuntime, type PosixHelper } from "../src/main/desktopUpdatePosix";
import { portableLinuxLauncher } from "../src/main/portableRuntimeNative.mjs";
import { assertPortableLaunchStillCurrent, readPortableBootstrap } from "../src/main/portableBootstrap";

const helperPath = resolve("scripts/desktop-update-posix.cjs");
const helper = () => createRequire(import.meta.url)(helperPath) as PosixHelper;
const scratch: string[] = [];
afterEach(async () => { await Promise.all(scratch.splice(0).map(path => rm(path, { recursive: true, force: true }))); });

function elf(arch: "arm64" | "x64", suffix: string, appImage = false) {
  const header = Buffer.alloc(64);
  header.set([0x7f, 69, 76, 70, 2, 1, 1]);
  header.writeUInt16LE(arch === "arm64" ? 183 : 62, 18);
  if (appImage) {
    header.set([65, 73, 2], 8);
    header.writeBigUInt64LE(64n, 40);
    header.writeUInt16LE(64, 58);
    header.writeUInt16LE(1, 60);
    const superblock = Buffer.alloc(96);
    superblock.write("hsqs");
    superblock.writeUInt32LE(4096, 12);
    superblock.writeUInt16LE(4, 28);
    superblock.writeBigUInt64LE(BigInt(superblock.length + suffix.length), 40);
    return Buffer.concat([header, Buffer.alloc(64), superblock, Buffer.from(suffix)]);
  }
  return Buffer.concat([header, Buffer.from(suffix)]);
}

async function rootFixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-posix-update-test-"));
  scratch.push(root); return root;
}

async function archiveIdentity(path: string): Promise<string> {
  const stat = await lstat(path, { bigint: true });
  return [stat.dev, stat.ino, stat.size, stat.ctimeNs, stat.mtimeNs].join(":");
}

function runtimeReceipt(platform: "darwin" | "linux", overrides: Record<string, unknown> = {}) {
  const mac = platform === "darwin";
  return JSON.stringify({ format: "omni-portable-runtime", version: 1, portableProtocol: 1, runtimeTransitionProtocol: 1,
    runtimeLayout: "portable-posix-native-v1", appVersion: "2.1.0", sourceCommit: "a".repeat(40),
    platform, architecture: "arm64", workerArchitecture: "arm64",
    executable: mac ? "Contents/MacOS/Omni AGI Studio" : "omni-agi-studio",
    appAsar: { path: mac ? "Contents/Resources/app.asar" : "resources/app.asar", bytes: 100, sha256: "b".repeat(64) }, ...overrides });
}

async function imageFixture(onRemovable = false, productName?: "Mangum SI") {
  const linuxExe = productName ? "mangum-si" : "omni-agi-studio", prefix = productName ? "Mangum.SI" : "Omni.AGI.Studio";
  const home = await rootFixture(), appDir = join(home, ".mount_Omni_test"), executable = join(appDir, linuxExe);
  const volumeRoot = onRemovable ? await rootFixture() : home;
  await mkdir(appDir);
  await writeFile(executable, elf("arm64", "mounted"), { mode: 0o755 });
  const target = join(volumeRoot, `${prefix}-2.0.0-Linux-arm64.AppImage`), archive = join(home, "download.AppImage");
  await writeFile(target, elf("arm64", "original", true), { mode: 0o755 });
  await writeFile(archive, elf("arm64", "replacement", true));
  const input = { mode: "linux-appimage" as const, parentPid: process.pid, executable, appImage: target, archive, helperPath, version: "2.1.0", arch: "arm64", productName };
  return { home, archive, appDir, volumeRoot, target, executable, input, host: { platform: "linux" as const, home, appDir, removableRoots: onRemovable ? [volumeRoot] : [] } };
}

async function stagedAt(parent: string) {
  const children = (await readdir(parent)).filter(name => name.startsWith(".omni-desktop-update-"));
  expect(children).toHaveLength(1);
  return join(parent, children[0]!);
}

async function linuxApplication(directory: string, version: string, description: string, productName?: "Mangum SI") {
  await mkdir(join(directory, "resources"), { recursive: true });
  const source = await rootFixture();
  const linuxExe = productName ? "mangum-si" : "omni-agi-studio";
  await writeFile(join(source, "package.json"), JSON.stringify({ name: linuxExe, version,
    ...(productName ? { build: { productName: "Mangum SI", appId: "si.mangum.studio" } } : {}) }));
  const asar = createRequire(import.meta.url)("@electron/asar") as { createPackage(source: string, archive: string): Promise<void> };
  await asar.createPackage(source, join(directory, "resources", "app.asar"));
  if (productName) await writeFile(join(directory, "resources/mangum-icon.svg"), '<svg xmlns="http://www.w3.org/2000/svg"/>');
  await writeFile(join(directory, linuxExe), elf("arm64", description), { mode: 0o755 });
}

async function linuxFixture(nextVersion = "2.1.0", extra?: (candidate: string) => Promise<void>, productName?: "Mangum SI") {
  const home = await rootFixture(), incoming = await rootFixture();
  const product = productName ?? "Omni AGI Studio", name = `${product}-2.1.0-Linux-arm64`, candidate = join(incoming, name);
  const target = join(home, `${product}-2.0.0-Linux-arm64`), executable = join(target, productName ? "mangum-si" : "omni-agi-studio");
  await linuxApplication(target, "2.0.0", "old runtime", productName);
  await linuxApplication(candidate, nextVersion, "new runtime", productName);
  await extra?.(candidate);
  const archive = join(home, "download.tar.gz");
  const tar = createRequire(import.meta.url)("tar") as { create(options: { file: string; cwd: string; prefix: string; portable: boolean; gzip: boolean }, paths: string[]): Promise<void> };
  await tar.create({ file: archive, cwd: candidate, prefix: name, portable: true, gzip: true }, ["."]);
  const host = { home, platform: "linux" as const };
  const input = { mode: "linux-portable" as const, archive, executable, version: "2.1.0", arch: "arm64", helperPath, parentPid: process.pid, productName };
  return { home, target, executable, host, input };
}

async function portableRuntimeFixture(productName?: "Mangum SI") {
  const home = await rootFixture(), root = join(home, "portable"), control = join(root, ".omni-portable-runtime");
  const linuxExe = productName ? "mangum-si" : "omni-agi-studio";
  const workspaceId = "00000000-1111-2222-3333-444444444444", slot = "slot-99999999-1111-2222-3333-444444444444";
  const candidate = join(control, slot);
  await linuxApplication(root, "2.0.0", "old runtime", productName);
  await mkdir(control, { mode: 0o700 });
  await linuxApplication(candidate, "2.1.0", "replacement", productName);
  const digest = (bytes: Buffer | string) => createHash("sha256").update(bytes).digest("hex");
  const descriptor = async (directory: string, release: string, slot: string | null) => {
    const receiptPath = "resources/tools/portable-runtime.json";
    await mkdir(join(directory, "resources/tools"));
    await writeFile(join(directory, receiptPath), release);
    const files = await Promise.all([linuxExe, "resources/app.asar", receiptPath, ...(productName ? ["resources/mangum-icon.svg"] : [])].map(async path => {
      const file = join(directory, path), bytes = await readFile(file);
      return { path, bytes: bytes.length, sha256: digest(bytes), mode: (await lstat(file)).mode & 0o777 };
    }));
    return { slot, receiptSha256: digest(release), runtime: { platform: "linux" as const, architecture: "arm64" as const,
      workerArchitecture: "arm64" as const, executable: linuxExe, files } };
  };
  const previous = await descriptor(root, "original receipt", null), replacement = {
    ...await descriptor(candidate, "next receipt", slot), release: { appVersion: "2.1.0", sourceCommit: "a".repeat(40), archiveSha256: "b".repeat(64) }
  };
  const manifestSha256 = digest("original manifest");
  const marker = JSON.stringify({ format: "omni-portable-launcher", version: 1, manifest: "portable-workspace.json", id: workspaceId, manifestSha256 });
  await writeFile(join(root, "omni-portable.json"), marker);
  await writeFile(join(root, "portable-workspace.json"), "original manifest");
  await mkdir(join(root, "data", "brains"), { recursive: true });
  await writeFile(join(root, "data", "brains", "persisted.fixture"), "latest saved state");
  const executable = join(root, linuxExe);
  const boot = readPortableBootstrap({ platform: "linux", packaged: true, executablePath: executable, installedUserDataRoot: home, productName })!;
  await mkdir(boot.deviceDataRoot, { recursive: true, mode: 0o700 });
  await writeFile(join(boot.deviceDataRoot, "portable-destination.json"), "original approval");
  const launcher = portableLinuxLauncher(slot, productName), old = await readFile(executable);
  const transition = { format: "omni-portable-runtime-transition" as const, version: 1 as const, platform: "linux" as const, manifestSha256,
    workspaceId, previous, replacement };
  await helper().preparePortableRuntimeExchange({ root: boot.root, deviceDataRoot: boot.deviceDataRoot, locationSha256: boot.locationSha256,
    executable, parentPid: process.pid, helperPath, transition, launcher, productName }, { platform: "linux" });
  const stage = join(control, (await readdir(control)).find(leaf => leaf.startsWith("transaction-"))!);
  return { stage, root, home, control, executable, candidate, slot, boot, old, launcher, marker, digest };
}

async function macFixture({ candidateTeam = "VENDORTEAM", eligible = true, nextVersion = "2.1.0", nativeExtractor = false, productName }: {
  candidateTeam?: string; eligible?: boolean; nextVersion?: string; nativeExtractor?: boolean; productName?: "Mangum SI" } = {}) {
  const product = productName ?? "Omni AGI Studio", appId = productName ? "si.mangum.studio" : "ai.omniagi.studio";
  const home = await rootFixture(), archive = join(home, "download.zip"), candidate = join(await rootFixture(), `${product}.app`);
  const target = join(home, `${product}.app`), relativeExe = join("Contents", "MacOS", product);
  for (const [folder, version, data] of [[target, "2.0.0", "installed bundle"], [candidate, nextVersion, "staged bundle"]] as const) {
    await mkdir(join(folder, "Contents", "MacOS"), { recursive: true });
    await writeFile(join(folder, relativeExe), data, { mode: 0o755 });
    await writeFile(join(folder, "Contents", "Info.plist"), JSON.stringify({ CFBundleIdentifier: appId, CFBundleExecutable: product, CFBundleShortVersionString: version }));
  }
  if (nativeExtractor) execFileSync("/usr/bin/ditto", ["-c", "-k", "--keepParent", candidate, archive]);
  else await writeFile(archive, "zip fixture handled by the test's native adapter");
  const executable = join(target, relativeExe), input = { mode: "mac" as const, archive, executable, version: "2.1.0", arch: "arm64", helperPath, parentPid: process.pid, productName };
  const run: NonNullable<NonNullable<Parameters<PosixHelper["preparePosixUpdate"]>[1]>["run"]> = async (command, args, options) => {
    if (nativeExtractor && ["/usr/bin/sandbox-exec", "/usr/bin/zipinfo"].includes(command)) {
      return { stdout: execFileSync(command, args, { encoding: "utf8", env: { ...process.env, ...(options?.scratch && { TMPDIR: options.scratch }), LC_ALL: "C" } }), stderr: "" };
    }
    if (command === "/usr/bin/zipinfo") return { stdout: "4 files, 512 bytes uncompressed, 300 bytes compressed", stderr: "" };
    if (command === "/usr/bin/sandbox-exec") {
      await cp(candidate, join(args.at(-1)!, `${product}.app`), { recursive: true });
      return { stdout: "", stderr: "" };
    }
    if (command === "/usr/bin/plutil") {
      const plist = JSON.parse(await readFile(args.at(-1)!, "utf8")) as Record<string, unknown>;
      return { stdout: `${plist[args[1]!] as string}\n`, stderr: "" };
    }
    if (command === "/usr/sbin/spctl") {
      if (!eligible && args.includes("--assess")) throw new Error("Gatekeeper rejected this fixture");
      return { stdout: "assessments enabled\n", stderr: "accepted\nsource=Notarized Developer ID\n" };
    }
    if (command === "/usr/bin/lipo") return { stdout: "", stderr: "" };
    if (command === "/usr/bin/codesign") {
      const team = args.at(-1)!.includes(".omni-desktop-update-") ? candidateTeam : "VENDORTEAM";
      return { stdout: "", stderr: `Identifier=${appId}\nTeamIdentifier=${team}\n` };
    }
    throw new Error(`Unexpected native call ${command}`);
  };
  return { home, target, executable, relativeExe, input, host: { platform: "darwin" as const, run } };
}

describe.skipIf(process.platform === "win32")("POSIX desktop update", () => {
  it("stages and swaps a Mangum Linux release without accepting an Omni package", async () => {
    const f = await linuxFixture("2.1.0", undefined, "Mangum SI");
    await helper().preparePosixUpdate(f.input, f.host);
    const stage = await stagedAt(f.home);
    expect(JSON.parse(await readFile(join(stage, "plan.json"), "utf8"))).toMatchObject({ productName: "Mangum SI" });
    await helper().runPosixUpdate(stage, { ...f.host, waitForExit: async () => {}, relaunch: async directory => {
      expect(await readFile(join(directory, "mangum-si"))).toEqual(elf("arm64", "new runtime"));
    } });
    expect(await readFile(f.executable)).toEqual(elf("arm64", "new runtime"));
    const foreign = await linuxFixture();
    await expect(helper().preparePosixUpdate({ ...f.input, archive: foreign.input.archive }, f.host)).rejects.toThrow(/expected|identity|archive|release/i);
  });

  it("stages a Mangum portable runtime and inspects only its product-specific recovery receipt", async () => {
    const f = await linuxFixture("2.1.0", async candidate => {
      await mkdir(join(candidate, "resources/tools"));
      await writeFile(join(candidate, "resources/tools/portable-runtime.json"), runtimeReceipt("linux", { executable: "mangum-si" }));
    }, "Mangum SI");
    const archiveIdentityValue = await archiveIdentity(f.input.archive);
    await expect(helper().inspectPortableRuntimeRecovery({ ...f.input, archiveIdentity: archiveIdentityValue, sourceCommit: "a".repeat(40) }, f.host)).resolves.toBe(true);
    const staged = await helper().stagePortableWorkspaceRuntime({ ...f.input, archiveIdentity: archiveIdentityValue }, f.host);
    expect(await readFile(join(staged.directory, "mangum-si"))).toEqual(elf("arm64", "new runtime"));
    await staged.discard();
    const wrong = await linuxFixture("2.1.0", async candidate => {
      await mkdir(join(candidate, "resources/tools"));
      await writeFile(join(candidate, "resources/tools/portable-runtime.json"), runtimeReceipt("linux"));
    }, "Mangum SI");
    await expect(helper().inspectPortableRuntimeRecovery({ ...wrong.input, archiveIdentity: await archiveIdentity(wrong.input.archive), sourceCommit: "a".repeat(40) }, wrong.host)).resolves.toBe(false);
  });

  it("carries Mangum identity through a sealed launcher exchange without changing saved files", async () => {
    const f = await portableRuntimeFixture("Mangum SI");
    await helper().runPortableRuntimeExchange(f.stage, { platform: "linux", waitForExit: async () => {}, relaunch: async directory => {
      expect(directory).toBe(f.boot.root);
      expect(await readFile(f.executable, "utf8")).toContain("/mangum-si");
    } });
    expect(await readFile(join(f.root, "data/brains/persisted.fixture"), "utf8")).toBe("latest saved state");
    expect(readPortableBootstrap({ productName: "Mangum SI", platform: "linux", packaged: true,
      executablePath: join(f.candidate, "mangum-si"), installedUserDataRoot: f.home })).toMatchObject({ runtimeSlot: f.slot });
  });

  it("validates the Mangum macOS bundle identity and preserves native signer checks", async () => {
    const f = await macFixture({ productName: "Mangum SI" });
    await helper().preparePosixUpdate(f.input, f.host);
    await helper().runPosixUpdate(await stagedAt(f.home), { ...f.host, waitForExit: async () => {}, relaunch: async directory => {
      expect(await readFile(join(directory, "Contents/MacOS/Mangum SI"), "utf8")).toBe("staged bundle");
    } });
    const badSigner = await macFixture({ productName: "Mangum SI", candidateTeam: "WRONGTEAM1" });
    await expect(helper().preparePosixUpdate(badSigner.input, badSigner.host)).rejects.toThrow(/team|publisher/i);
    const wrongApp = await macFixture();
    await expect(helper().preparePosixUpdate({ ...wrongApp.input, productName: "Mangum SI" }, wrongApp.host)).rejects.toThrow(/installed|bundle|identified/i);
  });

  it("recognizes only a Mangum AppImage launch path for a Mangum update", async () => {
    const f = await imageFixture(false, "Mangum SI");
    const prepared = await helper().preparePosixUpdate(f.input, f.host);
    await prepared.discard();
    const foreign = await imageFixture();
    await expect(helper().preparePosixUpdate({ ...foreign.input, productName: "Mangum SI" }, foreign.host)).rejects.toThrow(/running|release/i);
  });

  it.each([
    ["exact", {}, true], ["legacy", { runtimeTransitionProtocol: undefined }, false],
    ["unsupported protocol", { runtimeTransitionProtocol: 2 }, false], ["string protocol", { runtimeTransitionProtocol: "1" }, false],
    ["different version", { appVersion: "2.0.0" }, false], ["different commit", { sourceCommit: "c".repeat(40) }, false],
    ["different shell architecture", { architecture: "x64" }, false], ["different worker architecture", { workerArchitecture: "x64" }, false],
  ] as const)("reads the %s Linux recovery receipt without extracting the runtime", async (_description, overrides, supportsRecovery) => {
    const f = await linuxFixture("2.1.0", async candidate => {
      const tools = join(candidate, "resources/tools");
      await mkdir(tools);
      await writeFile(join(tools, "portable-runtime.json"), runtimeReceipt("linux", overrides));
    });
    const before = await readdir(f.home);
    await expect(helper().inspectPortableRuntimeRecovery({ ...f.input, archiveIdentity: await archiveIdentity(f.input.archive),
      sourceCommit: "a".repeat(40) }, f.host)).resolves.toBe(supportsRecovery);
    expect(await readdir(f.home)).toEqual(before);
  });

  it("rejects a substituted archive identity before inspecting its recovery receipt", async () => {
    const f = await linuxFixture();
    await expect(helper().inspectPortableRuntimeRecovery({ ...f.input, archiveIdentity: "changed", sourceCommit: "a".repeat(40) }, f.host))
      .rejects.toThrow(/verified download/i);
  });

  it.runIf(process.platform === "darwin").each([[false, undefined], [true, undefined], [false, "Mangum SI"], [true, "Mangum SI"]] as const)("reads only the exact regular recovery receipt from a macOS ZIP (linked: %s, product: %s)", async (linked, productName) => {
    const product = productName ?? "Omni AGI Studio";
    const home = await rootFixture(), app = join(home, `${product}.app`), resources = join(app, "Contents", "Resources");
    const archive = join(home, "download.zip"), location = join(resources, "portable-runtime.json");
    await mkdir(resources, { recursive: true });
    await writeFile(linked ? join(resources, "other.json") : location, runtimeReceipt("darwin", { executable: `Contents/MacOS/${product}` }));
    if (linked) await symlink("other.json", location);
    execFileSync("/usr/bin/ditto", ["-c", "-k", "--keepParent", app, archive]);
    const before = await readdir(home);
    await expect(helper().inspectPortableRuntimeRecovery({ mode: "mac", archive, archiveIdentity: await archiveIdentity(archive),
      version: "2.1.0", arch: "arm64", sourceCommit: "a".repeat(40), productName }, { platform: "darwin" })).resolves.toBe(!linked);
    expect(await readdir(home)).toEqual(before);
  });

  it("copies the Linux release into the already reserved private runtime slot", async () => {
    const root = await rootFixture(), source = join(root, "source"), slot = join(root, "reserved");
    await linuxApplication(source, "2.1.0", "staged runtime");
    await symlink("app.asar", join(source, "resources", "metadata-link"));
    await mkdir(slot, { mode: 0o700 });
    const owner = (await lstat(slot)).ino;
    await copyStagedPortableRuntime(source, slot, "linux");
    expect((await lstat(slot)).ino).toBe(owner);
    expect(await readFile(join(slot, "omni-agi-studio"))).toEqual(elf("arm64", "staged runtime"));
    expect((await lstat(join(slot, "resources", "metadata-link"))).isSymbolicLink()).toBe(true);
    await expect(copyStagedPortableRuntime(source, slot, "linux")).rejects.toThrow(/already exists/i);
  });

  it("boots the original with a dead writer whose complete lock inode was published just before a crash", async () => {
    const f = await portableRuntimeFixture(), pending = join(f.control, ".writer-crashed.next");
    const exit = spawnSync(process.execPath, ["-e", ""]);
    expect(exit.status).toBe(0);
    await writeFile(pending, JSON.stringify({ pid: exit.pid, workspaceId: f.boot.workspaceId }), { mode: 0o600 });
    await link(pending, join(f.control, "writer.json"));
    expect(readPortableBootstrap({ platform: "linux", packaged: true, executablePath: f.executable, installedUserDataRoot: f.home }))
      .toMatchObject({ workspaceId: f.boot.workspaceId });
  });

  it.each([false, true])("atomically publishes or rolls back the Linux launcher (injected post-switch fault: %s)", async fault => {
    const f = await portableRuntimeFixture();
    let launch = false;
    const run = helper().runPortableRuntimeExchange(f.stage, { platform: "linux", waitForExit: async () => undefined,
      relaunch: async (target, _mode, ...notice: unknown[]) => {
        expect(target).toBe(f.boot.root);
        expect(await readdir(f.control)).not.toContain("writer.json");
        expect(await readFile(f.executable)).toEqual(fault ? f.old : Buffer.from(f.launcher));
        expect(notice).toEqual(fault ? [true] : []);
        launch = true;
      }, ...(fault ? { rename: async (from: string, to: string) => {
        await rename(from, to); throw new Error("injected fault immediately after atomic publish");
      } } : {}) });
    if (fault) await expect(run).rejects.toThrow("injected fault");
    else await run;
    expect(launch).toBe(true);
    if (fault) expect(JSON.parse(await readFile(join(f.stage, "result.json"), "utf8"))).toMatchObject({
      state: "original-relaunch-requested", error: "injected fault immediately after atomic publish"
    });
    expect(await readFile(f.executable)).toEqual(fault ? f.old : Buffer.from(f.launcher));
    expect(await readFile(join(f.root, "data", "brains", "persisted.fixture"), "utf8")).toBe("latest saved state");
    expect(await readFile(join(f.root, "omni-portable.json"), "utf8")).toBe(f.marker);
    expect(await readFile(join(f.boot.deviceDataRoot, "portable-destination.json"), "utf8")).toBe("original approval");
    expect(() => assertPortableLaunchStillCurrent(f.boot, { platform: "linux", packaged: true,
      executablePath: f.executable, installedUserDataRoot: f.home })).toThrow(/changed during launch/);
    const authorized = JSON.parse(await readFile(join(f.boot.deviceDataRoot, "portable-runtime-authority.json"), "utf8"));
    expect(authorized.transitionSha256s).toEqual([f.digest(await readFile(join(f.control, "transition.json")))]);
    const args = { platform: "linux", packaged: true, executablePath: join(f.candidate, "omni-agi-studio"), installedUserDataRoot: f.home };
    if (fault) expect(() => readPortableBootstrap(args)).toThrow(/currently selected/);
    else expect(readPortableBootstrap(args)).toMatchObject({ runtimeSlot: f.slot, workspaceId: f.boot.workspaceId, userDataRoot: f.boot.userDataRoot });
  });

  it("does not relaunch when the active launcher has neither proven identity after the parent exited", async () => {
    const f = await portableRuntimeFixture();
    let launch = false;
    await expect(helper().runPortableRuntimeExchange(f.stage, { platform: "linux", waitForExit: async () => undefined,
      relaunch: async () => { launch = true; }, rename: async (from, to) => {
        await rename(from, to);
        const other = join(f.stage, "unknown-launcher");
        await writeFile(other, "unknown new launcher", { mode: 0o755 });
        await rename(other, to);
        throw new Error("unexpected active launcher replacement");
      }
    })).rejects.toThrow("unexpected active launcher replacement");
    expect(launch).toBe(false);
    expect(await readdir(f.control)).not.toContain("writer.json");
    expect(await readFile(f.executable, "utf8")).toBe("unknown new launcher");
  });

  it("stages a verified Linux runtime for a fresh portable copy without treating the sealed workspace as an installation target", async () => {
    const f = await linuxFixture();
    await mkdir(join(f.target, "data"));
    await writeFile(join(f.target, "data", "saved.fixture"), "existing portable saved data");
    await writeFile(join(f.target, "omni-portable.json"), "existing sealed marker");
    const staged = await helper().stagePortableWorkspaceRuntime({ ...f.input, mode: "linux-portable",
      archiveIdentity: await archiveIdentity(f.input.archive) }, f.host);
    expect(await readFile(join(staged.directory, "omni-agi-studio"))).toEqual(elf("arm64", "new runtime"));
    expect(await readFile(f.executable)).toEqual(elf("arm64", "old runtime"));
    expect(await readFile(join(f.target, "data", "saved.fixture"), "utf8")).toBe("existing portable saved data");
    expect(await readFile(join(f.target, "omni-portable.json"), "utf8")).toBe("existing sealed marker");
    await staged.discard();
    expect((await readdir(f.home)).some(name => name.startsWith(".omni-desktop-update-"))).toBe(false);
  });

  it("rejects a macOS portable-copy package that Gatekeeper refuses and discards its staging tree", async () => {
    const f = await macFixture({ eligible: false });
    await expect(helper().stagePortableWorkspaceRuntime({ ...f.input, archiveIdentity: await archiveIdentity(f.input.archive) }, f.host)).rejects.toThrow(/Gatekeeper/i);
    expect((await readdir(f.home)).some(name => name.startsWith(".omni-desktop-update-"))).toBe(false);
    expect(await readFile(f.executable, "utf8")).toBe("installed bundle");
  });

  it("waits for the original process before replacing the AppImage and keeps its recovery copy", async () => {
    const { home, host, input, target } = await imageFixture();
    await helper().preparePosixUpdate(input, host);
    await helper().runPosixUpdate(await stagedAt(home), {
      ...host,
      waitForExit: async () => { expect(await readFile(target)).toEqual(elf("arm64", "original", true)); },
      relaunch: async executable => {
        expect(executable).toBe(await import("node:fs/promises").then(fs => fs.realpath(target)));
        expect(await readFile(executable)).toEqual(elf("arm64", "replacement", true));
      }
    });
    expect(await readFile(target)).toEqual(elf("arm64", "replacement", true));
    expect((await lstat(target)).mode & 0o111).not.toBe(0);
    expect(await readFile(join(await stagedAt(home), "previous"))).toEqual(elf("arm64", "original", true));
  });

  it("restores the original AppImage if the replacement cannot be started", async () => {
    const { home, host, input, target } = await imageFixture();
    await helper().preparePosixUpdate(input, host);
    await expect(helper().runPosixUpdate(await stagedAt(home), {
      ...host, waitForExit: async () => {}, relaunch: async executable => {
        if ((await readFile(executable)).equals(elf("arm64", "replacement", true))) throw new Error("simulated native start rejection");
      }
    })).rejects.toThrow(/start rejection/);
    expect(await readFile(target)).toEqual(elf("arm64", "original", true));
  });

  it("restores the original AppImage on a filesystem that does not support hardlinks", async () => {
    const { volumeRoot, host, input, target } = await imageFixture(true);
    await helper().preparePosixUpdate(input, host);
    const stage = await stagedAt(volumeRoot);
    let hardlinkUnavailable = false;
    await expect(helper().runPosixUpdate(stage, {
      ...host, waitForExit: async () => {},
      link: async () => { hardlinkUnavailable = true; throw Object.assign(new Error("hardlinks unavailable"), { code: "EOPNOTSUPP" }); },
      relaunch: async path => {
        if ((await readFile(path)).equals(elf("arm64", "replacement", true))) throw new Error("native start rejected");
      }
    })).rejects.toThrow(/native start rejected/);
    expect(hardlinkUnavailable).toBe(true);
    expect(await readFile(target)).toEqual(elf("arm64", "original", true));
  });

  it("counts a successful native spawn as handoff even if the relaunched process exits immediately", async () => {
    const home = await rootFixture(), program = join(home, "short-lived-test-script");
    await writeFile(program, "#!/bin/sh\nexit 7\n", { mode: 0o700 });
    await expect(helper().relaunchPosix(program, "linux-appimage")).resolves.toBeUndefined();
    await expect(helper().relaunchPosix(join(home, "missing"), "linux-appimage")).rejects.toMatchObject({ code: "ENOENT" });

    const recovered = join(home, "restored-fixture", "omni-agi-studio");
    await mkdir(join(home, "restored-fixture"));
    await writeFile(recovered, '#!/bin/sh\nprintf "%s" "$1" > "$0.notice"\n', { mode: 0o700 });
    const relaunch = helper().relaunchPosix as (path: string, mode: "linux-portable", restored: true) => Promise<void>;
    await relaunch(join(home, "restored-fixture"), "linux-portable", true);
    await expect.poll(() => readFile(`${recovered}.notice`, "utf8").catch(() => "")).toBe("--omni-portable-update-restored");
  });

  it("rejects an AppImage with a different ELF architecture before staging", async () => {
    const { home, host, input, archive, target } = await imageFixture();
    await writeFile(archive, elf("x64", "wrong architecture", true));
    await expect(helper().preparePosixUpdate(input, host)).rejects.toThrow(/architecture/);
    expect(await readFile(target)).toEqual(elf("arm64", "original", true));
    expect((await readdir(home)).some(name => name.startsWith(".omni-desktop-update-"))).toBe(false);
  });

  it("rejects a forged AppImage marker without a matching SquashFS payload", async () => {
    const { host, input, archive, target } = await imageFixture();
    await writeFile(archive, elf("arm64", "forged", true).subarray(0, 64));
    await expect(helper().preparePosixUpdate(input, host)).rejects.toThrow(/image|payload/i);
    expect(await readFile(target)).toEqual(elf("arm64", "original", true));
  });

  it("allows an owned AppImage on an explicitly identified removable mount", async () => {
    const { volumeRoot, host, input, target } = await imageFixture(true);
    const prepared = await helper().preparePosixUpdate(input, host);
    await stagedAt(volumeRoot);
    await prepared.discard();
    expect(await readFile(target)).toEqual(elf("arm64", "original", true));
  });

  it("does not stage beside an AppImage on an other-user-writable volume", async () => {
    const { volumeRoot, host, input, target } = await imageFixture(true);
    await chmod(volumeRoot, 0o777);
    await expect(helper().preparePosixUpdate(input, host)).rejects.toThrow(/not writable by other users|shared/i);
    expect(await readFile(target)).toEqual(elf("arm64", "original", true));
  });

  it("refuses to swap a target whose identity changed after staging", async () => {
    const { home, host, input, target } = await imageFixture();
    await helper().preparePosixUpdate(input, host);
    await rename(target, join(home, "moved-by-user.AppImage"));
    await writeFile(target, elf("arm64", "another install", true), { mode: 0o755 });
    await expect(helper().runPosixUpdate(await stagedAt(home), { ...host, waitForExit: async () => {} })).rejects.toThrow(/changed/);
    expect(await readFile(target)).toEqual(elf("arm64", "another install", true));
  });

  it("does not replace a symlinked AppImage", async () => {
    const { home, host, input, target } = await imageFixture(), other = join(home, "real.AppImage");
    await rename(target, other);
    await symlink(other, target);
    await expect(helper().preparePosixUpdate(input, host)).rejects.toThrow(/link|regular file/);
    expect(await readFile(other)).toEqual(elf("arm64", "original", true));
  });

  it("only discards its own private stage when a prepared update is cancelled", async () => {
    const { home, host, input, target, archive } = await imageFixture();
    const update = await helper().preparePosixUpdate(input, host);
    const stage = await stagedAt(home);
    expect((await lstat(stage)).mode & 0o777).toBe(0o700);
    await update.discard();
    await expect(lstat(stage)).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readFile(target)).toEqual(elf("arm64", "original", true));
    expect(await readFile(archive)).toEqual(elf("arm64", "replacement", true));
  });

  it("applies an exact Linux tar.gz release only to a dedicated app folder", async () => {
    const path = join("resources", "engine-runtime", "a".repeat(110), "b".repeat(110), "c".repeat(110), "data");
    const { home, target, executable, host, input } = await linuxFixture("2.1.0", async directory => {
      await mkdir(join(directory, path, ".."), { recursive: true });
      await writeFile(join(directory, path), "nested tar pathname");
    });
    await helper().preparePosixUpdate(input, host);
    const stage = await stagedAt(home);
    await helper().runPosixUpdate(stage, { ...host, waitForExit: async () => {}, relaunch: async directory => {
      expect(directory.endsWith("Omni AGI Studio-2.0.0-Linux-arm64")).toBe(true);
      expect(await readFile(join(directory, "omni-agi-studio"))).toEqual(elf("arm64", "new runtime"));
    } });
    expect(await readFile(executable)).toEqual(elf("arm64", "new runtime"));
    expect(await readFile(join(target, path), "utf8")).toBe("nested tar pathname");
    expect(await readFile(join(stage, "previous", "omni-agi-studio"))).toEqual(elf("arm64", "old runtime"));
    expect(await lstat(target)).toBeDefined();
  });

  it("refuses an extracted Linux installation holding an unrelated user file", async () => {
    const { target, host, input } = await linuxFixture();
    const document = join(target, "notes.txt");
    await writeFile(document, "keep me");
    await expect(helper().preparePosixUpdate(input, host)).rejects.toThrow(/dedicated|unexpected/);
    expect(await readFile(document, "utf8")).toBe("keep me");
  });

  it("blocks an archive's escaping symbolic link before any Linux replacement", async () => {
    const { host, input, executable } = await linuxFixture("2.1.0", directory => symlink("../../outside", join(directory, "libffmpeg.so")));
    await expect(helper().preparePosixUpdate(input, host)).rejects.toThrow(/link|archive path/);
    expect(await readFile(executable)).toEqual(elf("arm64", "old runtime"));
  });

  it("does not relaunch a Linux package whose bundled identity has the wrong version", async () => {
    const { host, input, executable } = await linuxFixture("9.9.0");
    await expect(helper().preparePosixUpdate(input, host)).rejects.toThrow(/version/);
    expect(await readFile(executable)).toEqual(elf("arm64", "old runtime"));
  });

  it("applies a notarized macOS candidate with the actual bundle version and original signing team", async () => {
    const { home, input, host, executable, relativeExe } = await macFixture();
    await helper().preparePosixUpdate(input, host);
    const stage = await stagedAt(home);
    await helper().runPosixUpdate(stage, { ...host, waitForExit: async () => {}, relaunch: async path => {
      expect(await readFile(join(path, relativeExe), "utf8")).toBe("staged bundle");
    } });
    expect(await readFile(executable, "utf8")).toBe("staged bundle");
    expect(await readFile(join(stage, "previous", relativeExe), "utf8")).toBe("installed bundle");
  });

  it.runIf(process.platform === "darwin")("extracts a macOS ZIP with real ditto confined to the update stage", async () => {
    const { home, input, host, executable, relativeExe } = await macFixture({ nativeExtractor: true });
    await helper().preparePosixUpdate(input, host);
    const stage = await stagedAt(home);
    expect(await readFile(join(stage, "candidate.app", relativeExe), "utf8")).toBe("staged bundle");
    expect(await readFile(executable, "utf8")).toBe("installed bundle");
  });

  it.each([
    [{ candidateTeam: "WRONGTEAM1" }, /team|publisher/i],
    [{ eligible: false }, /Gatekeeper|notari/i],
    [{ nextVersion: "9.9.0" }, /version/i]
  ] as const)("does not stage a macOS bundle with rejected native identity %#", async (settings, error) => {
    const { home, input, host, executable } = await macFixture(settings);
    await expect(helper().preparePosixUpdate(input, host)).rejects.toThrow(error);
    expect((await readdir(home)).some(name => name.startsWith(".omni-desktop-update-"))).toBe(false);
    expect(await readFile(executable, "utf8")).toBe("installed bundle");
  });
});
