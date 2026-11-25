import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
import { chmod, cp, lstat, mkdir, mkdtemp, readFile, readdir, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { PosixHelper } from "../src/main/desktopUpdatePosix";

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

async function imageFixture(onRemovable = false) {
  const home = await rootFixture(), appDir = join(home, ".mount_Omni_test"), executable = join(appDir, "omni-agi-studio");
  const volumeRoot = onRemovable ? await rootFixture() : home;
  await mkdir(appDir);
  await writeFile(executable, elf("arm64", "mounted"), { mode: 0o755 });
  const target = join(volumeRoot, "Omni.AGI.Studio-2.0.0-Linux-arm64.AppImage"), archive = join(home, "download.AppImage");
  await writeFile(target, elf("arm64", "original", true), { mode: 0o755 });
  await writeFile(archive, elf("arm64", "replacement", true));
  const input = { mode: "linux-appimage" as const, parentPid: process.pid, executable, appImage: target, archive, helperPath, version: "2.1.0", arch: "arm64" };
  return { home, archive, appDir, volumeRoot, target, executable, input, host: { platform: "linux" as const, home, appDir, removableRoots: onRemovable ? [volumeRoot] : [] } };
}

async function stagedAt(parent: string) {
  const children = (await readdir(parent)).filter(name => name.startsWith(".omni-desktop-update-"));
  expect(children).toHaveLength(1);
  return join(parent, children[0]!);
}

async function linuxApplication(directory: string, version: string, description: string) {
  await mkdir(join(directory, "resources"), { recursive: true });
  const source = await rootFixture();
  await writeFile(join(source, "package.json"), JSON.stringify({ name: "omni-agi-studio", version }));
  const asar = createRequire(import.meta.url)("@electron/asar") as { createPackage(source: string, archive: string): Promise<void> };
  await asar.createPackage(source, join(directory, "resources", "app.asar"));
  await writeFile(join(directory, "omni-agi-studio"), elf("arm64", description), { mode: 0o755 });
}

async function linuxFixture(nextVersion = "2.1.0", extra?: (candidate: string) => Promise<void>) {
  const home = await rootFixture(), incoming = await rootFixture();
  const name = "Omni AGI Studio-2.1.0-Linux-arm64", candidate = join(incoming, name);
  const target = join(home, "Omni AGI Studio-2.0.0-Linux-arm64"), executable = join(target, "omni-agi-studio");
  await linuxApplication(target, "2.0.0", "old runtime");
  await linuxApplication(candidate, nextVersion, "new runtime");
  await extra?.(candidate);
  const archive = join(home, "download.tar.gz");
  const tar = createRequire(import.meta.url)("tar") as { create(options: { file: string; cwd: string; prefix: string; portable: boolean; gzip: boolean }, paths: string[]): Promise<void> };
  await tar.create({ file: archive, cwd: candidate, prefix: name, portable: true, gzip: true }, ["."]);
  const host = { home, platform: "linux" as const };
  const input = { mode: "linux-portable" as const, archive, executable, version: "2.1.0", arch: "arm64", helperPath, parentPid: process.pid };
  return { home, target, executable, host, input };
}

async function macFixture({ candidateTeam = "VENDORTEAM", eligible = true, nextVersion = "2.1.0", nativeExtractor = false } = {}) {
  const home = await rootFixture(), archive = join(home, "download.zip"), candidate = join(await rootFixture(), "Omni AGI Studio.app");
  const target = join(home, "Omni AGI Studio.app"), relativeExe = join("Contents", "MacOS", "Omni AGI Studio");
  for (const [folder, version, data] of [[target, "2.0.0", "installed bundle"], [candidate, nextVersion, "staged bundle"]] as const) {
    await mkdir(join(folder, "Contents", "MacOS"), { recursive: true });
    await writeFile(join(folder, relativeExe), data, { mode: 0o755 });
    await writeFile(join(folder, "Contents", "Info.plist"), JSON.stringify({ CFBundleIdentifier: "ai.omniagi.studio", CFBundleExecutable: "Omni AGI Studio", CFBundleShortVersionString: version }));
  }
  if (nativeExtractor) execFileSync("/usr/bin/ditto", ["-c", "-k", "--keepParent", candidate, archive]);
  else await writeFile(archive, "zip fixture handled by the test's native adapter");
  const executable = join(target, relativeExe), input = { mode: "mac" as const, archive, executable, version: "2.1.0", arch: "arm64", helperPath, parentPid: process.pid };
  const run: NonNullable<NonNullable<Parameters<PosixHelper["preparePosixUpdate"]>[1]>["run"]> = async (command, args, options) => {
    if (nativeExtractor && ["/usr/bin/sandbox-exec", "/usr/bin/zipinfo"].includes(command)) {
      return { stdout: execFileSync(command, args, { encoding: "utf8", env: { ...process.env, ...(options?.scratch && { TMPDIR: options.scratch }), LC_ALL: "C" } }), stderr: "" };
    }
    if (command === "/usr/bin/zipinfo") return { stdout: "4 files, 512 bytes uncompressed, 300 bytes compressed", stderr: "" };
    if (command === "/usr/bin/sandbox-exec") {
      await cp(candidate, join(args.at(-1)!, "Omni AGI Studio.app"), { recursive: true });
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
      return { stdout: "", stderr: `Identifier=ai.omniagi.studio\nTeamIdentifier=${team}\n` };
    }
    throw new Error(`Unexpected native call ${command}`);
  };
  return { home, target, executable, relativeExe, input, host: { platform: "darwin" as const, run } };
}

describe.skipIf(process.platform === "win32")("POSIX desktop update", () => {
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
