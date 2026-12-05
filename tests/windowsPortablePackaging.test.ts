import { mkdtemp, mkdir, writeFile, readFile, rm, realpath, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, win32 } from "node:path";
import { pathToFileURL } from "node:url";
import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
import { runInNewContext } from "node:vm";
import type { Writable } from "node:stream";
import { finished } from "node:stream/promises";
import { createPackage, uncache } from "@electron/asar";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(path => rm(path, { recursive: true, force: true }))); });
const require = createRequire(import.meta.url);
function pe(machine: number): Buffer { const bytes = Buffer.alloc(70); bytes.writeUInt16LE(0x5a4d, 0); bytes.writeUInt32LE(64, 60); bytes.writeUInt32LE(0x4550, 64); bytes.writeUInt16LE(machine, 68); return bytes; }
async function fixture(portable: boolean, productName = "Omni AGI Studio") {
  const root = await mkdtemp(join(tmpdir(), "omni-portable-packaging-")); roots.push(root);
  await mkdir(join(root, "resources", "engine-runtime"), { recursive: true }); await writeFile(join(root, `${productName}.exe`), pe(0xaa64)); await writeFile(join(root, "resources", "engine-runtime", "omni-engine.exe"), pe(0x8664));
  const source = join(root, "owned-inert-asar"); await mkdir(join(source, "out", "main"), { recursive: true });
  await writeFile(join(source, "package.json"), JSON.stringify({ name: productName === "Magnum AI" ? "magnum-ai" : "omni-agi-studio", version: "1.1.1", main: "out/main/index.js" }));
  await writeFile(join(source, "out", "main", "index.js"), portable ? "/* Never executed fixture: omni-portable-launcher omni-portable-workspace portable-destination.json portable-adoption */" : "/* Deliberately stale inert main */");
  // This pinned ASAR version resolves to out.end()'s Writable before its OS
  // handle is closed. A receipt must inspect completed actual archive bytes.
  const archive = await createPackage(source, join(root, "resources", "app.asar")) as unknown as Writable;
  await finished(archive, { cleanup: true }); expect(archive.closed).toBe(true);
  return root;
}
describe("portable Windows build receipts (owned inert files only)", () => {
  it("seals Magnum executable identity from packaged metadata without accepting renamed Omni payloads", async () => {
    const root = await fixture(true, "Magnum AI");
    const receipts = await import(pathToFileURL(join(process.cwd(), "scripts", "portable-runtime-receipt.mjs")).href);
    const options = { directory: root, architecture: "arm64", version: "1.1.1", expectedWorkerArchitecture: "x64" };
    expect(await receipts.writeWindowsPortableRuntimeReceipt(options)).toMatchObject({ executable: "Magnum AI.exe", format: "omni-portable-runtime" });
    expect(await receipts.verifyWindowsPortableRuntimeReceipt(options)).toMatchObject({ runtimeReceiptVerified: true });
    const receiptPath = join(root, "resources", "portable-runtime.json");
    const receipt = JSON.parse(await readFile(receiptPath, "utf8")); receipt.executable = "Omni AGI Studio.exe";
    await writeFile(receiptPath, JSON.stringify(receipt));
    await expect(receipts.verifyWindowsPortableRuntimeReceipt(options)).rejects.toThrow(/receipt|identity/);
  });

  beforeEach(() => {
    for (const key of ["GITHUB_ACTIONS", "OMNI_MINI_CUDA_SIDECAR_STAGE", "OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE", "OMNI_RELEASE_COMMIT"]) vi.stubEnv(key, "");
  });
  afterEach(() => vi.unstubAllEnvs());
  it("refuses an unqualified ARM64 worker on the normal Windows package route", async () => {
    const root = await fixture(true), hook = require(join(process.cwd(), "scripts", "portable-runtime-after-pack.cjs")) as (context: unknown) => Promise<void>;
    await writeFile(join(root, "resources", "engine-runtime", "omni-engine.exe"), pe(0xaa64));
    await expect(hook({ electronPlatformName: "win32", arch: 3, appOutDir: root, packager: { appInfo: { version: "1.1.1" } } })).rejects.toThrow("expected x64 worker");
  });
  it("routes the sealed engine and frozen worker through electron-builder's real resource copy", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-windows-arm64-packaging-")); roots.push(root);
    const candidate = { engine: join(root, "approved-stage", "engine"), "engine-runtime": join(root, "approved-stage", "worker") };
    const checkout = join(root, "checkout"), resources = join(root, "candidate-output", "resources");
    for (const directory of [...Object.values(candidate), join(checkout, "engine"), join(checkout, "engine-dist", "omni-engine")]) await mkdir(directory, { recursive: true });
    await writeFile(join(candidate.engine, "worker.py"), "approved source");
    await writeFile(join(candidate["engine-runtime"], "omni-engine.exe"), pe(0xaa64));
    await writeFile(join(checkout, "engine", "worker.py"), "unapproved source");
    await writeFile(join(checkout, "engine-dist", "omni-engine", "omni-engine.exe"), pe(0x8664));
    await writeFile(join(checkout, "LICENSE.md"), "base license resource");
    const baseResources = [{ from: "engine", to: "engine", filter: ["**/*", "!**/*.pyc"] },
      { from: "engine-dist/omni-engine", to: "engine-runtime" }, { from: "LICENSE.md", to: "licenses/LICENSE.md" }];
    await writeFile(join(candidate.engine, "worker.pyc"), "excluded cache");
    const overlay = require(join(process.cwd(), "scripts", "windows-arm64-qualification-builder.cjs")) as {
      candidateResources(base: typeof baseResources, candidate: Record<string, string>): typeof baseResources
    };
    const extraResources = overlay.candidateResources(baseResources, candidate);
    const builder = require("app-builder-lib/out/fileMatcher.js");
    await builder.copyFiles(builder.getFileMatchers({ extraResources }, "extraResources", resources, {
      defaultSrc: checkout, macroExpander: (value: string) => value, customBuildOptions: {}, globalOutDir: dirname(resources)
    }));
    expect(await readFile(join(resources, "engine", "worker.py"), "utf8")).toBe("approved source");
    expect(await readFile(join(resources, "engine-runtime", "omni-engine.exe"))).toEqual(pe(0xaa64));
    expect(await readFile(join(resources, "licenses", "LICENSE.md"), "utf8")).toBe("base license resource");
    await expect(readFile(join(resources, "engine", "worker.pyc"))).rejects.toMatchObject({ code: "ENOENT" });
    expect(baseResources[0]?.from).toBe("engine");
    expect(baseResources[1]?.from).toBe("engine-dist/omni-engine");
  });
  it("keeps sealed worker executables out of the signed qualification copy pass", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-signed-native-worker-copy-")); roots.push(root);
    const candidate = { engine: join(root, "stage", "engine"), "engine-runtime": join(root, "stage", "worker") };
    const base = [{ from: "engine", to: "engine", filter: ["**/*", "!**/*.pyc"] },
      { from: "engine-dist/omni-engine", to: "engine-runtime" }, { from: "LICENSE.md", to: "licenses/LICENSE.md" }];
    const builder = require(join(process.cwd(), "scripts", "windows-arm64-qualification-builder.cjs")) as {
      signedQualificationResources(resources: typeof base, candidate: Record<string, string>): {
        normal: typeof base; sealed: typeof base
      };
      copySealedQualificationResources(resources: string, sealed: typeof base): Promise<void>;
    };
    const parts = builder.signedQualificationResources(base, candidate);
    expect(parts.normal).toEqual([base[2]]);
    for (const path of Object.values(candidate)) await mkdir(path, { recursive: true });
    const worker = pe(0xaa64), extra = Buffer.from("source-selected helper PE");
    await writeFile(join(candidate["engine-runtime"], "omni-engine.exe"), worker);
    await writeFile(join(candidate["engine-runtime"], "helper.exe"), extra);
    await writeFile(join(candidate.engine, "worker.py"), "# approved source");
    await writeFile(join(candidate.engine, "worker.pyc"), "excluded scratch");
    const resources = join(root, "candidate", "resources");
    await mkdir(resources, { recursive: true });
    await builder.copySealedQualificationResources(resources, parts.sealed);
    expect(await readFile(join(resources, "engine-runtime", "omni-engine.exe"))).toEqual(worker);
    expect(await readFile(join(resources, "engine-runtime", "helper.exe"))).toEqual(extra);
    expect(await readFile(join(candidate["engine-runtime"], "helper.exe"))).toEqual(extra);
    await expect(readFile(join(resources, "engine", "worker.pyc"))).rejects.toMatchObject({ code: "ENOENT" });
    await expect(builder.copySealedQualificationResources(resources, parts.sealed)).rejects.toThrow(/already exists/);
  });
  it("admits signed native qualification only for an exact clean Git source and an explicit CUDA stage", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-signed-native-checkout-")); roots.push(root);
    const file = join(root, "source.txt");
    const git = (...args: string[]) => execFileSync("git", ["-C", root, ...args], { encoding: "utf8" }).trim();
    git("init", "-q");
    await writeFile(file, "exact fixture source");
    git("add", "source.txt");
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture");
    const sourceCommit = git("rev-parse", "HEAD");
    const check = require(join(process.cwd(), "tests", "checks", "windows-arm64-signed-qualification.cjs")) as {
      checkSignedQualification({ env, root, requireCertificate }: {
        env: Record<string, string>; root: string; requireCertificate: boolean
      }): string
    };
    const cudaStage = await mkdtemp(join(tmpdir(), "omni-signed-native-checkout-cuda-")); roots.push(cudaStage);
    const env = { OMNI_NATIVE_ARM64_SIGNED_COMMIT: sourceCommit, OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE: await realpath(cudaStage) };
    expect(() => check.checkSignedQualification({ env, root, requireCertificate: true })).toThrow(/certificate/);
    expect(check.checkSignedQualification({ env, root, requireCertificate: false })).toBe(sourceCommit);
    expect(() => check.checkSignedQualification({ env: { ...env, OMNI_NATIVE_ARM64_SIGNED_COMMIT: "1".repeat(40) },
      root, requireCertificate: false })).toThrow(/checked-out commit/);
    expect(() => check.checkSignedQualification({ env: { ...env, OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE: "" },
      root, requireCertificate: false })).toThrow(/CUDA stage/);
    await writeFile(file, "changed fixture source");
    expect(() => check.checkSignedQualification({ env, root, requireCertificate: false })).toThrow(/clean checkout/);
    git("update-index", "--assume-unchanged", "source.txt");
    expect(git("status", "--porcelain=v1")).toBe("");
    expect(() => check.checkSignedQualification({ env, root, requireCertificate: false })).toThrow(/masked paths/);
  });
  it("records the exact local signed qualification commit for the native Windows runtime", async () => {
    const root = await fixture(true), hook = require(join(process.cwd(), "scripts", "portable-runtime-after-pack.cjs")) as
      (context: unknown, expectedWorker: string, commit: string) => Promise<void>;
    await writeFile(join(root, "resources", "engine-runtime", "omni-engine.exe"), pe(0xaa64));
    const commit = "a".repeat(40);
    const context = { electronPlatformName: "win32", arch: 3, appOutDir: root, packager: { appInfo: { version: "1.1.1" } } };
    await expect(hook(context, "x64", commit)).rejects.toThrow(/source commitment/);
    await hook(context, "arm64", commit);
    const reader = await import(pathToFileURL(join(process.cwd(), "scripts", "portable-runtime-receipt.mjs")).href) as {
      verifyWindowsPortableRuntimeReceipt(value: { directory: string; version: string; sourceCommit: string }): Promise<unknown>
    };
    expect(await reader.verifyWindowsPortableRuntimeReceipt({ directory: root, version: "1.1.1", sourceCommit: commit }))
      .toMatchObject({ sourceCommit: commit, workerArchitecture: "arm64" });
  });
  it("identifies dirty source paths when refusing a native ARM64 release package", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-native-source-preflight-")); roots.push(root);
    const checkout = join(root, "checkout"), stage = join(root, "stage");
    await mkdir(checkout); await mkdir(stage);
    const git = (...args: string[]) => execFileSync("git", ["-C", checkout, ...args], { encoding: "utf8" }).trim();
    git("init", "-q"); await writeFile(join(checkout, "source.txt"), "original source"); git("add", "source.txt");
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture");
    const commit = git("rev-parse", "HEAD"), selected = await realpath(stage);
    await writeFile(join(selected, "receipt.json"), "{}"); await writeFile(join(selected, "runtime.lock"), "fixture lock");
    await mkdir(join(selected, "cuda"));
    const env = { GITHUB_ACTIONS: "true", OMNI_WINDOWS_ARM64_SOURCE_BUILD: "1", OMNI_NATIVE_ARM64_SOURCE_COMMIT: commit,
      OMNI_NATIVE_ARM64_WORKER_RECEIPT: join(selected, "receipt.json"), OMNI_NATIVE_ARM64_DEPENDENCY_LOCK: join(selected, "runtime.lock"),
      OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE: join(selected, "cuda") };
    const { checkNativeSourceBuild: check } = require(join(process.cwd(), "tests/checks/windows-arm64-source-build.cjs")) as {
      checkNativeSourceBuild(options: { env: Record<string, string>; root: string }): string
    };
    expect(check({ env, root: checkout })).toBe(commit);
    await writeFile(join(checkout, "source.txt"), "changed source");
    expect(() => check({ env, root: checkout })).toThrow(/source\.txt/);
    await writeFile(join(checkout, "source.txt"), "original source");
    await writeFile(join(checkout, "untracked-output.tmp"), "generated output");
    expect(() => check({ env, root: checkout })).toThrow(/untracked-output\.tmp/);
  });
  it("afterPack uses the installed builder's real Arch enum, verifies compiled source presence and records only actual package-byte evidence", async () => {
    const root = await fixture(true), hook = require(join(process.cwd(), "scripts", "portable-runtime-after-pack.cjs")) as (context: unknown) => Promise<void>;
    await hook({ electronPlatformName: "freebsd" }); // No file lookup or receipt for unsupported platforms.
    await hook({ electronPlatformName: "win32", arch: 3, appOutDir: root, packager: { appInfo: { version: "1.1.1" } } });
    const url = pathToFileURL(join(process.cwd(), "scripts", "portable-runtime-receipt.mjs")).href;
    const reader = await import(url) as { verifyWindowsPortableRuntimeReceipt(value: { directory: string; version: string }): Promise<Record<string, unknown>> };
    expect(await reader.verifyWindowsPortableRuntimeReceipt({ directory: root, version: "1.1.1" })).toMatchObject({ desktopArchitecture: "arm64", workerArchitecture: "x64", runtimeReceiptVerified: true, selectedInstanceTested: false, destinationReservationTested: false, neuralAcceptanceTested: false });
    await writeFile(join(root, "resources", "app.asar"), "tampered"); await expect(reader.verifyWindowsPortableRuntimeReceipt({ directory: root, version: "1.1.1" })).rejects.toThrow("ASAR");
  });
  it("rejects a stale desktop build and includes the truthful portable receipt in both ZIP/installed Windows smoke records", async () => {
    const root = await fixture(false), hook = require(join(process.cwd(), "scripts", "portable-runtime-after-pack.cjs")) as (context: unknown) => Promise<void>;
    await expect(hook({ electronPlatformName: "win32", arch: 3, appOutDir: root, packager: { appInfo: { version: "1.1.1" } } })).rejects.toThrow("stale");
    const source = await readFile(join(process.cwd(), "tests", "checks", "smoke-windows-package.ps1"), "utf8");
    expect(source).toContain("tests\\checks\\verify-portable-runtime.mjs"); expect(source).toContain("portableRuntime = $ZipPortable"); expect(source).toContain("portableRuntime = $InstalledPortable"); expect(source).toContain("$Record.selectedInstanceTested -ne $false");
  });
  it("requires the release commit inside the shipped portable receipt and rejects missing or mismatched provenance", async () => {
    const root = await fixture(true);
    const url = pathToFileURL(join(process.cwd(), "scripts", "portable-runtime-receipt.mjs")).href;
    const receipts = await import(url) as {
      writeWindowsPortableRuntimeReceipt(value: { directory: string; architecture: string; version: string; sourceCommit: string }): Promise<unknown>;
      verifyWindowsPortableRuntimeReceipt(value: { directory: string; version: string; sourceCommit: string }): Promise<Record<string, unknown>>;
    };
    const sourceCommit = "a".repeat(40);
    await receipts.writeWindowsPortableRuntimeReceipt({ directory: root, architecture: "arm64", version: "1.1.1", sourceCommit });
    expect(await receipts.verifyWindowsPortableRuntimeReceipt({ directory: root, version: "1.1.1", sourceCommit })).toMatchObject({ sourceCommit, desktopArchitecture: "arm64", workerArchitecture: "x64" });
    await expect(receipts.verifyWindowsPortableRuntimeReceipt({ directory: root, version: "1.1.1", sourceCommit: "b".repeat(40) })).rejects.toThrow("source commit");
    const receiptPath = join(root, "resources", "portable-runtime.json");
    const stored = JSON.parse(await readFile(receiptPath, "utf8"));
    await writeFile(receiptPath, JSON.stringify({ ...stored, sourceCommit: null }));
    await expect(receipts.verifyWindowsPortableRuntimeReceipt({ directory: root, version: "1.1.1", sourceCommit })).rejects.toThrow("source commit");
  });
  it("uses the host ASAR path separator without changing the exact packaged entry-point contract", async () => {
    // Exercise the installed dependency's actual header traversal with Win32
    // path operations, not a newly invented mock lookup or a running EXE.
    const dependencyPath = join(dirname(require.resolve("@electron/asar")), "filesystem.js");
    const dependency = createRequire(dependencyPath), owned = { exports: {} as { Filesystem?: new (root: string) => {
      setHeader(header: unknown, size: number): void; getFile(path: string, follow: boolean): unknown;
    } } };
    runInNewContext(await readFile(dependencyPath, "utf8"), { module: owned, exports: owned.exports,
      require: (id: string) => id === "path" ? win32 : dependency(id), Buffer, BigInt });
    const filesystem = new owned.exports.Filesystem!("C:\\owned-inert-app");
    filesystem.setHeader({ files: { out: { files: { main: { files: { "index.js": { size: 4, offset: "0" } } } } } } }, 0);
    expect(() => filesystem.getFile("out/main/index.js", false)).toThrow(/not found/);
    expect(filesystem.getFile(win32.normalize("out/main/index.js"), false)).toMatchObject({ size: 4, offset: "0" });
    const source = await readFile(join(process.cwd(), "scripts", "portable-runtime-receipt.mjs"), "utf8");
    expect(source).toContain('packaged.main !== "out/main/index.js"');
    expect(source).toContain("extractFile(path, normalize(packaged.main), false)");
    expect(source).not.toContain("extractFile(path, packaged.main, false)");
  });
});

describe("POSIX portable build receipts (inert native headers and archive)", () => {
  it.each([["linux", "Omni AGI Studio"], ["darwin", "Omni AGI Studio"], ["linux", "Magnum AI"], ["darwin", "Magnum AI"]] as const)("requires native permissions and seals %s %s from actual package bytes", async (platform, productName) => {
    const root = await fixture(true, productName), mac = platform === "darwin";
    const executable = mac ? `Contents/MacOS/${productName}` : productName === "Magnum AI" ? "magnum-ai" : "omni-agi-studio";
    const resources = mac ? "Contents/Resources" : "resources";
    const native = Buffer.alloc(64);
    if (mac) { native.writeUInt32LE(0xfeedfacf, 0); native.writeUInt32LE(0x0100000c, 4); }
    else { native.set([0x7f, 0x45, 0x4c, 0x46, 2, 1, 1]); native.writeUInt16LE(183, 18); }
    await mkdir(dirname(join(root, executable)), { recursive: true });
    await mkdir(join(root, resources, "engine-runtime"), { recursive: true });
    await writeFile(join(root, executable), native, { mode: 0o755 });
    await writeFile(join(root, resources, "engine-runtime", "omni-engine"), native, { mode: 0o755 });
    const archive = async (fragment: string) => {
      const path = join(root, "owned-inert-asar");
      await writeFile(join(path, "out", "main", "index.js"), `/* Inert fixture: omni-portable-launcher omni-portable-workspace portable-destination.json portable-adoption ${fragment} */`);
      const archivePath = join(root, resources, "app.asar");
      await finished(await createPackage(path, archivePath) as unknown as Writable, { cleanup: true });
      uncache(archivePath);
    };
    await archive("");
    const url = pathToFileURL(join(process.cwd(), "scripts", "portable-runtime-receipt.mjs")).href;
    const receipts = await import(url) as {
      writePosixPortableRuntimeReceipt(options: unknown): Promise<unknown>;
      verifyPosixPortableRuntimeReceipt(options: unknown): Promise<unknown>;
    };
    const options = { directory: root, platform, architecture: "arm64", version: "1.1.1", sourceCommit: "a".repeat(40) };
    if (((await stat(join(root, executable))).mode & 0o111) === 0) {
      // Windows cannot retain Unix execute bits; refusal must precede sealing.
      await expect(receipts.writePosixPortableRuntimeReceipt(options)).rejects.toThrow("native launch permissions");
      return;
    }
    await expect(receipts.writePosixPortableRuntimeReceipt(options)).rejects.toThrow("stale");
    await archive("portable-posix-native-v1");
    if (mac) {
      await archive("portable-posix-native-v1 omni-portable-runtime-transition");
      const helper = join(root, resources, "tools", "omni-portable-exchange");
      await expect(receipts.writePosixPortableRuntimeReceipt(options)).rejects.toThrow(/exchange helper/);
      await mkdir(dirname(helper), { recursive: true });
      const intel = Buffer.from(native); intel.writeUInt32LE(0x01000007, 4);
      await writeFile(helper, intel, { mode: 0o755 });
      await expect(receipts.writePosixPortableRuntimeReceipt(options)).rejects.toThrow(/exchange helper/);
      await writeFile(helper, native);
    }
    const receipt = await receipts.writePosixPortableRuntimeReceipt(options);
    expect(receipt).toMatchObject({ runtimeLayout: "portable-posix-native-v1", platform, architecture: "arm64", workerArchitecture: "arm64", executable });
    if (mac) expect(receipt).toMatchObject({ runtimeTransitionProtocol: 1 });
    const receiptPath = mac ? "Contents/Resources/portable-runtime.json" : "resources/tools/portable-runtime.json";
    expect(JSON.parse(await readFile(join(root, receiptPath), "utf8"))).toEqual(receipt);
    expect(await receipts.verifyPosixPortableRuntimeReceipt(options)).toMatchObject({ sourceCommit: options.sourceCommit, runtimeReceiptVerified: true, selectedInstanceTested: false, neuralAcceptanceTested: false });
    await writeFile(join(root, resources, "app.asar"), "tampered");
    await expect(receipts.verifyPosixPortableRuntimeReceipt(options)).rejects.toThrow("ASAR");
  });
});
