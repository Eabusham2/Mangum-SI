import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { runInNewContext } from "node:vm";
import { describe, expect, it } from "vitest";

const require = createRequire(import.meta.url);
const signer = require("../scripts/mac-native-kernel-sign.cjs") as {
  createNativeKernelSignOptions(options: Record<string, unknown>, dependencies: Record<string, unknown>): Promise<{
    options: Record<string, unknown> & { optionsForFile(file: string): unknown }; assertCompleted(): void;
  }>;
  finalizeAppNativeKernels(app: string, execute: (...args: unknown[]) => Promise<{ stdout: string }>): Promise<unknown>;
};
const health = await import(pathToFileURL(resolve("scripts/checks/packaged-worker-health.mjs")).href) as {
  packagedWorkerHealthDiagnostic(value: unknown, platform: string): Record<string, unknown>;
};
const app = resolve("work/Kernel fixture.app");
const stockNativeLibraries = ["omni_packed_kernel.dylib", "omni_ultra_packed_kernel.dylib",
  "omni_basic_radix3_kernel.dylib", "omni_basic_radix3_tables_kernel.dylib",
  "omni_basic_radix3_gains_kernel.dylib", "omni_basic_radix3_convolution_kernel.dylib"].flatMap(library => [
    join(app, "Contents/Resources/engine/omni_core/native", library),
    join(app, "Contents/Resources/engine-runtime/_internal/omni_core/native", library)
  ]);
const visionLibraries = ["engine/omni_core", "engine-runtime/_internal/omni_core"].map(module =>
  join(app, "Contents/Resources", module, "native", "omni_basic_radix3_convolution_vision_kernel.dylib"));
const visionManifests = visionLibraries.map(library => join(dirname(library), "basic-convolution-vision-manifest.json"));
const basicCpuWorkerLibraries = ["engine/omni_core", "engine-runtime/_internal/omni_core"].map(module =>
  join(app, "Contents/Resources", module, "native", "omni_basic_radix3_workers_kernel.dylib"));
const basicCpuWorkerManifests = basicCpuWorkerLibraries.map(library => join(dirname(library), "basic-cpu-workers-manifest.json"));
const miniLibraries = ["engine/omni_core", "engine-runtime/_internal/omni_core"].map(module =>
  join(app, "Contents/Resources", module, "native", "omni_mini_littlebit_kernel.dylib"));
const miniManifests = miniLibraries.map(library => join(dirname(library), "mini-littlebit-manifest.json"));
const miniFiles = [...miniLibraries, ...miniManifests];
const nativeLibraries = [...stockNativeLibraries, ...miniLibraries];
const inspectFiles = (found: ReadonlySet<string>) => async (path: string) => {
  if (!found.has(path)) throw Object.assign(new Error("fixture has no file"), { code: "ENOENT" });
  return { isFile: () => true };
};
const requiredFiles = inspectFiles(new Set(miniFiles));

describe("native macOS kernel package custody", () => {
  it("requires both Mini compiler pairs and both signed Mini dylibs before sealing", async () => {
    let seals = 0;
    const found = new Set<string>();
    const setup = () => signer.createNativeKernelSignOptions({ app, platform: "darwin" }, {
      resolveReal: async (path: string) => path, resolveFile: (path: string) => path,
      inspectFile: inspectFiles(found),
      finalize: () => { seals += 1; }
    });
    await expect(setup()).rejects.toThrow("Mini LittleBit signing requires both complete copies");
    for (const path of [...miniLibraries, miniManifests[0]!]) found.add(path);
    await expect(setup()).rejects.toThrow("Mini LittleBit signing requires both complete copies");
    found.add(miniManifests[1]!);
    const wrapped = await setup();
    for (const path of [...stockNativeLibraries, miniLibraries[0]!]) wrapped.options.optionsForFile(path);
    expect(() => wrapped.options.optionsForFile(app)).toThrow("cannot precede");
    expect(seals).toBe(0);
    wrapped.options.optionsForFile(miniLibraries[1]!);
    wrapped.options.optionsForFile(app);
    wrapped.assertCompleted();
    expect(seals).toBe(1);
  });

  it("delegates original signing options and reseals only after all native ABI children in both roots", async () => {
    const events: string[] = [];
    const perFile = { entitlements: "original.entitlements", hardenedRuntime: true };
    const original = { app, platform: "darwin", identity: "original-identity-hash", keychain: "original-keychain",
      hardenedRuntime: true, optionsForFile: () => perFile };
    const wrapped = await signer.createNativeKernelSignOptions(original, { resolveReal: async (path: string) => path,
      resolveFile: (path: string) => path, inspectFile: requiredFiles, finalize: () => { events.push("manifest-seal"); } });
    for (const key of ["identity", "keychain", "hardenedRuntime"]) expect(wrapped.options[key]).toBe(original[key as keyof typeof original]);
    for (const path of nativeLibraries) {
      expect(await wrapped.options.optionsForFile(path)).toBe(perFile);
      events.push("child-signed");
    }
    expect(await wrapped.options.optionsForFile(app)).toBe(perFile);
    events.push("outer-signed"); wrapped.assertCompleted();
    expect(events).toEqual([...nativeLibraries.map(() => "child-signed"), "manifest-seal", "outer-signed"]);
    const vendor = readFileSync(require.resolve("@electron/osx-sign/dist/cjs/sign.js"), "utf8");
    expect(vendor).toContain("for (const filePath of [...children, opts.app])");
    const signingLoop = vendor.slice(vendor.indexOf("for (const filePath of [...children, opts.app])"));
    expect(signingLoop.indexOf("opts.optionsForFile(filePath)")).toBeLessThan(signingLoop.indexOf("await (0, util_1.execFileAsync)('codesign'"));
  });

  it("rejects missing children, foreign roots, after-root callbacks and incomplete signers", async () => {
    let seals = 0;
    const setup = () => signer.createNativeKernelSignOptions({ app, platform: "darwin" }, {
      resolveReal: async (path: string) => path, resolveFile: (path: string) => path, inspectFile: requiredFiles,
      finalize: () => { seals += 1; } });
    const first = await setup();
    expect(() => first.options.optionsForFile(app)).toThrow("cannot precede");
    expect(() => first.assertCompleted()).toThrow("expected native app root");
    expect(() => first.options.optionsForFile(resolve("elsewhere/foreign.dylib"))).toThrow("Unexpected");
    for (const path of nativeLibraries.slice(0, -1)) first.options.optionsForFile(path);
    expect(() => first.options.optionsForFile(app)).toThrow("cannot precede");
    const second = await setup();
    for (const path of nativeLibraries) await second.options.optionsForFile(path);
    await second.options.optionsForFile(app);
    expect(() => second.options.optionsForFile(nativeLibraries[0]!)).toThrow("callback order");
    expect(seals).toBe(1);
  });

  it("requires both complete vision copies and signs both child dylibs before resealing", async () => {
    let seals = 0;
    const found = new Set([...miniFiles, ...visionLibraries, ...visionManifests]);
    const setup = () => signer.createNativeKernelSignOptions({ app, platform: "darwin" }, {
      resolveReal: async (path: string) => path, resolveFile: (path: string) => path, inspectFile: inspectFiles(found),
      finalize: () => { seals += 1; return { basicVisionForward: { available: true } }; } });
    const missing = visionManifests[1]!;
    found.delete(missing);
    await expect(setup()).rejects.toThrow("both complete copies");
    found.add(missing);
    const wrapped = await setup();
    for (const path of [...nativeLibraries, visionLibraries[0]!]) wrapped.options.optionsForFile(path);
    expect(() => wrapped.options.optionsForFile(app)).toThrow("cannot precede");
    expect(seals).toBe(0);
    wrapped.options.optionsForFile(visionLibraries[1]!);
    wrapped.options.optionsForFile(app);
    wrapped.assertCompleted();
    expect(seals).toBe(1);
  });

  it("checks the separate CPU worker pair in both roots and waits for both signed libraries", async () => {
    const found = new Set([...miniFiles, ...basicCpuWorkerLibraries, ...basicCpuWorkerManifests]);
    let seals = 0, available = true;
    const setup = () => signer.createNativeKernelSignOptions({ app, platform: "darwin" }, {
      resolveReal: async (path: string) => path, resolveFile: (path: string) => path, inspectFile: inspectFiles(found),
      finalize: () => { seals += 1; return { basicCpuWorkers: { available } }; } });
    found.delete(basicCpuWorkerManifests[1]!);
    await expect(setup()).rejects.toThrow("both complete copies");
    found.add(basicCpuWorkerManifests[1]!);
    const wrapped = await setup();
    for (const path of [...nativeLibraries, basicCpuWorkerLibraries[0]!]) wrapped.options.optionsForFile(path);
    expect(() => wrapped.options.optionsForFile(app)).toThrow("cannot precede");
    expect(seals).toBe(0);
    wrapped.options.optionsForFile(basicCpuWorkerLibraries[1]!);
    available = false;
    expect(() => wrapped.options.optionsForFile(app)).toThrow("pair finalization disagree");
    available = true;
    wrapped.options.optionsForFile(app);
    wrapped.assertCompleted();
    expect(seals).toBe(2);
  });

  it("matches the installed signer's synchronous options API and finishes sealing before its real outer signing call", async () => {
    const sourcePath = require.resolve("@electron/osx-sign/dist/cjs/sign.js"), dependency = createRequire(sourcePath);
    const events: string[] = [], signingArguments: string[][] = [];
    const owned = { exports: {} as { signApp(options: unknown): Promise<void> } };
    const inertUtil = { debugLog: () => undefined, debugWarn: () => undefined,
      validateOptsApp: async () => undefined, validateOptsPlatform: async () => "darwin",
      getAppContentsPath: () => join(app, "Contents"), walkAsync: async () => [...nativeLibraries],
      execFileAsync: async (command: string, args: string[]) => {
        expect(command).toBe("codesign");
        if (args[0] === "--sign") { signingArguments.push(args); events.push(args.at(-1) === app ? "outer-signed" : "child-signed"); }
        return "";
      } };
    runInNewContext(readFileSync(sourcePath, "utf8"), { module: owned, exports: owned.exports, __dirname: dirname(sourcePath),
      require: (id: string) => id === "./util" ? inertUtil : id === "os" ? { release: () => "24.6.0" } : dependency(id) });
    const original = { app, platform: "darwin", identity: "owned-identity", identityValidation: false,
      keychain: "owned-keychain", preEmbedProvisioningProfile: false, preAutoEntitlements: false,
      optionsForFile: () => ({ entitlements: "owned-original.entitlements", hardenedRuntime: true,
        additionalArguments: ["--identifier", "owned.native.fixture"] }) };
    const wrapped = await signer.createNativeKernelSignOptions(original, { resolveReal: async (path: string) => path,
      resolveFile: (path: string) => path, inspectFile: requiredFiles, finalize: () => { events.push("manifest-seal"); } });
    // Execute the installed signing loop with inert process callbacks only.
    // An async optionsForFile loses entitlements and leaves rootSeen false here.
    await owned.exports.signApp(wrapped.options); wrapped.assertCompleted();
    expect(events).toEqual([...nativeLibraries.map(() => "child-signed"), "manifest-seal", "outer-signed"]);
    expect(signingArguments).toHaveLength(nativeLibraries.length + 1);
    for (const args of signingArguments) {
      expect(args).toEqual(expect.arrayContaining(["--keychain", "owned-keychain", "--entitlements", "owned-original.entitlements",
        "--identifier", "owned.native.fixture", "--options", "runtime"]));
    }
  });

  it("requires separate verified finalizer reports for stock and Mini kernels", async () => {
    const calls: unknown[][] = [];
    const miniCopy = { architecture: "x86_64", compiledPayloadUnchanged: true, sha256: "a".repeat(64), sourceSha256: "d".repeat(64) };
    const report = { nativeKernels: Array.from({ length: 2 }, () => ({ compiledPayloadUnchanged: true, sha256: "a".repeat(64) })),
      ultraNativeKernels: Array.from({ length: 2 }, () => ({ compiledPayloadUnchanged: true, sha256: "b".repeat(64) })),
      basicNativeKernels: [3, 4, 5, 6].map(abi => ({ abi,
        copies: Array.from({ length: 2 }, () => ({ compiledPayloadUnchanged: true, sha256: "c".repeat(64) })) })),
      basicVisionForward: { available: false, copies: [] }, basicCpuWorkers: { available: false, copies: [] },
      miniLittleBitKernels: [miniCopy, { ...miniCopy, sha256: "b".repeat(64) }] };
    expect(await signer.finalizeAppNativeKernels(app, async (...args) => { calls.push(args); return { stdout: JSON.stringify(report) }; })).toEqual(report);
    expect(calls).toHaveLength(1);
    expect(calls[0]![1]).toEqual(["-I", resolve("scripts/finalize-native-kernel-manifest.py"), "--app-root", app]);
    expect(calls[0]![2]).toMatchObject({ timeout: 30_000, maxBuffer: 65_536, windowsHide: true });
    await expect(signer.finalizeAppNativeKernels(app, async () => ({ stdout: JSON.stringify({ nativeKernels: [{}] }) }))).rejects.toThrow("both compiled payloads");
    await expect(signer.finalizeAppNativeKernels(app, async () => ({ stdout: JSON.stringify({ nativeKernels: report.nativeKernels }) })))
      .rejects.toThrow("separate ABI2 payloads");
    await expect(signer.finalizeAppNativeKernels(app, async () => ({ stdout: JSON.stringify({
      ...report, basicNativeKernels: report.basicNativeKernels.slice(0, 3)
    }) }))).rejects.toThrow("both copies of ABI3/4/5/6");
    for (const invalid of [undefined, [miniCopy], [miniCopy, { ...miniCopy, sourceSha256: "f".repeat(64) }]]) {
      await expect(signer.finalizeAppNativeKernels(app, async () => ({ stdout: JSON.stringify({
        ...report, miniLittleBitKernels: invalid
      }) }))).rejects.toThrow("Mini LittleBit finalization did not verify both compiler copies");
    }
    const visionCopy = { architecture: "arm64", compiledPayloadUnchanged: true, sha256: "d".repeat(64), sourceSha256: "e".repeat(64) };
    const complete = { ...report, basicVisionForward: { available: true, copies: [visionCopy, visionCopy] } };
    await expect(signer.finalizeAppNativeKernels(app, async () => ({ stdout: JSON.stringify(complete) }))).resolves.toEqual(complete);
    await expect(signer.finalizeAppNativeKernels(app, async () => ({ stdout: JSON.stringify({
      ...report, basicVisionForward: { available: true, copies: [visionCopy] }
    }) }))).rejects.toThrow("optional compiler pair");
    const workerCopy = { ...visionCopy, stockSourceSha256: "a".repeat(64) };
    const withCpuWorkers = { ...complete, basicCpuWorkers: { available: true, copies: [workerCopy, workerCopy] } };
    await expect(signer.finalizeAppNativeKernels(app, async () => ({ stdout: JSON.stringify(withCpuWorkers) })))
      .resolves.toEqual(withCpuWorkers);
    await expect(signer.finalizeAppNativeKernels(app, async () => ({ stdout: JSON.stringify({
      ...complete, basicCpuWorkers: { available: true, copies: [workerCopy, visionCopy] }
    }) }))).rejects.toThrow("both sources");
  });

  it("reports the exact known integrity reason without emitting raw errors paths keys or arbitrary fields", () => {
    const result = health.packagedWorkerHealthDiagnostic({ ready: false, worker: "python", protocolVersion: 1,
      operatingSystem: process.platform, loadedBrains: 0, engineVersion: "2", pythonVersion: "3", torchVersion: "2", platform: "native",
      capabilities: { nativePackedKernels: { cpu: false, error: "Native packed kernel integrity verification failed" } },
      apiKey: "do-not-output" }, process.platform);
    expect(result).toMatchObject({ ready: false, nativePackedCpu: false, loadedBrains: 0, nativeKernelFailure: "native-library-integrity-mismatch" });
    const hidden = health.packagedWorkerHealthDiagnostic({ ready: false, worker: "private-user-path", loadedBrains: "private-secret",
      capabilities: { nativePackedKernels: { error: "/private/user/credential=do-not-output" } } }, process.platform);
    expect(JSON.stringify([result, hidden])).not.toMatch(/do-not-output|private-user-path|private-secret|credential=/u);
    expect(JSON.stringify(hidden).length).toBeLessThan(1024);
  });

  it("keeps full hash and compiled payload checks across unsigned and signed package paths", () => {
    const pkg = JSON.parse(readFileSync(resolve("package.json"), "utf8")) as { build: { mac: { sign: string }; afterPack: string } };
    expect(pkg.build.mac.sign).toBe("./scripts/mac-native-kernel-sign.cjs");
    const afterPack = readFileSync(resolve(pkg.build.afterPack), "utf8");
    expect(afterPack).toContain("const platform = context.electronPlatformName");
    expect(afterPack).toMatch(/if \(platform === "darwin"\) \{[\s\S]*?await finalizeAppNativeKernels\(directory\)/u);
    expect(afterPack).toContain("writeWindowsPortableRuntimeReceipt");
    const source = readFileSync(resolve("scripts/mac-native-kernel-sign.cjs"), "utf8");
    expect(source).toContain('await import("@electron/osx-sign")');
    expect(source).toContain("{ retries: 3, interval: 5000, backoff: 5000 }");
    expect(source).not.toContain("signIgnore");
    const smoke = readFileSync(resolve("scripts/checks/smoke-engine.mjs"), "utf8");
    expect(smoke).toContain("healthOnly && health?.loadedBrains !== 0");
    expect(smoke).toContain("packagedWorkerHealthDiagnostic(health, process.platform)");
  });
});
