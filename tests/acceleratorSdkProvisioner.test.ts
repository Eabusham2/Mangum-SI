import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AcceleratorSdkProvisioner, acceleratorSdkBackend, acceleratorWorkerEnvironment,
  automaticAcceleratorSdkBackend, detectedAcceleratorSdkBackend, detectedAcceleratorSdkBackends, safePythonArchiveEntry,
  type PreparedAcceleratorSdk, type SdkCommandRunner } from "../src/main/acceleratorSdkProvisioner";

const engineRoot = resolve("engine");
const temporaryRoots: string[] = [];
async function fixtureRoot(): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), "omni-sdk-test-"));
  temporaryRoots.push(root);
  return root;
}
afterEach(async () => { await Promise.all(temporaryRoots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
const checked = (backend: string) => JSON.stringify({ backend, role: "engine-worker", dependencyImportsChecked: true });

describe("isolated public accelerator dependency setup", () => {
  it("keeps explicit CPU fallback settings but defaults native NPU launches to no CPU fallback", () => {
    expect(acceleratorWorkerEnvironment({ TEST: "preserve" })).toEqual({ TEST: "preserve", TORCH_NPU_FALLBACK_CPU_DISABLE: "1" });
    expect(acceleratorWorkerEnvironment({ TORCH_NPU_FALLBACK_CPU_DISABLE: "0" }).TORCH_NPU_FALLBACK_CPU_DISABLE).toBe("0");
  });

  it("never treats a generic accelerator, Coral device, or Groq API key as a local SDK", () => {
    expect(acceleratorSdkBackend("cuda")).toBeUndefined();
    expect(acceleratorSdkBackend("lpu")).toBeUndefined();
    expect(acceleratorSdkBackend("groq")).toBeUndefined();
    expect(detectedAcceleratorSdkBackend({ platform: "linux", environment: { GROQ_API_KEY: "fixture" }, exists: path => path === "/dev/accel0" || path === "/dev/apex_0" })).toBeUndefined();
    expect(detectedAcceleratorSdkBackend({ platform: "darwin", environment: {}, exists: () => true })).toBeUndefined();
    expect(detectedAcceleratorSdkBackend({ platform: "linux", environment: {}, exists: path => path === "/dev/davinci0" })).toBe("npu");
  });

  it("recognizes actual TorchTPU PCI IDs rather than generic device names", () => {
    expect(detectedAcceleratorSdkBackends({ platform: "linux", environment: {}, exists: () => false,
      pciDevices: [{ vendor: "0x1ae0", device: "0x006f" }] })).toEqual(["tpu"]);
    expect(detectedAcceleratorSdkBackends({ platform: "linux", environment: {}, exists: () => false,
      pciDevices: [{ vendor: "0x1ae0", device: "0x089a" }] })).toEqual([]);
  });

  it("automatically selects only an unambiguous fresh accelerator-only host", () => {
    const input = { platform: "linux" as const, environment: {}, exists: (path: string) => path === "/dev/davinci0", pciDevices: [] };
    expect(automaticAcceleratorSdkBackend(input)).toBe("npu");
    expect(automaticAcceleratorSdkBackend({ ...input, explicitPythonCommand: "/existing/cuda/python" })).toBeUndefined();
    expect(automaticAcceleratorSdkBackend({ ...input, environment: { OMNI_PYTHON: "/existing/python" } })).toBeUndefined();
    expect(automaticAcceleratorSdkBackend({ ...input, environment: { OMNI_PACKAGED_ENGINE_REQUIRED: "1" } })).toBeUndefined();
    expect(automaticAcceleratorSdkBackend({ ...input, exists: path => path === "/dev/davinci0" || path === "/dev/nvidiactl" })).toBeUndefined();
    expect(automaticAcceleratorSdkBackend({ ...input, pciDevices: [{ vendor: "0x8086", device: "0x0000", class: "0x030000" }] })).toBeUndefined();
    expect(automaticAcceleratorSdkBackend({ ...input, pciDevices: [{ vendor: "0x1ae0", device: "0x006f" }] })).toBeUndefined();
  });

  it("shares an install while independent waiters retain their own cancellation", async () => {
    const root = await fixtureRoot();
    const provisioner = new AcceleratorSdkProvisioner({ engineRoot, cacheRoot: root });
    let finish!: (result: PreparedAcceleratorSdk) => void;
    let installSignal: AbortSignal | undefined;
    const owned = vi.spyOn(provisioner as unknown as {
      prepareOwned(backend: string, signal: AbortSignal): Promise<PreparedAcceleratorSdk>;
    }, "prepareOwned").mockImplementation(async (_backend, signal) => {
      installSignal = signal;
      return new Promise<PreparedAcceleratorSdk>(resolve => { finish = resolve; });
    });
    const a = new AbortController(), b = new AbortController();
    const first = provisioner.prepare("tpu", a.signal);
    const rejected = expect(first).rejects.toThrow("only first waiter");
    const second = provisioner.prepare("tpu", b.signal);
    a.abort(new Error("only first waiter"));
    await rejected;
    expect(owned).toHaveBeenCalledOnce();
    expect(installSignal?.aborted).toBe(false);
    finish({ backend: "tpu", role: "engine-worker", pythonCommand: "/fixture/python", environment: {}, dependencyImportsChecked: true, source: "cache" });
    expect((await second).pythonCommand).toBe("/fixture/python");
  });

  it("does not download or run Linux SDKs on unsupported Mac/Windows targets", async () => {
    const run = vi.fn<SdkCommandRunner>();
    const fetch = vi.fn<typeof globalThis.fetch>();
    for (const platform of ["darwin", "win32"] as const) {
      await expect(new AcceleratorSdkProvisioner({ engineRoot, platform, architecture: "arm64", run, fetch }).prepare("npu")).rejects.toThrow("not a supported local SDK target");
    }
    expect(run).not.toHaveBeenCalled();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("reuses an already-compatible environment without installing or changing its packages", async () => {
    const root = await fixtureRoot();
    const run = vi.fn<SdkCommandRunner>(async (_command, args) => {
      if (args.includes("--probe")) return checked("tpu");
      throw new Error("Unexpected install");
    });
    const result = await new AcceleratorSdkProvisioner({ engineRoot, cacheRoot: root, platform: "linux", architecture: "x64", pythonCommands: ["/fixture/python3.11"], environment: {}, run }).prepare("tpu");
    expect(result).toMatchObject({ source: "existing", role: "engine-worker", pythonCommand: "/fixture/python3.11", dependencyImportsChecked: true });
    expect(run).toHaveBeenCalledOnce();
    expect(await readdir(root)).toEqual([]);
    expect(result).not.toHaveProperty("nativeArithmeticQualified");
  });

  it("reuses an owner-reviewed cache without another download", async () => {
    const root = await fixtureRoot();
    const digest = createHash("sha256").update(await readFile(join(engineRoot, "accelerator-sdk-manifest.json"))).digest("hex");
    const install = join(root, `tpu-${digest.slice(0, 16)}-fixture`);
    const python = join(install, "venv/bin/python3");
    await mkdir(join(install, "venv/bin"), { recursive: true });
    await writeFile(python, "fixture, never executed");
    await writeFile(join(install, "omni-sdk-ready.json"), JSON.stringify({
      schemaVersion: 2, recipeDigest: digest, backend: "tpu", target: "linux-x64", role: "engine-worker",
      pythonRelativePath: `tpu-${digest.slice(0, 16)}-fixture/venv/bin/python3`, portable: false,
      networkInstallReview: { version: 1, approvedBeforeDownload: true }
    }));
    const run = vi.fn<SdkCommandRunner>(async (command, args) => {
      if (command === python && args.includes("--probe")) return checked("tpu");
      throw new Error("Unexpected command");
    });
    const result = await new AcceleratorSdkProvisioner({ engineRoot, cacheRoot: root, platform: "linux", architecture: "x64", environment: {}, run }).prepare("tpu");
    expect(result).toMatchObject({ source: "cache", pythonCommand: python, dependencyImportsChecked: true });
    expect(run).toHaveBeenCalledOnce();
  });

  it("rejects legacy caches and owner denial before network access", async () => {
    const root = await fixtureRoot();
    const digest = createHash("sha256").update(await readFile(join(engineRoot, "accelerator-sdk-manifest.json"))).digest("hex");
    const install = join(root, `tpu-${digest.slice(0, 16)}-legacy`);
    await mkdir(join(install, "venv/bin"), { recursive: true });
    await writeFile(join(install, "venv/bin/python3"), "legacy fixture, never executed");
    await writeFile(join(install, "omni-sdk-ready.json"), JSON.stringify({
      schemaVersion: 1, recipeDigest: digest, backend: "tpu", target: "linux-x64", role: "engine-worker",
      pythonRelativePath: `tpu-${digest.slice(0, 16)}-legacy/venv/bin/python3`, portable: false
    }));
    const run = vi.fn<SdkCommandRunner>();
    const fetch = vi.fn<typeof globalThis.fetch>();
    const reviewNetworkInstall = vi.fn(async () => false);
    await expect(new AcceleratorSdkProvisioner({ engineRoot, cacheRoot: root, platform: "linux", architecture: "x64",
      pythonCommands: [], environment: {}, run, fetch, reviewNetworkInstall }).prepare("tpu")).rejects.toThrow("did not approve");
    expect(reviewNetworkInstall).toHaveBeenCalledWith(expect.objectContaining({
      backend: "tpu", packages: ["torch==2.14.0", "torch-tpu==0.2.0", "libtpu==0.0.52"],
      packageIndexes: ["https://download.pytorch.org/whl/cpu", "https://pypi.org/simple"]
    }), expect.any(AbortSignal));
    expect(run).not.toHaveBeenCalled();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("publishes only a successful import-checked SDK receipt from a separate cache", async () => {
    const root = await fixtureRoot();
    const rawManifest = await readFile(join(engineRoot, "accelerator-sdk-manifest.json"));
    const digest = createHash("sha256").update(rawManifest).digest("hex");
    const python = join(root, `tpu-${digest.slice(0, 16)}-fixture`, "venv/bin/python3");
    const run = vi.fn<SdkCommandRunner>(async (command, args) => {
      if (args.includes("--probe")) {
        if (command === python) return checked("tpu");
        throw new Error("SDK not installed yet");
      }
      if (args.includes("-c")) return "3.11";
      if (args.includes("--prepare")) {
        await mkdir(join(root, `tpu-${digest.slice(0, 16)}-fixture`, "venv/bin"), { recursive: true });
        await writeFile(python, "fixture, never executed");
        await writeFile(join(root, `tpu-${digest.slice(0, 16)}-fixture`, "omni-sdk-ready.json"), JSON.stringify({
          schemaVersion: 2, recipeDigest: digest, backend: "tpu", target: "linux-x64", role: "engine-worker",
          pythonRelativePath: `tpu-${digest.slice(0, 16)}-fixture/venv/bin/python3`, portable: false,
          networkInstallReview: { version: 1, approvedBeforeDownload: true }
        }));
        return checked("tpu");
      }
      throw new Error("Unexpected command");
    });
    const reviewNetworkInstall = vi.fn(async () => true);
    const result = await new AcceleratorSdkProvisioner({ engineRoot, cacheRoot: root, platform: "linux", architecture: "x64", pythonCommands: ["/fixture/base-python"], environment: { PYTHONPATH: "/must/not/inject", PIP_INDEX_URL: "https://untrusted.invalid", TORCH_NPU_FALLBACK_CPU_DISABLE: "0" }, run, reviewNetworkInstall }).prepare("tpu");
    expect(result).toMatchObject({ source: "installed", pythonCommand: python });
    expect(reviewNetworkInstall).toHaveBeenCalledOnce();
    const install = run.mock.calls.find(call => call[1].includes("--prepare"));
    expect(install?.[1]).toContain("--network-install-reviewed");
    expect(install?.[2].environment.PYTHONPATH).toBeUndefined();
    expect(install?.[2].environment.PIP_INDEX_URL).toBeUndefined();
    expect(install?.[2].environment.TORCH_NPU_FALLBACK_CPU_DISABLE).toBe("0");
    expect(install?.[1]).not.toContain("--system-site-packages");
  });

  it("rejects receipts that point to a Python outside their owned environment", async () => {
    const root = await fixtureRoot();
    const digest = createHash("sha256").update(await readFile(join(engineRoot, "accelerator-sdk-manifest.json"))).digest("hex");
    const install = join(root, `tpu-${digest.slice(0, 16)}-fixture`);
    await mkdir(install);
    await symlink(process.execPath, join(install, "python"));
    await writeFile(join(install, "omni-sdk-ready.json"), JSON.stringify({ schemaVersion: 2, recipeDigest: digest, backend: "tpu", target: "linux-x64", role: "engine-worker",
      pythonRelativePath: `tpu-${digest.slice(0, 16)}-fixture/python`, networkInstallReview: { version: 1, approvedBeforeDownload: true } }));
    const run = vi.fn<SdkCommandRunner>(async () => { throw new Error("Fixture ends before setup"); });
    const fetch = vi.fn<typeof globalThis.fetch>(async () => { throw new Error("Fixture no network"); });
    await expect(new AcceleratorSdkProvisioner({ engineRoot, cacheRoot: root, platform: "linux", architecture: "x64", pythonCommands: [], environment: {}, run, fetch,
      reviewNetworkInstall: async () => true, readDisk: async () => ({ diskTotalBytes: 1e12, diskFreeBytes: 1e12 }) }).prepare("tpu")).rejects.toThrow("Fixture no network");
    expect(run.mock.calls.some(call => call[0] === join(install, "python"))).toBe(false);
  });

  it("checks a downloaded standalone archive's exact size and SHA-256", async () => {
    const root = await fixtureRoot();
    const body = Buffer.from("public artifact fixture");
    const provisioner = new AcceleratorSdkProvisioner({ engineRoot, cacheRoot: root, fetch: vi.fn(async () => new Response(body)) as typeof globalThis.fetch });
    const download = provisioner as unknown as { downloadPython(artifact: object, path: string): Promise<void> };
    const artifact = { url: "https://github.com/astral-sh/python-build-standalone/releases/download/fixture/python.tar.gz", sizeBytes: body.length, sha256: createHash("sha256").update(body).digest("hex") };
    await download.downloadPython(artifact, join(root, "good.tar.gz"));
    expect(await readFile(join(root, "good.tar.gz"))).toEqual(body);
    await expect(download.downloadPython({ ...artifact, sha256: "0".repeat(64) }, join(root, "bad.tar.gz"))).rejects.toThrow("SHA-256");
  });

  it("refuses a redirect off the reviewed upstream release hosts", async () => {
    const root = await fixtureRoot();
    const fetch = vi.fn<typeof globalThis.fetch>(async () => new Response(null, { status: 302, headers: { location: "https://untrusted.invalid/python.tar.gz" } }));
    const provisioner = new AcceleratorSdkProvisioner({ engineRoot, cacheRoot: root, fetch });
    await expect((provisioner as unknown as { downloadPython(artifact: object, path: string): Promise<void> }).downloadPython({ url: "https://github.com/astral-sh/python-build-standalone/releases/download/fixture/python.tar.gz" }, join(root, "python.tar.gz"))).rejects.toThrow("official release hosts");
    expect(fetch).toHaveBeenCalledOnce();
  });

  it("rejects archive traversal and refuses automatic redistribution of libtpu", async () => {
    for (const path of ["../python", "/python/bin/python3", "python/../../outside", "python/bin\\outside"]) expect(safePythonArchiveEntry(path)).toBe(false);
    expect(safePythonArchiveEntry("python/bin/python3.11")).toBe(true);
    await expect(new AcceleratorSdkProvisioner({ engineRoot, platform: "linux", architecture: "x64" }).preparePortableBundle("tpu", "/fixture/unused")).rejects.toThrow("vendor-licensed libtpu");
  });

  it("does not turn cancelled setup into readiness", async () => {
    const controller = new AbortController();
    controller.abort(new Error("Fixture cancelled"));
    const run = vi.fn<SdkCommandRunner>();
    await expect(new AcceleratorSdkProvisioner({ engineRoot, run }).prepare("npu", controller.signal)).rejects.toThrow("Fixture cancelled");
    expect(run).not.toHaveBeenCalled();
  });

  it("packages the NPU/TPU recipe and setup helper with existing engine resources", async () => {
    const packageConfig = JSON.parse(await readFile(resolve("package.json"), "utf8")) as {
      build: { extraResources: Array<{ from: string; to: string; filter?: string[] }> };
    };
    const engineResource = packageConfig.build.extraResources.find(entry => entry.from === "engine" && entry.to === "engine");
    expect(engineResource?.filter).toContain("**/*");
    for (const name of ["accelerator-sdk-manifest.json", "setup_accelerator_sdk.py"]) {
      expect((await readFile(join(engineRoot, name))).byteLength).toBeGreaterThan(0);
      expect(engineResource?.filter?.some(pattern => pattern.startsWith("!") && pattern.includes(name))).toBe(false);
    }
  });
});
