/** No processes, brains, devices, models or provider requests are started. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EngineSupervisor, type EngineSupervisorOptions } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import type { AcceleratorSdkBackend, PreparedAcceleratorSdk } from "../src/main/acceleratorSdkProvisioner";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

type InertLaunch = {
  spawnCandidate(candidate: { command: string; prefix: string[] }, worker: string | undefined, direct: boolean): Promise<void>;
  sdkEnvironment: NodeJS.ProcessEnv;
  starting?: Promise<boolean>;
};
const ready = (backend: AcceleratorSdkBackend): PreparedAcceleratorSdk => ({
  backend, role: "engine-worker", pythonCommand: `/fixture/${backend}/bin/python3`,
  environment: { OMNI_ACCELERATOR_SDK_BACKEND: backend }, dependencyImportsChecked: true, source: "cache"
});
function inert(options: Partial<EngineSupervisorOptions> = {}) {
  const engine = new EngineSupervisor({ appPath: process.cwd(), pythonCommand: "/fixture/normal-python", ...options });
  const launch = vi.spyOn(engine as unknown as InertLaunch, "spawnCandidate").mockResolvedValue(undefined);
  return { engine, launch };
}
beforeEach(() => {
  vi.stubEnv("OMNI_ACCELERATOR_SDK_BACKEND", "");
  vi.stubEnv("OMNI_PACKAGED_ENGINE_REQUIRED", "");
});
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllEnvs(); });

describe("explicit unloaded accelerator SDK launch", () => {
  it("keeps the normal worker unchanged without an explicit backend choice", async () => {
    const prepare = vi.fn(async () => ready("npu"));
    const { engine, launch } = inert({ prepareAcceleratorSdk: prepare });
    expect(await engine.start()).toBe(true);
    expect(prepare).not.toHaveBeenCalled();
    expect(launch).toHaveBeenCalledWith({ command: "/fixture/normal-python", prefix: [] }, expect.stringMatching(/engine\/worker\.py$/), false);
  });

  it.each(["rocm", "xpu", "lpu", "graphnpu"])("uses configured %s Python before the bundled CPU worker, outside packaged verification", async backend => {
    vi.stubEnv("OMNI_TORCH_ACCELERATOR_BACKEND", backend);
    const resourcesPath = mkdtempSync(join(tmpdir(), "omni-runtime-candidate-"));
    try {
      const root = join(resourcesPath, "engine-runtime");
      const executable = join(root, process.platform === "win32" ? "omni-engine.exe" : "omni-engine");
      mkdirSync(root);
      writeFileSync(executable, "inert runtime fixture");
      const { engine, launch } = inert({ resourcesPath });
      expect(await engine.start()).toBe(true);
      expect(launch.mock.calls[0]).toEqual([{ command: "/fixture/normal-python", prefix: [] }, expect.stringMatching(/engine[\\/]worker\.py$/), false]);

      vi.stubEnv("OMNI_PACKAGED_ENGINE_REQUIRED", "1");
      const check = inert({ resourcesPath });
      expect(await check.engine.start()).toBe(true);
      expect(check.launch.mock.calls[0]?.[0]).toEqual({ command: executable, prefix: [] });
      expect(check.launch.mock.calls[0]?.[2]).toBe(true);
    } finally {
      rmSync(resourcesPath, { recursive: true, force: true });
    }
  });

  it("launches exactly the selected dependency-qualified NPU worker with the same engine source", async () => {
    const prepare = vi.fn(async () => ready("npu"));
    const { engine, launch } = inert({ acceleratorSdkBackend: "npu", prepareAcceleratorSdk: prepare });
    expect(await engine.start()).toBe(true);
    expect(prepare).toHaveBeenCalledWith("npu", expect.any(AbortSignal), expect.any(Function));
    expect(launch).toHaveBeenCalledOnce();
    expect(launch.mock.calls[0]).toEqual([{ command: "/fixture/npu/bin/python3", prefix: [] }, expect.stringMatching(/engine\/worker\.py$/), false]);
  });

  it("never silently falls back to the normal/CPU worker when an explicitly selected SDK fails", async () => {
    const { engine, launch } = inert({ acceleratorSdkBackend: "tpu", prepareAcceleratorSdk: async () => { throw new Error("Fixture unsupported TPU dependency"); } });
    const diagnostic = vi.fn();
    engine.on("diagnostic", diagnostic);
    expect(await engine.start()).toBe(false);
    expect(launch).not.toHaveBeenCalled();
    expect(diagnostic).toHaveBeenCalledWith(expect.stringContaining("unsupported TPU dependency"));
  });

  it("does not let a source SDK launch masquerade as packaged-worker verification", async () => {
    vi.stubEnv("OMNI_PACKAGED_ENGINE_REQUIRED", "1");
    const { engine, launch } = inert({ acceleratorSdkBackend: "npu", prepareAcceleratorSdk: async () => ready("npu") });
    expect(await engine.start()).toBe(false);
    expect(launch).not.toHaveBeenCalled();
  });

  it("cancels setup on shutdown and never launches a late worker", async () => {
    const prepare = vi.fn(async (_backend, signal: AbortSignal) => new Promise<PreparedAcceleratorSdk>((_resolve, reject) => {
      signal.addEventListener("abort", () => reject(new Error("Fixture setup cancelled")), { once: true });
    }));
    const { engine, launch } = inert({ acceleratorSdkBackend: "tpu", prepareAcceleratorSdk: prepare });
    const starting = engine.start();
    await vi.waitFor(() => expect(prepare).toHaveBeenCalledOnce());
    await engine.stop();
    expect(await starting).toBe(false);
    expect(launch).not.toHaveBeenCalled();
  });

  it("rejects cross-brain choices or changes while that brain is starting", async () => {
    const { engine } = inert({ memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: "brain-a" });
    expect(() => engine.configureUnloadedAcceleratorSdk("brain-b", "npu")).toThrow("different brain");
    (engine as unknown as InertLaunch).starting = Promise.resolve(true);
    expect(() => engine.configureUnloadedAcceleratorSdk("brain-a", "npu")).toThrow("Unload");
  });

  it("keeps SDK selection per brain without starting or modifying sibling workers", async () => {
    const settings = new Map<string, EngineSupervisorOptions>();
    const children = new Map<string, EngineSupervisor>();
    const pool = new EngineSupervisorPool({ appPath: "/inert/no-worker" }, { createSupervisor: (id, options) => {
      settings.set(id, options); const child = new EngineSupervisor(options); children.set(id, child); return child;
    } });
    pool.configureUnloadedAcceleratorSdk("brain-a", "npu");
    pool.configureUnloadedAcceleratorSdk("brain-b", "tpu");
    expect(pool.ownedBrainIds()).toEqual([]);
    pool.prepareBrainOwner("brain-a"); pool.prepareBrainOwner("brain-b");
    expect(settings.get("brain-a")?.acceleratorSdkBackend).toBe("npu");
    expect(settings.get("brain-b")?.acceleratorSdkBackend).toBe("tpu");
    expect(children.get("brain-a")?.pid).toBeUndefined();
    expect(children.get("brain-b")?.pid).toBeUndefined();
    await pool.stopBrain("brain-a");
    pool.configureUnloadedAcceleratorSdk("brain-a", undefined);
    pool.prepareBrainOwner("brain-a");
    expect(settings.get("brain-a")?.acceleratorSdkBackend).toBeUndefined();
    expect(settings.get("brain-b")?.acceleratorSdkBackend).toBe("tpu");
    await pool.stop();
  });
});
