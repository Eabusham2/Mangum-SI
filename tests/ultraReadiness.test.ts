/** Source/configuration gates only; no native engine, brain or release build. */
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { ResourcePlanner } from "../src/main/resourcePlanner";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { requireWorkingMemoryPlanRequest } from "../src/main/resourcePlanRequest";
import { requireUltraWorkstationReady, ULTRA_WORKSTATION_READINESS, ultraWorkstationPublicReady } from "../src/shared/ultraReadiness";
import type { UltraNativeArchitectureDescriptor } from "../src/main/ultraNativeArchitecture";

describe("source-owned normal Ultra availability, separate from verification", () => {
  it("reads the same enabled but unverified source in Node and Torch-free Python", () => {
    const source = JSON.parse(readFileSync("engine/omni_core/ultra_workstation_readiness.json", "utf8"));
    expect(ULTRA_WORKSTATION_READINESS).toEqual(source);
    expect(Object.isFrozen(ULTRA_WORKSTATION_READINESS)).toBe(true);
    expect(ultraWorkstationPublicReady()).toBe(true);
    expect(() => requireUltraWorkstationReady()).not.toThrow();
    expect(source).toMatchObject({ acceptedMechanisms: 0, crossCuttingAccepted: false, acceptedSourceSha256: null });
    const script = ["import json,sys,types", "p=types.ModuleType('ultra_node_readiness');p.__path__=['engine/omni_core'];sys.modules[p.__name__]=p",
      "from ultra_node_readiness.ultra_readiness import ultra_workstation_readiness,ultra_workstation_public_ready",
      "assert ultra_workstation_public_ready()", "assert 'torch' not in sys.modules", "print(json.dumps(dict(ultra_workstation_readiness())))"].join(";");
    const result = spawnSync(process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3"), ["-c", script], { encoding: "utf8", timeout: 10000 });
    expect(result.error).toBeUndefined(); expect(result.status, result.stderr).toBe(0);
    expect(JSON.parse(result.stdout)).toEqual(source);
  });

  it("reaches resource discovery normally without bypassing its actual refusal", async () => {
    const readResources = vi.fn(async () => { throw new Error("actual resource discovery is required"); }), benchmark = vi.fn(), deviceTopology = vi.fn();
    const planner = new ResourcePlanner("/inert-closed-ultra-gate", { readResources, benchmark, deviceTopology });
    const nativeArchitecture = JSON.parse(readFileSync("tests/fixtures/ultra/native-architecture-v3.json", "utf8"))[0] as UltraNativeArchitectureDescriptor;
    await expect(planner.plan({ mode: "auto", hardwareTier: "ultra-workstation" })).rejects.toThrow("actual resource discovery is required");
    await expect(planner.plan({ mode: "auto" }, { hardwareTier: "ultra-workstation" })).rejects.toThrow("actual resource discovery is required");
    await expect(planner.plan({ mode: "auto" }, { config: { ...DEFAULT_CONFIG, nativeArchitecture } })).rejects.toThrow("actual resource discovery is required");
    expect(readResources).toHaveBeenCalledTimes(3); expect(benchmark).not.toHaveBeenCalled(); expect(deviceTopology).not.toHaveBeenCalled();
    expect(requireWorkingMemoryPlanRequest({ mode: "auto", hardwareTier: "ultra-workstation", ready: true })).not.toHaveProperty("ready");
  });

  it("keeps the existing-style explicit architecture choices without automatic Ultra selection", () => {
    const source = readFileSync("src/renderer/src/App.tsx", "utf8");
    expect(source).toContain("<BrainArchitectureSelector");
    const selector = readFileSync("src/renderer/src/BrainArchitectureSelector.tsx", "utf8");
    expect(selector).toContain('["basic", "standard", "ultra"]');
    expect(selector).toContain("working-memory-planner__choices");
    expect(readFileSync("src/main/ipc.ts", "utf8")).not.toContain('recommendedTier = "ultra-workstation"');
    expect(readFileSync("scripts/build-engine-posix.sh", "utf8")).toContain("ultra_workstation_readiness.json");
    expect(readFileSync("scripts/build-engine.ps1", "utf8")).toContain("ultra_workstation_readiness.json");
  });
});
