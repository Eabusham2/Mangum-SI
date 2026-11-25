import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { requireWorkingMemoryPlanRequest } from "../src/main/resourcePlanRequest";
import { GIB, MIB, ResourcePlanner } from "../src/main/resourcePlanner";
import { builderArchitectureRequest, builderResourcePlanRequestKey, currentBuilderResourcePlan } from "../src/renderer/src/builderArchitecture";

it("preserves each selected architecture through the real preview boundary and scalar planner into its matching UI plan", async () => {
  // Real planning/validation functions over scalar hardware DATA. No filesystem
  // probe, Brain/Source/model construction, training or saved state is involved.
  const planner = new ResourcePlanner("/unused-in-injected-planner-check", {
    readResources: async () => ({ totalMemoryBytes: 16 * GIB, availableMemoryBytes: 14 * GIB,
      diskTotalBytes: 256 * GIB, diskFreeBytes: 24 * GIB }),
    benchmark: async () => ({ measuredAt: "2026-11-07T00:00:00.000Z", sampleBytes: 4 * MIB,
      memoryBytesPerSecond: 12 * GIB, storageBytesPerSecond: 300 * MIB, cacheHit: true })
  });
  for (const architectureChoice of ["basic", "standard", "ultra"] as const) {
    const original = { ...builderArchitectureRequest(architectureChoice, "auto", "gpu"), mode: "auto" as const,
      acceleratorAvailable: true, systemRamMode: "manual" as const, systemRamSharePercent: 85,
      storagePoolMode: "auto" as const, trainingSourceBytes: 0 };
    const request = requireWorkingMemoryPlanRequest(original);
    expect(request.architectureChoice).toBe(architectureChoice);
    const plan = await planner.plan(request);
    expect(plan.nativeArchitecture?.formatVersion).toBe({ basic: 6, standard: 5, ultra: 3 }[architectureChoice]);
    const requestKey = builderResourcePlanRequestKey(original);
    const presentation = currentBuilderResourcePlan(architectureChoice, requestKey, { requestKey, plan, pending: false, error: "" });
    expect(presentation.plan).toBe(plan); expect(presentation.pending).toBe(false); expect(presentation.error).toBe("");
    const other = architectureChoice === "standard" ? "basic" : "standard";
    const mismatched = currentBuilderResourcePlan(other, requestKey, { requestKey, plan, pending: false, error: "" });
    expect(mismatched.plan).toBeNull(); expect(mismatched.pending).toBe(false); expect(mismatched.error).toContain("does not match");
  }
});

it("rejects coerced or unknown architectures while preserving untagged legacy requests and the new Ultra default", () => {
  for (const architectureChoice of ["unknown", "ULTRA", ["basic"], null, {}, 1]) {
    expect(() => requireWorkingMemoryPlanRequest({ mode: "auto", architectureChoice })).toThrow("Invalid working-memory");
  }
  expect(requireWorkingMemoryPlanRequest({ mode: "auto" }).architectureChoice).toBeUndefined();
  const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
  expect(source).toMatch(/const \[extras, setExtras\] = useState<BuilderExtras>\(\{\s*architectureChoice: "ultra"/);
});
