import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { BrainArchitectureSelector } from "../src/renderer/src/BrainArchitectureSelector";
import { builderArchitectureRequest, builderPlanMatchesArchitecture, builderResourcePlanRequestKey,
  currentBuilderResourcePlan, displayedBuilderDeviceSettings, type BuilderResourcePlanResult } from "../src/renderer/src/builderArchitecture";
import type { ArchitectureChoice, WorkingMemoryPlanRequest, WorkingMemoryResourcePlan } from "../src/shared/types";

describe("existing builder architecture selection", () => {
  it("does not display unreviewed primary overflow as selected on a new Mini", () => {
    const chosen = { version: 1, allocations: [], storageDirectories: [], allowStorageSpill: true, autoIncreaseStorage: false } as const;
    expect(displayedBuilderDeviceSettings("mini", undefined)).toMatchObject({ allowStorageSpill: false });
    expect(displayedBuilderDeviceSettings("mini", { ...chosen, allocations: [], storageDirectories: [] })).toMatchObject({ allowStorageSpill: true });
    expect(displayedBuilderDeviceSettings("basic", undefined)).toBeUndefined();
  });
  it("blocks immediate submission after resource edits before debounce and rejects late old results", () => {
    const request: WorkingMemoryPlanRequest = {
      architectureChoice: "basic", hardwareTier: "personal", mode: "manual", requestedContextTokens: "2048",
      acceleratorAvailable: false, trainingSourceBytes: 0, spillPoolSelectionId: "selected-pool",
      systemRamMode: "manual", systemRamSharePercent: 65, storagePoolMode: "manual", storagePoolBytes: "21474836480",
      deviceResources: { version: 1, allocations: [{ deviceId: "ram:system", enabled: true,
        mode: "auto", percent: 75, autoIncrease: false }], allowStorageSpill: false,
        autoIncreaseStorage: false, storageDirectories: [] }
    };
    const original = JSON.stringify(request);
    // Deliberately incomplete local display DATA, not a descriptor/admission,
    // saved source, neural model, or capacity/fit fixture.
    const plan = { allowed: true, nativeArchitecture: { formatVersion: 6 }, selectedItems: 8,
      context: { selectedTokens: 2048 } } as unknown as WorkingMemoryResourcePlan;
    const oldResult: BuilderResourcePlanResult = { requestKey: builderResourcePlanRequestKey(request),
      plan, pending: false, error: "" };
    expect(currentBuilderResourcePlan("basic", oldResult.requestKey, oldResult).plan).toBe(plan);

    const edited = { ...request, requestedContextTokens: "4096" };
    const key = builderResourcePlanRequestKey(edited);
    // No effect or timer has run. This is the same render-time view used by
    // Builder's Next/Create guard and submit's configuration source.
    expect(currentBuilderResourcePlan("basic", key, oldResult)).toEqual({ plan: null, pending: true, error: "" });
    const lateOldResult = { ...oldResult };
    expect(currentBuilderResourcePlan("basic", key, lateOldResult).plan).toBeNull();
    const pending: BuilderResourcePlanResult = { requestKey: key, plan: null, pending: true, error: "" };
    expect(currentBuilderResourcePlan("basic", key, pending).pending).toBe(true);
    const updated = { ...plan, context: { ...plan.context, selectedTokens: 4096 } };
    const current = currentBuilderResourcePlan("basic", key, { requestKey: key, plan: updated, pending: false, error: "" });
    expect(current.plan).toBe(updated);
    expect(current.pending).toBe(false);

    const changes: WorkingMemoryPlanRequest[] = [
      edited, { ...request, architectureChoice: "standard" }, { ...request, hardwareTier: "gpu" },
      { ...request, mode: "extended" }, { ...request, acceleratorAvailable: true },
      { ...request, trainingSourceBytes: 1024 }, { ...request, spillPoolSelectionId: "other-pool" },
      { ...request, systemRamMode: "auto" }, { ...request, systemRamSharePercent: 70 },
      { ...request, storagePoolMode: "auto" }, { ...request, storagePoolBytes: "32212254720" },
      { ...request, deviceResources: { ...request.deviceResources!, allowStorageSpill: true } }
    ];
    for (const changed of changes) {
      const view = currentBuilderResourcePlan(changed.architectureChoice!, builderResourcePlanRequestKey(changed), oldResult);
      expect(view.plan).toBeNull();
      expect(view.pending).toBe(true);
    }
    expect(JSON.stringify(request)).toBe(original);
  });

  it("keeps Auto within the chosen architecture and preserves manual hardware sizing", () => {
    for (const architectureChoice of ["mini", "basic", "standard", "ultra"] as const) {
      for (const tier of ["micro", "personal", "gpu", "workstation"] as const) {
        const expected = { architectureChoice, hardwareTier: architectureChoice === "ultra" ? "ultra-workstation" : tier };
        expect(builderArchitectureRequest(architectureChoice, "auto", tier)).toEqual(expected);
        expect(builderArchitectureRequest(architectureChoice, tier)).toEqual(expected);
      }
    }
    expect(builderArchitectureRequest("basic", "auto")).toEqual({ architectureChoice: "basic", hardwareTier: undefined });
    expect(() => builderArchitectureRequest("standard", "auto", "ultra-workstation")).toThrow("cannot switch");
    expect(() => builderArchitectureRequest("basic", "auto", "ultra-workstation")).toThrow("cannot switch");
  });

  it("rejects stale, legacy and connected plan tags for a fresh selected architecture", () => {
    // Tags only: no complete descriptor, neural state or constructor fixture.
    for (const choice of ["mini", "basic", "standard", "ultra"] as const) {
      for (const version of [undefined, 1, 2, 3, 4, 5, 6, 7, 8, 9]) {
        expect(builderPlanMatchesArchitecture(choice, version)).toBe(version === { mini: 8, basic: 6, standard: 5, ultra: 3 }[choice]);
      }
    }
  });

  it("uses the existing button styles with Mini immediately before Basic", () => {
    for (const choice of ["mini", "basic", "standard", "ultra"] as const) {
      const markup = renderToStaticMarkup(<BrainArchitectureSelector value={choice} onChange={() => {
        throw new Error("Static rendering must not dispatch or create a brain");
      }} />);
      expect(markup).toContain('class="working-memory-planner__choices"');
      expect(markup.match(/<button /g)).toHaveLength(4);
      expect([...markup.matchAll(/<strong>([^<]+)<\/strong>/g)].map(match => match[1]))
        .toEqual(["Mini", "Basic", "Standard", "Ultra"]);
      expect(markup.match(/aria-pressed="true"/g)).toHaveLength(1);
      expect(markup).toContain("Auto configures resources within this choice.");
      expect(markup).not.toContain("Automatic</strong>");
      const busy = renderToStaticMarkup(<BrainArchitectureSelector value={choice} disabled onChange={() => undefined} />);
      expect(busy.match(/<button[^>]* disabled=""/g)).toHaveLength(4);
    }
  });

  it("offers exactly three discrete BPW stops for selected Mini", () => {
    const markup = (value: ArchitectureChoice = "mini", miniBpw?: "0.55", disabled = false) =>
      renderToStaticMarkup(<BrainArchitectureSelector value={value} miniBpw={miniBpw} disabled={disabled}
        onChange={() => undefined} onMiniBpwChange={() => undefined} />);
    const mini = markup();
    expect(mini.match(/<input\b[^>]*type="range"[^>]*>/)?.[0] ?? "").toMatch(/min="0" max="2" step="1"/);
    expect(mini.match(/<input\b[^>]*type="range"[^>]*>/)?.[0]).toContain('aria-valuetext="0.30 BPW"');
    expect(mini).toContain("0.10 BPW");
    expect(mini).toContain("0.55 BPW");
    const high = markup("mini", "0.55", true);
    expect(high.match(/<input\b[^>]*type="range"[^>]*>/)?.[0]).toContain('aria-valuetext="0.55 BPW"');
    expect(high.match(/<input\b[^>]*type="range"[^>]*>/)?.[0]).toContain('disabled=""');
    const standard = markup("standard");
    const miniButtonParent = /<div class="brain-architecture-selector__mini"><button[^>]* aria-label="Mini"/;
    expect(mini).toMatch(miniButtonParent);
    expect(standard).toMatch(miniButtonParent);
    expect(standard).not.toContain('type="range"');
  });

  it("invalidates a Mini resource plan when BPW changes without affecting Basic requests", () => {
    const request = { ...builderArchitectureRequest("mini", "personal", undefined, "0.30"), mode: "auto" } as const;
    const high = { ...builderArchitectureRequest("mini", "personal", undefined, "0.55"), mode: "auto" } as const;
    const prior = { requestKey: builderResourcePlanRequestKey(request), pending: false, error: "",
      plan: { nativeArchitecture: { formatVersion: 8 } } as WorkingMemoryResourcePlan };
    expect(currentBuilderResourcePlan("mini", prior.requestKey, prior).plan).toBe(prior.plan);
    expect(high).toMatchObject({ miniBpw: "0.55" });
    expect(currentBuilderResourcePlan("mini", builderResourcePlanRequestKey(high), prior)).toEqual({
      plan: null, pending: true, error: ""
    });
    expect(builderArchitectureRequest("basic", "personal", undefined, "0.55")).not.toHaveProperty("miniBpw");
  });
});
