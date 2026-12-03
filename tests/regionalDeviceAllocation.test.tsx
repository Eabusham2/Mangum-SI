import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { DeviceAllocationCards } from "../src/renderer/src/DeviceAllocationSelector";
import type { DeviceResourceSettings, DeviceResourceTopology } from "../src/shared/deviceResources";
import { devicePlanFixture, deviceTopologyFixture } from "./fixtures/deviceResourceTopology";
import { demandAllocationIncrease } from "../src/main/demandAllocation";

describe("regional allocation card access", () => {
  it("allows verified CUDA storage separately while preserving explicit packed compute route acknowledgement", () => {
    const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1, measuredAt: "2026-10-15T00:00:00Z", platform: "fixture", architecture: "fixture",
      devices: [{ id: "cuda:fixture", label: "Fixture CUDA", kind: "gpu", backend: "cuda", executionDevice: "cuda:0", memoryGroupId: "gpu:fixture",
        totalBytes: 8 * 1024 ** 3, availableBytes: 7 * 1024 ** 3, allocatedBytes: 0, reservedBytes: 0, unifiedMemory: false,
        nativeComputeSupported: false, unavailableReason: "Native CUDA packed kernel unavailable" }], links: [], measurementRequested: false, neuralModelConstructed: false, warnings: [] };
    const settings: DeviceResourceSettings = { version: 1, allocations: [{ deviceId: "cuda:fixture", enabled: true, mode: "manual", percent: 70, autoIncrease: false }],
      storageDirectories: [], allowStorageSpill: true, autoIncreaseStorage: false };
    const render = () => renderToStaticMarkup(<DeviceAllocationCards topology={topology} settings={settings} ramMode="auto" ramPercent={0} onChange={() => undefined} />);
    const storageOnly = render();
    expect(storageOnly).not.toContain('aria-label="Fixture CUDA allocation policy" disabled=""');
    expect(storageOnly).toContain("Enabling storage does not authorize a compute fallback route");
    settings.regionalExecution = { version: 1, enabled: true, mode: "manual", routes: [{ regionId: "blocks.0", deviceId: "cuda:fixture",
      executionMode: "packed-cpu-tile-fallback", acknowledgePackedCpuFallback: true }] };
    const acknowledged = render();
    expect(acknowledged).not.toContain('aria-label="Fixture CUDA allocation policy" disabled=""');
    expect(acknowledged).toContain("Native CUDA packed kernel unavailable");
    expect(acknowledged).toContain("does not provide a native CUDA kernel or a measured speedup");
    settings.regionalExecution.enabled = false;
    expect(render()).not.toContain('aria-label="Fixture CUDA allocation policy" disabled=""');
    expect(topology.devices[0]!.nativeComputeSupported).toBe(false);
  });
});

describe("existing allocation-card demand details", () => {
  it("distinguishes effective usage ceiling from the opt-in maximum and starting choice", () => {
    const plan = devicePlanFixture();
    const increased = demandAllocationIncrease({ currentCeilingBytes: 1024 ** 3, capacityBytes: 4 * 1024 ** 3,
      authorizedMaximumBytes: 4 * 1024 ** 3, requiredBytes: Math.floor(1.8 * 1024 ** 3) - 1,
      enabled: true, autoIncrease: true });
    plan.budgets.push({ ...plan.budgets[0]!, deviceId: "ram:system", memoryGroupId: "ram:system", kind: "ram",
      ceilingBytes: increased.ceilingBytes, baselineCeilingBytes: increased.baselineCeilingBytes,
      authorizedMaximumBytes: increased.authorizedMaximumBytes, effectivePercent: increased.effectivePercent,
      demandAutoIncrease: increased });
    const markup = renderToStaticMarkup(<DeviceAllocationCards topology={deviceTopologyFixture()}
      ramMode="manual" ramPercent={30} plan={plan} onChange={() => undefined} />);
    expect(markup).toContain("Starting ceiling");
    expect(markup).toContain("Effective allocation after demand increase");
    expect(markup).toContain("Automatic increase maximum");
    expect(markup).toContain("50% of safe capacity");
  });
  it("does not invent automatic growth or a maximum without Main observations", () => {
    const markup = renderToStaticMarkup(<DeviceAllocationCards topology={deviceTopologyFixture()}
      ramMode="manual" ramPercent={30} plan={devicePlanFixture()} onChange={() => undefined} />);
    expect(markup).not.toContain("Effective allocation after demand increase");
    expect(markup).not.toContain("Automatic increase maximum");
  });
});
