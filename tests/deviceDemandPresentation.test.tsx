import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { DeviceAllocationCards } from "../src/renderer/src/DeviceAllocationSelector";
import { devicePlanFixture, deviceTopologyFixture } from "./fixtures/deviceResourceTopology";
import { demandAllocationIncrease } from "../src/main/demandAllocation";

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
