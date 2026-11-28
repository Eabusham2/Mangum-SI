import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import type { WorkingMemoryResourcePlan } from "../src/shared/types";
import type { DeviceResourceBudget } from "../src/shared/deviceResources";
import { BuilderResourceSummary } from "../src/renderer/src/BuildResourceSummaryCards";

const GB = 1_000_000_000;
const base = { sourceCount: 2, localBytes: GB, webCount: 1, webReserveBytes: GB,
  pending: false, placeholder: "Waiting for device…", formatBytes: (value: number) => `${value / GB} GB` };
function metadata(budgets: DeviceResourceBudget[] = []): WorkingMemoryResourcePlan {
  // UI-only readings; not a model, Main plan receipt or execution fixture.
  return { resources: { systemRamBudgetBytes: 8 * GB, sharedStoragePoolBytes: 20 * GB },
    diskSpace: { projectedRemainingBytes: 50 * GB, mandatoryReserveBytes: 0 },
    deviceResources: { budgets } } as unknown as WorkingMemoryResourcePlan;
}
function budget(index: number, kind: "gpu" | "storage"): DeviceResourceBudget {
  return { deviceId: `${kind}:${index}`, memoryGroupId: `${kind}:${index}`, kind, enabled: true,
    capacityBytes: 100 * GB, ceilingBytes: (index + 1) * GB, currentlyAvailableBytes: 90 * GB,
    reserveBytes: 0, selection: "manual", autoIncrease: false };
}

describe("two-card builder resource summary", () => {
  it("keeps experiences and a combined RCC card, without planned parameter or separate free-disk cards", () => {
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={metadata()} />);
    expect(html).toContain('class="builder-experiences-card"');
    expect(html).toContain('class="builder-rcc-card"');
    expect(html).toContain("2 sources");
    expect(html).toContain("RCC allocation");
    expect(html).toContain("RAM");
    expect(html).toContain("Storage pool");
    expect(html).toContain("storage left after plan");
    expect(html).not.toMatch(/Planned native core|parameters|RAM allocation|Space left after plan/);
  });

  it("renders every selected GPU and physical drive and uses compact density for many devices", () => {
    const budgets = Array.from({ length: 7 }, (_, i) => budget(i, "gpu"))
      .concat(Array.from({ length: 6 }, (_, i) => budget(i, "storage")));
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={metadata(budgets)} />);
    expect(html).toContain('class="builder-rcc-card is-dense"');
    for (let i = 1; i <= 7; i++) expect(html).toContain(`GPU ${i}`);
    for (let i = 1; i <= 6; i++) expect(html).toContain(`Drive ${i}`);
    expect((html.match(/class="builder-resource-row"/g) ?? []).length).toBe(14);
  });

  it("retains explicitly previous estimates while new budget checks are pending", () => {
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={metadata()}
      pending previousMessage="Updating estimates… Previous values remain visible." />);
    expect(html).toContain('aria-busy="true"');
    expect(html).toContain('data-estimates="previous"');
    expect(html).toContain("8 GB");
    expect(html).toContain('role="status"');
    expect(html).toContain("Previous values remain visible");
  });

  it("keeps the unknown-plan placeholder rather than claiming zero resources", () => {
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={null} />);
    expect(html).toContain("Waiting for device");
    expect(html).not.toContain("0 GB");
  });

  it("shows Mini reference, encoded and training-master bytes separately", () => {
    const plan = { ...metadata(), nativeArchitecture: { formatVersion: 8, sizing: {
      referenceBudgetBytes: 3, artifactPayloadBytes: 5, logicalWeightCount: 80, trainingMasterBytes: 32
    } } } as unknown as WorkingMemoryResourcePlan;
    const html = renderToStaticMarkup(<BuilderResourceSummary {...base} plan={plan} formatBytes={value => `${value} bytes`} />);
    expect(html).toContain("0.30 BPW reference budget · 3 bytes");
    expect(html).toContain("Encoded weight payload · 5 bytes (0.50 BPW)");
    expect(html).toContain("FP32 training masters · 32 bytes");
    expect(html).toContain("exceeds the reference budget");
  });

  it("uses equal expanding cards, responsive device rows and readable text instead of clipping lists", () => {
    const css = readFileSync(resolve("src/renderer/src/styles.css"), "utf8");
    expect(css).toMatch(/\.memory-storage-inputs\s*\{[^}]*repeat\(2, minmax\(0, 1fr\)\)[^}]*width: 100%/);
    expect(css).toMatch(/\.builder-resource-row\s*\{[^}]*flex-wrap: wrap/);
    expect(css).toMatch(/\.builder-resource-row dt\s*\{[^}]*overflow-wrap: anywhere/);
    expect(css).toContain("font-size: clamp(13px, 3cqw, 16px)");
    expect(css).toMatch(/@media \(max-width: 640px\)\s*\{\s*\.memory-storage-inputs \{ grid-template-columns: minmax\(0, 1fr\)/);
    expect(css.match(/\.builder-resource-rows\s*\{([^}]+)\}/)?.[1]).not.toMatch(/max-height|overflow.*hidden|line-clamp/);
  });
});
