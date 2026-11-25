import React, { type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { BuildPersonalizationChoice } from "../src/renderer/src/BuildPersonalizationChoice";
import { BuilderResourceSummary } from "../src/renderer/src/BuildResourceSummaryCards";
import { requireWorkingMemoryPlanRequest } from "../src/main/resourcePlanRequest";
import type { WorkingMemoryResourcePlan } from "../src/shared/types";

describe("personalized Build choice and reviewed estimate", () => {
  it("starts the real new-brain builder with Personalized checked", () => {
    const source = readFileSync("src/renderer/src/App.tsx", "utf8");
    const defaults = source.match(/const \[extras, setExtras\] = useState<BuilderExtras>\(\{([\s\S]*?)\n  \}\);/)?.[1];
    expect(defaults).toBeDefined();
    expect(defaults).toMatch(/\bpersonalized: true\b/);
  });
  it("is a controlled checkbox in the existing builder style and emits both choices", () => {
    const onChange = vi.fn();
    const element = BuildPersonalizationChoice({ value: false, onChange });
    const children = React.Children.toArray(element.props.children) as ReactElement<Record<string, unknown>>[];
    const input = children.find(child => child.type === "input")!;
    expect(input.props.type).toBe("checkbox");
    expect(input.props.checked).toBe(false);
    const change = input.props.onChange as (event: { target: { checked: boolean } }) => void;
    change({ target: { checked: true } }); change({ target: { checked: false } });
    expect(onChange.mock.calls).toEqual([[true], [false]]);
    const html = renderToStaticMarkup(<BuildPersonalizationChoice value disabled onChange={onChange} />);
    expect(html).toContain('class="toggle-row"');
    expect(html).toContain('checked=""'); expect(html).toContain('disabled=""');
    expect(html).toContain('<i aria-hidden="true"><b></b></i>');
    expect(html).toContain("model-size estimate");
  });

  it("includes personal facts once in the source summary, without restoring the parameter module", () => {
    const plan = { resources: { systemRamBudgetBytes: 100, sharedStoragePoolBytes: 200 },
      diskSpace: { projectedRemainingBytes: 1000, mandatoryReserveBytes: 0 },
      personalization: { enabled: true, sourceBytes: 25 },
      buildHeadroom: { allowed: false } } as WorkingMemoryResourcePlan;
    const props = { plan, sourceCount: 2, localBytes: 100, webCount: 0, webReserveBytes: 0,
      pending: false, placeholder: "Checking…", formatBytes: (bytes: number) => `${bytes} bytes` };
    const html = renderToStaticMarkup(<BuilderResourceSummary {...props} />);
    expect(html).toContain("3 sources"); expect(html).toContain("125 bytes local data");
    expect(html).toContain("Personal facts included · 25 bytes");
    expect(html).toContain("at least 10% above the estimate · increase allocation");
    expect(html).not.toMatch(/Planned native core|parameters/);
    plan.personalization!.enabled = false;
    const off = renderToStaticMarkup(<BuilderResourceSummary {...props} />);
    expect(off).toContain("2 sources"); expect(off).toContain("100 bytes local data");
    expect(off).not.toContain("Personal facts included");
  });

  it("preserves the explicit checkbox through the Main resource-request boundary", () => {
    for (const personalized of [false, true]) expect(requireWorkingMemoryPlanRequest({ mode: "auto", personalized }).personalized).toBe(personalized);
    for (const personalized of [1, "true", null]) expect(() => requireWorkingMemoryPlanRequest({ mode: "auto", personalized })).toThrow();
  });
});
