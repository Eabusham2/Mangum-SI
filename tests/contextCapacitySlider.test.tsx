import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ContextCapacitySlider } from "../src/renderer/src/ContextCapacitySlider";
import { capacitySliderBounds, nextCapacityMaximum } from "../src/renderer/src/contextCapacityBounds";

describe("context capacity display bounds", () => {
  it("retains settled bounds only while the same resource scope is pending", () => {
    const settled = nextCapacityMaximum(undefined, "ram-A:drive-A:standard", 8_193, false);
    expect(nextCapacityMaximum(settled, settled.scopeKey, undefined, true)).toBe(settled);
    expect(nextCapacityMaximum(settled, settled.scopeKey, 1, true)).toBe(settled);
    const changed = nextCapacityMaximum(settled, "ram-B:drive-A:standard", undefined, true);
    expect(changed.maximum).toBeUndefined();
    expect(nextCapacityMaximum(changed, settled.scopeKey, undefined, true).maximum).toBeUndefined();
    expect(nextCapacityMaximum(changed, changed.scopeKey, 10_007, false).maximum).toBe(10_007);
  });

  it("does not turn zero, failed or unmeasured capacity into an old usable maximum", () => {
    const settled = nextCapacityMaximum(undefined, "scope", 12_345, false);
    const zero = nextCapacityMaximum(settled, "scope", 0, false);
    expect(zero.maximum).toBe(0);
    expect(nextCapacityMaximum(zero, "scope", undefined, true)).toBe(zero);
    expect(nextCapacityMaximum(settled, "scope", undefined, false).maximum).toBeUndefined();
    expect(nextCapacityMaximum(undefined, "scope", 12_345, true).maximum).toBeUndefined();
    for (const maximum of [undefined, 0, -1, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
      expect(capacitySliderBounds(1, maximum, "100").disabled).toBe(true);
    }
  });

  it("preserves every integer endpoint and freezes only usable gesture bounds", () => {
    expect(capacitySliderBounds(257, 2_057, "2057")).toEqual({ minimum: 257, maximum: 2_057, value: 2_057, disabled: false });
    expect(capacitySliderBounds(1, 10_007, "99999").value).toBe(10_007);
    expect(capacitySliderBounds(1, 10_007, "").value).toBe(1);
    expect(capacitySliderBounds(1, 4_097, "8193", 8_193)).toMatchObject({ maximum: 8_193, value: 8_193, disabled: false });
    expect(capacitySliderBounds(1, 0, "8193", 8_193)).toMatchObject({ maximum: 1, disabled: true });
    expect(capacitySliderBounds(257, 128, "128", 8_193).disabled).toBe(true);
    expect(capacitySliderBounds(1, 4_097, "8193")).toMatchObject({ maximum: 4_097, value: 4_097 });
  });

  it("renders a native one-token range, accessible label and hidden Auto seed without side effects", () => {
    let calls = 0;
    const html = renderToStaticMarkup(<ContextCapacitySlider maximum={8_193} pending={false} scopeKey="scope"
      minimum={1} value="8193" ariaLabel="Active context" describedBy="capacity-help" hidden
      onChange={() => { calls++; }} />);
    expect(html).toContain('class="memory-capacity-slider"');
    expect(html).toContain('step="1"');
    expect(html).toContain('max="8193"');
    expect(html).toContain('value="8193"');
    expect(html).toContain('aria-label="Active context"');
    expect(html).toContain('aria-describedby="capacity-help"');
    expect(html).toContain('hidden=""');
    expect(html).not.toContain('disabled=""');
    expect(calls).toBe(0);
  });

  it("renders unknown pending capacity and genuine zero as disabled, never an enabled fabricated range", () => {
    for (const [maximum, pending] of [[undefined, true], [0, false], [0, true]] as const) {
      const html = renderToStaticMarkup(<ContextCapacitySlider maximum={maximum} pending={pending} scopeKey="scope"
        minimum={1} value="4096" ariaLabel="Active context" onChange={() => { throw new Error("SSR must not edit a plan"); }} />);
      expect(html).toContain('disabled=""');
      expect(html).toContain('aria-valuetext="Capacity unavailable"');
    }
  });
});
