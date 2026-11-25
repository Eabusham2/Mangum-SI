import React, { type CSSProperties } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ContextCapacitySlider } from "../src/renderer/src/ContextCapacitySlider";
import { capacityGradientStyle, nextCapacityGradient } from "../src/renderer/src/contextCapacityGradient";

const original = { "--capacity-green-start": "27%", "--capacity-green-end": "62%", color: "red" } as CSSProperties;
const changed = { "--capacity-green-start": "41%", "--capacity-green-end": "80%", color: "blue" } as CSSProperties;

describe("context capacity gradient baseline", () => {
  it("keeps the first settled bands through pending and released context updates in the same scope", () => {
    const seeded = nextCapacityGradient(undefined, "architecture:RAM:drive:source-bytes", original, false);
    expect(nextCapacityGradient(seeded, seeded.scopeKey, undefined, true)).toBe(seeded);
    expect(nextCapacityGradient(seeded, seeded.scopeKey, changed, true)).toBe(seeded);
    expect(nextCapacityGradient(seeded, seeded.scopeKey, changed, false)).toBe(seeded);
    expect(seeded.bands).toEqual({ "--capacity-green-start": "27%", "--capacity-green-end": "62%" });
    expect(Object.isFrozen(seeded.bands)).toBe(true);
  });

  it("invalidates a changed resource scope without capturing its stale pending style", () => {
    const old = nextCapacityGradient(undefined, "RAM-A", original, false);
    const pending = nextCapacityGradient(old, "RAM-B", original, true);
    expect(pending).toEqual({ scopeKey: "RAM-B", bands: undefined });
    expect(capacityGradientStyle(original, pending.bands)).toEqual({ color: "red" });
    const fresh = nextCapacityGradient(pending, "RAM-B", changed, false);
    expect(fresh.bands).toEqual({ "--capacity-green-start": "41%", "--capacity-green-end": "80%" });
    expect(nextCapacityGradient(fresh, "RAM-A", undefined, true).bands).toBeUndefined();
  });

  it("waits for real settled bands and copies only band properties, not mutable or unrelated CSS", () => {
    const pending = nextCapacityGradient(undefined, "scope", original, true);
    const missing = nextCapacityGradient(pending, "scope", undefined, false);
    expect(missing).toBe(pending);
    expect(nextCapacityGradient(missing, "scope", { opacity: .4 }, false)).toBe(missing);
    const mutable = { "--capacity-green-start": "27%", width: 300 } as CSSProperties;
    const seeded = nextCapacityGradient(missing, "scope", mutable, false);
    Object.assign(mutable, { "--capacity-green-start": "99%", width: 500 });
    expect(seeded.bands).toEqual({ "--capacity-green-start": "27%" });
    const latest = { ...changed, "--capacity-new-band": "93%", opacity: .7, width: 500 } as CSSProperties;
    expect(capacityGradientStyle(latest, seeded.bands)).toEqual({ color: "blue", opacity: .7, width: 500,
      "--capacity-green-start": "27%" });
  });

  it("seeds hidden Auto styling without freezing slider values, bounds or unavailable capacity", () => {
    const render = (value: string, maximum: number, pending = false) => renderToStaticMarkup(
      <ContextCapacitySlider scopeKey="scope" maximum={maximum} pending={pending} minimum={1} value={value}
        ariaLabel="Active context" hidden style={original} onChange={() => { throw new Error("SSR cannot edit context"); }} />);
    const first = render("2048", 4096), later = render("8193", 8193), zero = render("1", 0);
    for (const html of [first, later, zero]) {
      expect(html).toContain("--capacity-green-start:27%");
      expect(html).toContain("--capacity-green-end:62%");
      expect(html).toContain('hidden=""');
    }
    expect(first).toContain('value="2048"');
    expect(later).toContain('max="8193"');
    expect(later).toContain('value="8193"');
    expect(zero).toContain('disabled=""');
    expect(render("2048", 4096, true)).not.toContain("--capacity-green-start");
  });
});
