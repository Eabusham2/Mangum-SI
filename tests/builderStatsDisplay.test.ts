import { expect, it } from "vitest";
import type { ArchitectureChoice, WorkingMemoryResourcePlan } from "../src/shared/types";
import { currentBuilderResourcePlan } from "../src/renderer/src/builderArchitecture";
import { builderStatsDisplay, rememberBuilderStats, type BuilderStatsHistory } from "../src/renderer/src/builderStatsDisplay";

/** Explicitly incomplete UI-only display fragments. These are not complete
 * descriptors, model/Source fixtures, fit decisions or execution receipts. */
function displayPlan(choice: ArchitectureChoice, selectedTokens = 2_048): WorkingMemoryResourcePlan {
  return { nativeArchitecture: { formatVersion: { mini: 8, basic: 6, standard: 5, ultra: 3 }[choice] },
    context: { selectedTokens } } as unknown as WorkingMemoryResourcePlan;
}

it("keeps immutable separate display histories and does not remember null, wrong or connected formats", () => {
  const empty: BuilderStatsHistory = Object.freeze({});
  const basic = displayPlan("basic"), standard = displayPlan("standard"), ultra = displayPlan("ultra");
  const first = Object.freeze(rememberBuilderStats(empty, "basic", basic));
  const second = Object.freeze(rememberBuilderStats(first, "ultra", ultra));
  const complete = rememberBuilderStats(second, "standard", standard);
  expect(empty).toEqual({}); expect(first).toEqual({ basic }); expect(second).toEqual({ basic, ultra });
  expect(complete).toEqual({ basic, standard, ultra });
  expect(complete.basic).toBe(basic); expect(complete.ultra).toBe(ultra);
  expect(rememberBuilderStats(complete, "basic", basic)).toBe(complete);
  expect(rememberBuilderStats(complete, "basic", null)).toBe(complete);
  expect(rememberBuilderStats(complete, "basic", ultra)).toBe(complete);
  const connected = { ...basic, nativeArchitecture: { formatVersion: 7 } } as unknown as WorkingMemoryResourcePlan;
  expect(rememberBuilderStats(complete, "basic", connected)).toBe(complete);
});

it("prefers current same-architecture stats and keeps previous numbers visible during pending or error requests", () => {
  for (const choice of ["mini", "basic", "standard", "ultra"] as const) {
    const previous = displayPlan(choice), current = displayPlan(choice, 4_096);
    const history = rememberBuilderStats({}, choice, previous);
    expect(builderStatsDisplay(choice, current, history)).toEqual({ plan: current, previous: false });
    expect(builderStatsDisplay(choice, null, history)).toEqual({ plan: previous, previous: true });
    expect(builderStatsDisplay(choice, current, {})).toEqual({ plan: current, previous: false });
    expect(builderStatsDisplay(choice, null, {})).toEqual({ plan: null, previous: false });
  }
});

it("never shows another architecture's history or accepts a wrongly tagged same-key history", () => {
  const ultra = displayPlan("ultra"), basic = displayPlan("basic");
  expect(builderStatsDisplay("basic", null, { ultra })).toEqual({ plan: null, previous: false });
  expect(builderStatsDisplay("basic", ultra, { ultra })).toEqual({ plan: null, previous: false });
  expect(builderStatsDisplay("basic", null, { basic: ultra })).toEqual({ plan: null, previous: false });
  expect(builderStatsDisplay("basic", ultra, { basic, ultra })).toEqual({ plan: basic, previous: true });
});

it("does not make a previous display plan current or bypass a fresh-request error", () => {
  const basic = displayPlan("basic"), history = rememberBuilderStats({}, "basic", basic);
  const old = { requestKey: "old-request", plan: basic, pending: false, error: "" };
  const pending = currentBuilderResourcePlan("basic", "new-request", old);
  expect(pending).toEqual({ plan: null, pending: true, error: "" });
  expect(builderStatsDisplay("basic", pending.plan, history)).toEqual({ plan: basic, previous: true });
  expect(pending.plan).toBeNull(); expect(old.requestKey).toBe("old-request");
  const failed = currentBuilderResourcePlan("basic", "new-request", {
    requestKey: "new-request", plan: null, pending: false, error: "measurement unavailable"
  });
  expect(failed).toEqual({ plan: null, pending: false, error: "measurement unavailable" });
  expect(builderStatsDisplay("basic", failed.plan, history)).toEqual({ plan: basic, previous: true });
  expect(failed.plan).toBeNull(); expect(failed.error).toBe("measurement unavailable");
});
