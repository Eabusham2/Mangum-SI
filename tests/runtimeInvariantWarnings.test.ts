import { expect, it } from "vitest";
import { runtimeInvariantWarningRows } from "../src/renderer/src/runtimeInvariantWarnings";

it("does not display mandatory false architecture fields or unmeasured placeholders", () => {
  expect(runtimeInvariantWarningRows()).toEqual([]);
  expect(runtimeInvariantWarningRows(null)).toEqual([]);
  expect(runtimeInvariantWarningRows({ hiddenBehavioralPrompt: false, rawLongTermTextInjected: false })).toEqual([]);
});
it("keeps distinct actionable warnings for actual reported violations", () => {
  expect(runtimeInvariantWarningRows({ hiddenBehavioralPrompt: true, rawLongTermTextInjected: false }))
    .toEqual([["Behavioral prompt warning", "Unexpected behavioral system prompt detected."]]);
  const both = runtimeInvariantWarningRows({ hiddenBehavioralPrompt: true, rawLongTermTextInjected: true });
  expect(both).toHaveLength(2); expect(new Set(both.map(([label]) => label)).size).toBe(2);
  expect(both[1]).toEqual(["Source injection warning", "Unexpected long-term source text injection detected."]);
});
