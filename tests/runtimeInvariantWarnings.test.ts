import { readFileSync } from "node:fs";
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
it("mounts conditional warnings without removing real runtime measurements", () => {
  const app = readFileSync("src/renderer/src/App.tsx", "utf8"), start = app.indexOf("function RuntimeCard("), end = app.indexOf("\nfunction ", start + 1);
  const card = app.slice(start, end);
  expect(card).toContain("...runtimeInvariantWarningRows(workspace)");
  expect(card).not.toContain('["Behavioral system prompt"'); expect(card).not.toContain('["Long-term source injection"');
  for (const measured of ["Temporary context", "Immediate neural changes", "Deferred neural updates", "Core weight verification", "Last measured", "Recorded learning counters", "Program changes", "Tool schemas"])
    expect(card).toContain(measured);
});
