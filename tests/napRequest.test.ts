import { describe, expect, it } from "vitest";
import { declaredContinuedWorkCapabilityPack } from "../src/main/continuedWorkCapabilityPack";
import { nativeCandidateToolRequest, nativeCandidateArgumentsJson } from "../src/shared/nativeCandidateTool";
import { requireNapCompletionEvidence, validateNapRequest } from "../src/shared/nap";
import type { EvolutionStartRequest } from "../src/shared/types";

const base: EvolutionStartRequest = { brainId: "nap-component", candidateKind: "neural", objective: "Nap", nap: true };
const directCore = { placement: "existing-native-core", modelTopologyPreserved: true, addedMemoryLayerCount: 0 };
const targetPaths = ["decoder.blocks.0.feed_forward.down", "decoder.blocks.0.feed_forward.up", "decoder.output_projection"];
const timescales = { completed: true, scope: "nap-only", mechanism: "accumulated-native-gradients",
  ordinaryLearningChanged: false, recyclingPerformed: false,
  groups: [{ groupId: "fast", period: 1, targetIndices: [2] }, { groupId: "slow", period: 4, targetIndices: [0, 1] }] };

describe("Nap operation protocol (no engine)", () => {
  it("teaches Nap as evolution and follows only native job receipts in chat", () => {
    const rows = declaredContinuedWorkCapabilityPack().records.filter(r => r.toolId === "source.self-modify");
    const nap = rows.find(r => r.arguments.nap === true);
    expect(nap).toMatchObject({ kind: "evolve", action: "propose", arguments: { candidateKind: "neural" } });
    expect(nativeCandidateToolRequest("example", nap!.arguments).nap).toBe(true);
    expect(rows.filter(r => r.kind === "tool").map(r => r.action).sort()).toEqual(["native-status", "native-stop"]);
  });
  it("retains the explicit same-brain operation for GUI and RSI requests", () => {
    const { brainId, ...operands } = base;
    validateNapRequest(base);
    expect(nativeCandidateToolRequest(brainId, { ...operands, recursive: true })).toEqual({ ...base, recursive: true });
    expect(nativeCandidateArgumentsJson(operands)).not.toBe(nativeCandidateArgumentsJson({ ...operands, nap: false }));
  });
  it.each(["yes", 1, null, {}, []])("rejects coerced operation flag %j", nap => {
    expect(() => validateNapRequest({ ...base, nap } as EvolutionStartRequest)).toThrow(/boolean/);
  });
  it.each(["source", "weights", "architecture", "data", "substrate", undefined])("cannot silently route Nap as %s", candidateKind => {
    expect(() => validateNapRequest({ ...base, candidateKind } as EvolutionStartRequest)).toThrow(/neural candidate/);
  });
  it.each([{ weightPatch: {} }, { sourceEdits: [] }, { architectureChange: { mutation: "grow-experts" } }, { latentReplay: true }])("rejects incompatible recipe %j", patch => {
    expect(() => validateNapRequest({ ...base, ...patch } as EvolutionStartRequest)).toThrow();
  });
  it("leaves absent and false operation flags inert", () => {
    expect(() => validateNapRequest({ ...base, nap: undefined, candidateKind: "source" })).not.toThrow();
    expect(() => validateNapRequest({ ...base, nap: false, latentReplay: true })).not.toThrow();
  });
  it("accepts explicitly selected practice checks only for Nap", () => {
    const napDevelopment = [{ path: "/selected/dev.jsonl", records: 8 }];
    expect(() => validateNapRequest({ ...base, napDevelopment })).not.toThrow();
    expect(() => validateNapRequest({ ...base, nap: false, napDevelopment })).toThrow(/explicit Nap/);
    for (const invalid of [[], [{ path: "", records: 1 }], [{ path: "/data", records: 0 }],
      [{ path: "/data", records: 1.5 }], [{ path: "/data", records: 1, train: true }]]) {
      expect(() => validateNapRequest({ ...base, napDevelopment: invalid as typeof napDevelopment })).toThrow(/practice checks/);
    }
    const { brainId, ...operands } = base;
    // A neural request reuses registered checks rather than obtaining a new
    // arbitrary-file read capability through self-improvement permission.
    expect(() => nativeCandidateToolRequest(brainId, { ...operands, napDevelopment })).toThrow(/Unknown/);
  });
  it("requires all method stages instead of accepting a normal candidate receipt", () => {
    const complete = { ...directCore, timescales, method: "google-sleep-v2", completed: true, sameBrain: true,
      existingParametersUpdated: true, targetPaths,
      finalHoldoutsUntouched: true, consolidation: { completed: true }, dreaming: { completed: true } };
    expect(() => requireNapCompletionEvidence(complete)).not.toThrow();
    for (const key of Object.keys(complete)) {
      const incomplete = { ...complete } as Record<string, unknown>; delete incomplete[key];
      expect(() => requireNapCompletionEvidence(incomplete)).toThrow(/did not complete/);
    }
    for (const incomplete of [undefined, null, { status: "ready" }, { ...complete, dreaming: { completed: false } },
      { ...complete, consolidation: { completed: "true" } }, { ...complete, method: "replay" },
      { ...complete, placement: "added-native-memory" }, { ...complete, addedMemoryLayerCount: 1 },
      { ...complete, modelTopologyPreserved: false }, { ...complete, existingParametersUpdated: false },
      { ...complete, targetPaths: [] }, { ...complete, targetPaths: ["decoder.blocks.0.feed_forward.nap_levels.0.experts.0.a"] },
      { ...complete, targetPaths: ["decoder.blocks.0.feed_forward.up", "decoder.blocks.0.feed_forward.up"] }]) {
      expect(() => requireNapCompletionEvidence(incomplete)).toThrow(/did not complete/);
    }
    for (const patch of [{ completed: false }, { scope: "ordinary-learning" }, { mechanism: "learning-rate-only" },
      { ordinaryLearningChanged: true }, { recyclingPerformed: true }, { groups: [] }, { groups: [{}] }, { groups: [{}, null] }]) {
      expect(() => requireNapCompletionEvidence({ ...complete, timescales: { ...timescales, ...patch } })).toThrow(/Nap-only update schedules/);
    }
    for (const groups of [
      [{ ...timescales.groups[0], period: 0 }, timescales.groups[1]],
      [timescales.groups[0], { ...timescales.groups[1], groupId: "fast" }],
      [timescales.groups[0], { ...timescales.groups[1], targetIndices: [0, 2] }],
      [timescales.groups[0], { ...timescales.groups[1], targetIndices: [0] }],
      [timescales.groups[0], { ...timescales.groups[1], targetIndices: [0, 3] }],
      [{ groupId: "fast", period: 1, targetIndices: [0] }, { groupId: "middle", period: 4, targetIndices: [1] },
        { groupId: "slow", period: 6, targetIndices: [2] }]
    ]) expect(() => requireNapCompletionEvidence({ ...complete, timescales: { ...timescales, groups } })).toThrow(/Nap-only update schedules/);
  });
  it("recognizes an explicitly rejected Nap no-op without calling its pipeline complete", () => {
    const outcome = { ...directCore, method: "google-sleep-v2", sameBrain: true, finalHoldoutsUntouched: true,
      completed: false, reason: "No new observation boundary is due." };
    expect(() => requireNapCompletionEvidence(outcome, true)).not.toThrow();
    expect(() => requireNapCompletionEvidence(outcome)).toThrow(/did not complete/);
    expect(() => requireNapCompletionEvidence({ ...outcome, reason: "" }, true)).toThrow();
  });
});
