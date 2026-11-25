import { describe, expect, it } from "vitest";
import { validateWeightInspection, validateWeightPatch, validateWeightInspectionReceipt, weightSpaceActionSchemas, type WeightPatch, type WeightInspectionReceipt } from "../src/shared/weightSpace";
import { nativeCandidateToolRequest } from "../src/shared/nativeCandidateTool";
import { normalizeStructuredAction } from "../src/main/actionProtocol";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { declaredWeightSpaceCapabilityPack } from "../src/main/weightSpaceCapabilityPack";
import { createHash } from "node:crypto";
import Ajv from "ajv";
import { isProtectedEvolutionPath } from "../src/main/evolutionPolicy";
import catalog from "../tools/catalog.json";

function patch(): WeightPatch {
  return { format: "omni-weight-patch", version: 1, brainId: "fixture", baseParameterChecksum: "a".repeat(64),
    edits: [{ target: "decoder.projection", component: "weight", offset: 2, values: [{ sign: -1 }, { sign: 0 }] }] };
}
function receipt(): WeightInspectionReceipt {
  return { format: "omni-weight-inspection-receipt", version: 1, brainId: "fixture", ownerEpoch: "synthetic-live-owner",
    baseParameterChecksum: "a".repeat(64), target: "decoder.projection", component: "weight", family: "standard-16",
    shape: [1, 16], offset: 0, count: 8, valuesSha256: "b".repeat(64), mac: "c".repeat(64) };
}

describe("weight-space transport and permission contracts (no model)", () => {
  it("defaults weight editing on without enabling source replacement", () => {
    expect(DEFAULT_TOOL_PERMISSIONS.find(row => row.toolId === "brain.weights")).toMatchObject({ label: "Weight editing", level: "auto" });
    expect(DEFAULT_TOOL_PERMISSIONS.find(row => row.toolId === "source.self-modify")?.level).toBe("off");
    expect(catalog.tools.find(row => row.id === "brain.weights")?.defaultGrant).toBe("auto");
  });
  it("copies exact native logical operands without manufacturing Basic strength", () => {
    const input = patch(), result = validateWeightPatch(input, "fixture");
    expect(result).toEqual(input); input.edits[0]!.values[0]!.sign = 1;
    expect(result.edits[0]!.values[0]).toEqual({ sign: -1 });
    expect(validateWeightPatch({ ...patch(), edits: [{ target: "ultra", component: "bias", offset: 0,
      values: [{ sign: 1, strength: 26, resistance: 15 }] }] }).edits[0]!.values[0]).toEqual({ sign: 1, strength: 26, resistance: 15 });
  });
  it("rejects forged owners, stale-shaped checksums, unknown code/paths, noninteger and invalid states", () => {
    for (const input of [ { ...patch(), brainId: "another" }, { ...patch(), baseParameterChecksum: "a" },
      { ...patch(), execute: "code" }, { ...patch(), edits: [] },
      ...[ { sign: 2 }, { sign: true }, { sign: 1, strength: 27 }, { sign: 0, resistance: 16 }, { sign: 1, strength: 1.5 },
        { sign: 1, resistance: undefined }, { sign: -1, nativeBytes: [255] } ].map(value => ({ ...patch(), edits: [
          { ...patch().edits[0], values: [value] } ] })) ]) {
      expect(() => validateWeightPatch(input, "fixture")).toThrow();
    }
  });
  it("rejects overlapping edits while preserving adjacent ranges and input order", () => {
    const input = patch(); input.edits.push({ ...input.edits[0]!, offset: 3 });
    expect(() => validateWeightPatch(input)).toThrow("overlapping");
    input.edits[1]!.offset = 0; expect(validateWeightPatch(input).edits.map(row => row.offset)).toEqual([2, 0]);
  });
  it("uses a paged read limit, not a model-size limit, and preserves read pins", () => {
    expect(validateWeightInspection({ offset: 5_000_000, count: 4096, baseParameterChecksum: "a".repeat(64) }))
      .toEqual({ offset: 5_000_000, count: 4096, baseParameterChecksum: "a".repeat(64) });
    for (const input of [{ count: 4097 }, { count: 0 }, { offset: -1 }, { offset: 0.2 }, { component: "weight" },
      { target: "x", component: "scale" }, { file: "weights.bin" }]) expect(() => validateWeightInspection(input)).toThrow();
  });
  it("transports native receipts without treating them as a grant or requiring unrelated learning to stop", () => {
    const first = receipt(), later = { ...receipt(), offset: 8, baseParameterChecksum: "d".repeat(64) };
    const result = validateWeightPatch({ ...patch(), inspectionReceipts: [first, later] }, "fixture");
    expect(result.inspectionReceipts).toEqual([first, later]);
    first.shape[0] = 2; expect(result.inspectionReceipts![0]!.shape).toEqual([1, 16]);
    for (const receipts of [[], [{ ...receipt(), ownerEpoch: "another" }, later],
      [{ ...receipt(), baseParameterChecksum: "e".repeat(64) }]]) {
      expect(() => validateWeightPatch({ ...patch(), inspectionReceipts: receipts }, "fixture")).toThrow();
    }
    // These are shape-only transport checks; native HMAC/current-page checks
    // are tested at the real native owner, not accepted from these fixtures.
  });
  it("rejects malformed or cross-brain receipt envelopes", () => {
    for (const value of [{ ...receipt(), brainId: "other" }, { ...receipt(), count: 0 }, { ...receipt(), count: 4097 },
      { ...receipt(), offset: 12 }, { ...receipt(), shape: [16] }, { ...receipt(), mac: "forged" },
      { ...receipt(), permission: "full" }, { ...receipt(), component: "raw-file" }]) {
      expect(() => validateWeightInspectionReceipt(value, "fixture")).toThrow();
    }
  });
  it("routes weights through the native candidate type without silently training", () => {
    const input = { candidateKind: "weights", objective: "Target a defect", weightPatch: patch(), recursive: true };
    expect(nativeCandidateToolRequest("fixture", input)).toEqual({ brainId: "fixture", ...input });
    for (const field of ["texts", "sourceIds", "epochs", "learningRate", "latentReplay", "architectureChange", "geometryHoldouts"]) {
      expect(() => nativeCandidateToolRequest("fixture", { ...input, [field]: field === "latentReplay" ? true : [] })).toThrow("cannot silently mix");
    }
    expect(() => nativeCandidateToolRequest("fixture", { ...input, candidateKind: "neural" })).toThrow("requires a weights candidate");
    expect(() => nativeCandidateToolRequest("fixture", { ...input, weightPatch: undefined })).toThrow();
  });
  it("binds proposal/helper actions to evolve, but permits reads through ordinary tools", () => {
    for (const action of ["propose", "assist", "unlearn"]) {
      const value = { kind: "evolve", toolId: "brain.weights", action, arguments: { objective: "Improve" } };
      expect(normalizeStructuredAction(value, "brain")).toMatchObject(value);
      expect(normalizeStructuredAction({ ...value, kind: "tool" }, "brain")).toBeUndefined();
    }
    expect(normalizeStructuredAction({ kind: "tool", toolId: "brain.weights", action: "inspect", arguments: {} }, "brain")).toMatchObject({ kind: "tool" });
    expect(normalizeStructuredAction({ kind: "evolve", toolId: "brain.weights", action: "inspect", arguments: {} }, "brain")).toBeUndefined();
  });
  it("advertises closed nested schemas rather than an arbitrary code object", () => {
    const schema = weightSpaceActionSchemas().propose as { properties: { weightPatch: { additionalProperties: boolean; required: string[] } } };
    expect(schema.properties.weightPatch.additionalProperties).toBe(false);
    expect(schema.properties.weightPatch.required).toContain("baseParameterChecksum");
    for (const path of ["engine/omni_core/weight_space.py", "engine/omni_core/basic_evolution_checkpoint.py",
      "engine/omni_core/weight_programming.py", "engine/omni_core/fresh_attention.py", "src/main/nativeUnlearningService.ts",
      "src/shared/weightSpace.ts", "src/main/weightSpaceToolService.ts", "src/main/weightProgrammingHelper.ts"]) {
      expect(isProtectedEvolutionPath(path, new Set()), path).toBe(true);
    }
  });
  it("teaches separately versioned declarations with valid exact operands and no claimed execution", () => {
    const { sha256, ...pack } = declaredWeightSpaceCapabilityPack();
    expect(pack).toMatchObject({ id: "omni-weight-space-capabilities-3", executedHostActions: false, preferenceLabels: false, rewardModel: false });
    const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
      ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value;
    expect(sha256).toBe(createHash("sha256").update(JSON.stringify(canonical(pack))).digest("hex"));
    const validators = Object.fromEntries(Object.entries(weightSpaceActionSchemas()).map(([action, schema]) => [action, new Ajv().compile(schema)]));
    for (const row of pack.records) {
      expect(validators[row.action!]!(row.arguments), row.action!).toBe(true);
      expect(row.kind).toBe(["assist", "propose", "unlearn"].includes(row.action!) ? "evolve" : "tool");
    }
  });
});
