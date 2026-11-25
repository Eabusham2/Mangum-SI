import { describe, expect, it } from "vitest";
import {
  basicFreshConstructorPlan, basicNativeArchitectureSha256, basicPackedOwnerPayload,
  basicTernaryStreamLayout, makeBasicNativeArchitecture, validateBasicNativeArchitectureDescriptor,
  type BasicBrainShape,
} from "../src/main/basicNativeArchitecture";

const shape: BasicBrainShape = {
  dModel: 16, layers: 1, feedForward: 24, nHeads: 2, vsaDimensions: 16,
  routerNeurons: 8, modalityChannels: 4, imageSize: 8, audioSamples: 16, videoFrames: 2,
  workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261,
  maxSequenceLength: 2048, liquidSteps: 3, liquidMode: "cfc",
};

describe("Basic constructor DATA (no brain construction)", () => {
  it("uses bit-contiguous radix3 groups plus separate shared scales", () => {
    expect(basicTernaryStreamLayout(128)).toEqual({ count: 128, groups: 1, codeBits: 203, codeBytes: 26, scaleBytes: 2, payloadBytes: 28 });
    expect(basicTernaryStreamLayout(256)).toEqual({ count: 256, groups: 2, codeBits: 406, codeBytes: 51, scaleBytes: 4, payloadBytes: 55 });
    expect(basicTernaryStreamLayout(129).codeBits).toBe(205);
    expect(basicPackedOwnerPayload(3, 5, true).biasStream?.count).toBe(3);
    expect(() => basicPackedOwnerPayload(Number.MAX_SAFE_INTEGER, 2)).toThrow();
  });

  it("enumerates all six fresh roots without inventing recurrent contacts", () => {
    const plan = basicFreshConstructorPlan(shape, 11);
    expect(plan.roots).toEqual(["decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"]);
    expect(plan.views).toHaveLength(95);
    expect(plan.owners).toHaveLength(116);
    expect(plan.views.filter(view => view.kind === "convolution")).toHaveLength(18);
    expect(plan.counts.freshRouterBlocks).toBe(0);
    expect(plan.counts.rootNonweightTensorBytes).toBe(16 * shape.routerNeurons + 4168 + 2 * (shape.dModel / shape.nHeads) * shape.layers);
    expect(plan.nonModuleLearnedMemory).toMatchObject({ seed: 11, dimensions: 16, learnedPayloadBytes: 0, owners: [] });
    expect(plan.scratch.workingActivityAndArtifactMappingsIncluded).toBe(false);
  });

  it("keeps separate convolution biases and real transposed owner geometry", () => {
    const owners = basicFreshConstructorPlan(shape).owners;
    expect(owners.find(owner => owner.qualifiedName === "modalities.image.decoder.2.owner"))
      .toMatchObject({ rows: 48, columns: 4, bias: false });
    expect(owners.find(owner => owner.qualifiedName === "modalities.image.decoder.2.bias_values.owner"))
      .toMatchObject({ rows: 1, columns: 3, bias: false, weightInitialLevel: 0 });
    expect(owners.find(owner => owner.qualifiedName === "decoder.embedding.owner")?.scaleBits).toBe(0x2666);
    expect(owners.find(owner => owner.qualifiedName === "decoder.global_workspace.norm.scale_delta.owner")?.scaleBits).toBe(0x3000);
  });

  it("accounts for the five actual LTC owners and direct initial trits", () => {
    const plan = basicFreshConstructorPlan({ ...shape, liquidMode: "ltc" });
    expect(plan.owners).toHaveLength(118);
    expect(plan.owners.filter(owner => owner.qualifiedName.startsWith("liquid.cell."))).toHaveLength(5);
    expect(plan.owners.find(owner => owner.qualifiedName === "liquid.cell.leak_logit"))
      .toMatchObject({ rows: 16, columns: 1, scaleBits: 0x3400, weightInitialLevel: -1 });
    expect(plan.owners.find(owner => owner.qualifiedName === "liquid.cell.capacitance_logit")?.weightInitialLevel).toBe(0);
  });

  it("validates descriptor6 against its independently derived complete recipe", () => {
    const descriptor = makeBasicNativeArchitecture(shape, "personal", { basis: "test-data-only" }, 11);
    expect(validateBasicNativeArchitectureDescriptor(descriptor)).toEqual(descriptor);
    expect(descriptor.formatVersion).toBe(6);
    const edited = structuredClone(descriptor);
    edited.constructorPlan.counts.packedLearnedPayloadBytes++;
    edited.sha256 = basicNativeArchitectureSha256(edited);
    expect(() => validateBasicNativeArchitectureDescriptor(edited)).toThrow(/recipe/);
    const omitted = structuredClone(descriptor);
    omitted.constructorPlan.owners.pop(); omitted.sha256 = basicNativeArchitectureSha256(omitted);
    expect(() => validateBasicNativeArchitectureDescriptor(omitted)).toThrow(/recipe/);
  });

  it("rejects stale hashes, accessors, holes and foreign shape fields", () => {
    const descriptor = makeBasicNativeArchitecture(shape, "personal", {});
    expect(() => validateBasicNativeArchitectureDescriptor({ ...descriptor, sha256: "0".repeat(64) })).toThrow(/hash/);
    const hole = structuredClone(descriptor); delete hole.constructorPlan.owners[0];
    expect(() => validateBasicNativeArchitectureDescriptor(hole)).toThrow(/array/);
    let invoked = false;
    expect(() => basicFreshConstructorPlan({ ...shape, get dModel() { invoked = true; return 16; } })).toThrow();
    expect(invoked).toBe(false);
    expect(() => basicFreshConstructorPlan({ ...shape, ready: true })).toThrow();
  });

  it("rejects a claimed huge layer extent before enumerating its recipe", () => {
    const descriptor = makeBasicNativeArchitecture(shape, "personal", {});
    descriptor.shape.layers = 1_000_000_000;
    expect(() => validateBasicNativeArchitectureDescriptor(descriptor)).toThrow(/extent/);
  });

  it("keeps the Main descriptor shape and seed within the engine contract", () => {
    for (const patch of [{ vocabSize: 262 }, { vsaDimensions: 8 }, { routerNeurons: 1 }, { maxSequenceLength: 7 }])
      expect(() => basicFreshConstructorPlan({ ...shape, ...patch })).toThrow(/geometry/);
    expect(() => basicFreshConstructorPlan(shape, -1)).toThrow(/seed/);
  });
});
