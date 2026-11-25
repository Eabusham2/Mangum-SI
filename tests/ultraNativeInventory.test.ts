import { describe, expect, it } from "vitest";
import { nativeCoreInventory, type NativeArchitectureShape } from "../src/main/nativeCoreInventory";
import { ultraCorticalInventory, ultraProjectionInventory } from "../src/main/ultraNativeInventory";

const shape: NativeArchitectureShape = { dModel: 64, layers: 2, feedForward: 192, nHeads: 4,
  vsaDimensions: 256, routerNeurons: 64, modalityChannels: 16, imageSize: 16,
  audioSamples: 256, videoFrames: 4, workingMemoryItems: 32768, workspaceLatents: 8192,
  vocabSize: 261, liquidMode: "cfc" };

describe("Ultra-only native encoded-byte sizing", () => {
  it("accounts the actual six-role circuit and current learned control families", () => {
    const value = ultraCorticalInventory(shape);
    expect(value.projectionOwners).toBe(36);
    expect(value.learnedCellControlCount).toBe(7680);
    expect(value.compactControlPayloadBytes).toBe(23084);
    expect(value.minimumFloat32CursorPayloadBytes).toBe(25864);
    expect(value.packedLearnedBytes).toBe(202752);
    for (const dModel of [0, -1, 1.5, Number.MAX_SAFE_INTEGER]) {
      expect(() => ultraCorticalInventory({ dModel })).toThrow();
    }
  });
  it("accounts every repeated constructor projection and padded bias stream", () => {
    const lengths: number[] = [];
    const legacy = nativeCoreInventory(shape, "block-sparse-v1", 2, (layout) => {
      for (let repeat = 0; repeat < layout.repeat; repeat += 1) {
        lengths.push(...Array<number>(layout.outputFeatures).fill(layout.inputFeatures));
        if (layout.biasColumns) lengths.push(layout.biasColumns);
      }
    });
    const ultra = ultraProjectionInventory(shape);
    const bytes = (bits: number) => lengths.reduce((sum, length) => sum + Math.ceil(length * bits / 8), 0);
    expect(ultra.logicalParameters).toBe(legacy.logicalParameters);
    expect(ultra.projectionOwners).toBe(legacy.packedOwners);
    expect(ultra.packedSignBytes).toBe(legacy.packedWeightBytes);
    expect(ultra.packedStrengthBytes).toBe(bytes(5));
    expect(ultra.packedResistanceBytes).toBe(bytes(4));
    expect(ultra.packedLearnedBytes).toBe(bytes(2) + bytes(5) + bytes(4));
  });

  it("does not change either historical native inventory result", () => {
    for (const liquidMode of ["cfc", "ltc"] as const) {
      for (const version of [1, 2] as const) {
        const candidate = { ...shape, liquidMode };
        expect(nativeCoreInventory(candidate, "block-sparse-v1", version, () => {}))
          .toEqual(nativeCoreInventory(candidate, "block-sparse-v1", version));
      }
    }
  });

  it("rejects a candidate whose exact encoded counts exceed safe integer arithmetic", () => {
    expect(() => ultraProjectionInventory({ ...shape, dModel: Number.MAX_SAFE_INTEGER })).toThrow();
  });
});
