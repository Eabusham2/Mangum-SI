import { describe, expect, it } from "vitest";
import { checkedMiniExpertInventory } from "../src/main/miniExpertGrowth";
import { makeMiniNativeArchitecture, MINI_NATIVE_RUNTIME_PROFILE, MINI_POOLED_RUNTIME_PROFILE } from "../src/main/miniNativeArchitecture";

const architecture = (width: 96 | 192) => makeMiniNativeArchitecture({ dModel: width, layers: width === 192 ? 6 : 3,
  feedForward: 3 * width, nHeads: width === 192 ? 8 : 4, vsaDimensions: 4 * width, routerNeurons: width,
  modalityChannels: width === 192 ? 24 : 16, imageSize: 16, audioSamples: width === 192 ? 1024 : 256,
  videoFrames: 4, workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc",
  maxSequenceLength: 2048, liquidSteps: 3 }, width === 192 ? "workstation" : "personal", 7,
  width === 192 ? MINI_POOLED_RUNTIME_PROFILE : MINI_NATIVE_RUNTIME_PROFILE);

const cohort = (index: number) => [
  `decoder.experts.${index}.norm.scale_delta.owner`, `decoder.experts.${index}.network.up`,
  `decoder.experts.${index}.network.down`, `decoder.expert_prototypes.${index}`
];

describe("selected Mini expert inventory", () => {
  it("prices independent consecutive pooled cohorts using the exact born role namespace", () => {
    const descriptor = architecture(192), names = [...cohort(1), ...cohort(0)];
    const inventory = checkedMiniExpertInventory(descriptor, [...names, "decoder.language_head", "memory.vectors.0"]);
    expect(inventory).toMatchObject({ expertCount: 2, logicalWeights: 332544, packedBytes: 12418, masterBytes: 196920, overheadBytes: 0 });
    expect(inventory.owners.get("decoder.experts.0.norm.scale_delta.owner")).toEqual({
      tensorPrefix: "forest.decoder.experts.0.norm.scale_delta.owner", streams: { _mini_fp16_values: 384, _mini_fp32_masters: 768 },
      operator: { rows: 1, columns: 192, ranks: [], kind: "gain" }
    });
    expect(inventory.owners.get("decoder.experts.1.network.down")).toEqual({
      tensorPrefix: "forest.decoder.experts.1.network.down.owner", streams: { _mini_packed_weights: 2014, _mini_fp32_masters: 34628 },
      // One factor part: rank 17 over the 192 by 288 down projection.
      operator: { rows: 192, columns: 288, ranks: [17], kind: "linear" }
    });
  });

  it("reports only the original legacy minimum if its cohort cannot fit 0.30", () => {
    expect(checkedMiniExpertInventory(architecture(96), cohort(0))).toMatchObject({
      expertCount: 1, packedBytes: 2305, logicalWeights: 41664, overheadBytes: 743
    });
  });

  it("refuses partially declared, foreign and nonconsecutive expert namespaces", () => {
    const descriptor = architecture(96);
    for (const names of [cohort(1), cohort(0).slice(1), [...cohort(0), "decoder.experts.0.foreign"], [...cohort(0), cohort(0)[0]!]])
      expect(() => checkedMiniExpertInventory(descriptor, names)).toThrow(/expert/i);
  });
});
