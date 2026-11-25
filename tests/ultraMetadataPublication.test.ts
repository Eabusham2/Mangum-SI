import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { checkedMetadataPublication } from "../src/main/ultraMetadataPublication";
import { wholeBrainCatalogCanonical as canonical } from "../src/main/wholeBrainCatalogPortability";

const hash = (raw: string) => createHash("sha256").update(raw).digest("hex");
const receipt = () => {
  const value: Record<string, any> = { format: "omni-ultra-metadata-publication", version: 1, operation: "inherited-stop",
    sourceParent: { format: "omni-ultra-complete-brain-state", version: 1, metadataSha256: "a".repeat(64),
      pointer: { format: "omni-ultra-state-pointer", version: 1, owner: `brain-ultra-complete:${hash("same-brain")}`,
        generation: `gen-${"b".repeat(32)}`, revision: 3, manifestSha256: "c".repeat(64) } },
    executionId: "d".repeat(64), resultPath: `engine/connected-executions/${"d".repeat(64)}/result.json`, resultSha256: "e".repeat(64) };
  value.sha256 = hash(canonical(value));
  return value;
};

describe("closed same-owner metadata publication receipt", () => {
  it("accepts only an exact source header with a strictly decreasing actual revision", () => {
    const value = receipt();
    expect(checkedMetadataPublication(value, "same-brain", 5, canonical(value))).toBe(value);
    expect(() => checkedMetadataPublication(value, "foreign-brain", 5, canonical(value))).toThrow(/same actual owner/);
    expect(() => checkedMetadataPublication(value, "same-brain", 3, canonical(value))).toThrow(/decrease/);
  });
  it("refuses an unknown operation/path/self-digest or float-coded version", () => {
    for (const edit of [(value: any) => { value.operation = "rename"; }, (value: any) => { value.resultPath = "engine/other/result.json"; },
      (value: any) => { value.extra = true; }, (value: any) => { value.sha256 = "f".repeat(64); }]) {
      const value = receipt(); edit(value);
      expect(() => checkedMetadataPublication(value, "same-brain", 5, canonical(value))).toThrow(/closed/);
    }
    const value = receipt(), floatWire = canonical(value).replace('"version":1}', '"version":1.0}');
    expect(() => checkedMetadataPublication(value, "same-brain", 5, floatWire)).toThrow();
  });
});
