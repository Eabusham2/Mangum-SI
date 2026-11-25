/** Closed metadata/path tests, not evidence of numerical refinement quality. */
import { describe, expect, it } from "vitest";
import { checkedUltraRefinementHead, checkedUltraRefinementRegionAddress, ultraRefinementStoreRoot } from "../src/main/ultraRefinementPortability";
import { checkedUltraStore } from "../src/main/executionCheckpointPortability";
import { safeUltraStatePath } from "../src/main/ultraStatePortability";
import { refinementReceipt } from "./fixtures/ultraRefinementReceipt";

const pointer = (revision: number) => ({ format: "omni-ultra-state-pointer", version: 1, owner: "original-pool",
  generation: "gen-" + String(revision).repeat(32), revision, manifestSha256: "a".repeat(64) });
const head = () => ({ format: "omni-ultra-native-refinement-head", version: 1, brainId: "source", regionId: "cortex-𐐀", ownerScope: "original-pool",
  operationId: "12345678-1234-1234-1234-123456789abc", status: "promoted", evidence: pointer(1), before: pointer(2), after: pointer(3),
  beforeSha256: "a".repeat(64), afterSha256: "b".repeat(64), receipt: refinementReceipt("cortex-𐐀") });

describe("exact qualified refinement recovery metadata", () => {
  it("keeps valid v1 flat recovery and hashes v2 addresses with exact compact UTF8 JSON", () => {
    expect(checkedUltraRefinementHead(head()).version).toBe(1);
    expect(ultraRefinementStoreRoot()).toBe("ultra-refinement");
    const value = { ...head(), version: 2, regionAddress: ["prior-é", "cortex-𐐀"] };
    const checked = checkedUltraRefinementHead(value);
    expect(checked.regionId).toBe(head().regionId); expect(checked.receipt).toEqual(head().receipt);
    expect(ultraRefinementStoreRoot(checked.regionAddress)).toBe("ultra-refinement/e5579a2e3f1356402fd8e4856c76e8746257e77f6bcdc3a1778ac5ccc2035228");
    expect(ultraRefinementStoreRoot(["another", checked.regionId])).not.toBe(ultraRefinementStoreRoot(checked.regionAddress));
  });
  it("rejects missing/foreign region addresses, changed scopes and overstated receipts", () => {
    const value = { ...head(), version: 2, regionAddress: ["prior", "cortex-𐐀"] };
    expect(() => checkedUltraRefinementHead({ ...value, regionAddress: ["prior", "control-owner-not-region"] })).toThrow("original cortical region ID");
    const { regionAddress: _address, ...missing } = value;
    expect(() => checkedUltraRefinementHead(missing)).toThrow("fields");
    expect(() => checkedUltraRefinementHead({ ...value, version: 1 })).toThrow("fields");
    expect(() => checkedUltraRefinementHead({ ...value, after: { ...pointer(3), owner: "another-pool" } })).toThrow("scope/order");
    expect(() => checkedUltraRefinementHead({ ...value, before: pointer(3) })).toThrow("scope/order");
    expect(() => checkedUltraRefinementHead({ ...value, receipt: { ...value.receipt, physicalDiskSpaceReclaimed: true } })).toThrow("overstates");
    expect(() => checkedUltraRefinementHead({ ...value, receipt: { ...value.receipt, regionId: "another-region" } })).toThrow("original current-function");
    expect(() => checkedUltraRefinementRegionAddress(["bad\0scope", "original"])).toThrow("identity");
    expect(() => checkedUltraRefinementRegionAddress(["bad\ud800", "original"])).toThrow("identity");
    expect(checkedUltraRefinementRegionAddress(["é".repeat(2048), "original"])[0]).toHaveLength(2048);
    expect(() => checkedUltraRefinementRegionAddress(["é".repeat(2049), "original"])).toThrow("identity");
  });
  it("accepts only flat or one sha-qualified private Store paths and no caller-selected root", async () => {
    const prefix = ultraRefinementStoreRoot(["../not-a-path", head().regionId]);
    for (const relative of ["OWNER.json", `${pointer(1).generation}/generation.json`, `${pointer(1).generation}/manifest.json`, `${pointer(1).generation}/blobs/${"a".repeat(64)}.bin`]) {
      expect(safeUltraStatePath("ultra-refinement/" + relative)).toBe(true);
      expect(safeUltraStatePath(prefix + "/" + relative)).toBe(true);
    }
    for (const path of ["ultra-refinement/../OWNER.json", "ultra-refinement/foreign/OWNER.json", prefix + "/CURRENT", prefix + "/" + "b".repeat(64) + "/OWNER.json"]) expect(safeUltraStatePath(path)).toBe(false);
    await expect(checkedUltraStore("/not-opened", "neural", pointer(1), { regionAddress: ["scope", "region"] })).rejects.toThrow("exact region address");
    await expect(checkedUltraStore("/not-opened", "refinement", pointer(1), { regionAddress: ["scope", "region"], root: "../elsewhere" } as any)).rejects.toThrow("exact region address");
    await expect(checkedUltraStore("/not-opened", "refinement", pointer(1), { regionAddress: undefined } as any)).rejects.toThrow("qualified pair");
  });
});
