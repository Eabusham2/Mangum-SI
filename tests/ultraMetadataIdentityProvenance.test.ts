import { createHash } from "node:crypto";
import { expect, it } from "vitest";
import { checkedMetadataIdentityProofs, ULTRA_METADATA_IDENTITY_FIELD as FIELD } from "../src/main/ultraMetadataIdentityProvenance";
import { canonicalNativeJsonValues, rewriteNativeJsonValues } from "../src/main/nativeJsonValues";
import { wholeBrainCatalogCanonical as canonical } from "../src/main/wholeBrainCatalogPortability";

const hash = (value: string) => createHash("sha256").update(value).digest("hex");
function fixture() {
  const pointer = (owner: string, revision: number) => ({ format: "omni-ultra-state-pointer", version: 1,
    owner, revision, generation: `gen-${"a".repeat(32)}`, manifestSha256: "b".repeat(64) });
  const source = pointer(`brain-ultra-complete:${hash("original")}`, 3);
  const neural = { format: "omni-ultra-native-neural-component", version: 1, pointer: pointer("original-neural", 1) };
  const memory = { format: "omni-ultra-native-memory-component", version: 1,
    pointer: pointer("original-memory", 1), counts: { neurons: 0, assemblies: 0, synapses: 0 } };
  const record = { sourceBrainId: "original", brainId: "current", sourceParent: source,
    sourceMetadataSha256: "c".repeat(64), neural, memory, previousSha256: null };
  const proof = { enginePath: `origin/ultra-metadata-publications/${"d".repeat(64)}/engine`, sourceBrainId: "original",
    sourceMetadataSha256: "d".repeat(64), sourceParent: { format: "omni-ultra-complete-brain-state", version: 1,
      pointer: source, metadataSha256: "c".repeat(64) } };
  return { brain_id: "current", mutable_state: { ...neural, pointer: pointer("later-learned", 99) },
    runtimeIdentityRebind: { format: "omni-ultra-runtime-identity-rebind", version: 1, records: [record], headSha256: hash(canonical(record)) },
    [FIELD]: { format: "omni-ultra-metadata-identity-provenance", version: 1, proofs: [proof] } };
}

it("binds the raw source path to canonical BODY lineage and original, not future, learned frontier", () => {
  const metadata = fixture(), selected = checkedMetadataIdentityProofs(metadata, canonical(metadata));
  expect(selected).toHaveLength(1);
  expect(selected[0]!.sourceMetadataSha256).not.toBe(selected[0]!.sourceParent.metadataSha256);
  metadata[FIELD].proofs[0]!.sourceParent.metadataSha256 = "d".repeat(64);
  expect(() => checkedMetadataIdentityProofs(metadata, canonical(metadata))).toThrow(/original identity lineage/);
});

it("rejects a foreign/repeated/unowned proof root and explicit null declaration", () => {
  for (const mutate of [(value: any) => { value[FIELD].proofs[0].enginePath = "origin/other/engine"; },
    (value: any) => { value[FIELD].proofs[0].sourceBrainId = "foreign"; },
    (value: any) => { value[FIELD].proofs.push(value[FIELD].proofs[0]); },
    (value: any) => { value[FIELD] = null; }]) {
    const value = fixture(); mutate(value);
    expect(() => checkedMetadataIdentityProofs(value, canonical(value))).toThrow();
  }
});

it("preserves integer wire tags in nested proof headers and original component counts", () => {
  const metadata = fixture(), text = canonical(metadata);
  for (const path of [[FIELD, "version"], [FIELD, "proofs", "0", "sourceParent", "version"],
    [FIELD, "proofs", "0", "sourceParent", "pointer", "revision"],
    ["runtimeIdentityRebind", "records", "0", "memory", "counts", "neurons"]]) {
    const current = canonicalNativeJsonValues(text, [path]).get(JSON.stringify(path))!;
    const changed = rewriteNativeJsonValues(text, new Map([[JSON.stringify(path), `${current}.0`]]));
    expect(() => checkedMetadataIdentityProofs(JSON.parse(changed), changed)).toThrow(/integer protocol|pointer lexemes/);
  }
});

it("selects many exact nested numeric wires in one traversal without changing existing member semantics", () => {
  const text = '{"data":[{"gain":1.0,"negative":-0.0},2e-07],"words":"data"}';
  const paths = [["data", "0", "gain"], ["data", "0", "negative"], ["data", "1"]];
  const values = canonicalNativeJsonValues(text, paths);
  expect(paths.map(path => values.get(JSON.stringify(path)))).toEqual(["1.0", "-0.0", "2e-07"]);
  expect(() => canonicalNativeJsonValues('{"x":1,"x":2}', [["x"]])).toThrow(/duplicate/);
  expect(() => canonicalNativeJsonValues(text, [["absent"]])).toThrow(/absent/);
});
