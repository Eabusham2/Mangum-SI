/** Proof-parser unit fixtures only, not runnable checkpoints or generated evidence. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it } from "vitest";
import { collectUltraExecutionIdentityProofs, ULTRA_IDENTITY_PROVENANCE_FIELD as FIELD, ultraExecutionIdentityProofReferences, ultraRuntimeIdentityOrigins } from "../src/main/ultraIdentityProvenance";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const hash = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
const canonical = (value: any): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]` : value && typeof value === "object"
  ? `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}` : JSON.stringify(value);
async function fixture() {
  const engine = await realpath(await mkdtemp(join(tmpdir(), "omni-ultra-proof-"))); roots.push(engine);
  const pointer = (owner: string) => ({ format: "omni-ultra-state-pointer", version: 1, owner,
    generation: `gen-${"a".repeat(32)}`, revision: 1, manifestSha256: "b".repeat(64) });
  const diagnostic = { format: "omni-ultra-core-delta-resume", version: 1, bindingId: "c".repeat(64) };
  const manifest = { version: 3, ultraNative: true, brainId: "source", checkpointId: "d".repeat(32),
    bindingId: "c".repeat(64), journal: { manifestSha256: hash(canonical(diagnostic)) }, nativeFloat: 1 };
  const manifestText = canonical(manifest).replace('"nativeFloat":1', '"nativeFloat":1.0');
  const proof = { format: "omni-ultra-original-execution-identity", version: 1, sourceBrainId: "source", checkpointId: manifest.checkpointId,
    manifest, manifestSha256: hash(manifestText), diagnosticManifest: diagnostic, diagnosticManifestSha256: hash(canonical(diagnostic)) };
  const proofText = canonical(proof).replace('"nativeFloat":1', '"nativeFloat":1.0'), sha = hash(proofText);
  const reference = { path: `origin/ultra-runtime-identities/${sha}.json`, sha256: sha, sourceBrainId: "source", checkpointId: manifest.checkpointId,
    manifestSha256: proof.manifestSha256, diagnosticManifestSha256: proof.diagnosticManifestSha256 };
  const record = { sourceBrainId: "source", brainId: "target", sourceParent: pointer(`brain-ultra-complete:${hash("source")}`),
    sourceMetadataSha256: "e".repeat(64), neural: { format: "omni-ultra-native-neural-component", version: 1, pointer: pointer("learned-source") },
    memory: { format: "omni-ultra-native-memory-component", version: 1, pointer: pointer("memory-source"), counts: { neurons: 0, assemblies: 0, synapses: 0 } }, previousSha256: null };
  const metadata = { brain_id: "target", runtimeIdentityRebind: { format: "omni-ultra-runtime-identity-rebind", version: 1,
    records: [record], headSha256: hash(canonical(record)) }, [FIELD]: { format: "omni-ultra-execution-identity-provenance", version: 1, proofs: [reference] } };
  await mkdir(join(engine, "origin/ultra-runtime-identities"), { recursive: true });
  await writeFile(join(engine, reference.path), proofText); await writeFile(join(engine, "brain.json"), canonical(metadata));
  return { engine, metadata, reference, proofText };
}

describe("exact native original-execution provenance", () => {
  it("checks Python float lexemes and only enumerates authoritative references", async () => {
    const { engine, metadata, reference } = await fixture();
    await writeFile(join(engine, "origin/ultra-runtime-identities", `${"f".repeat(64)}.json`), "not referenced");
    const files = await collectUltraExecutionIdentityProofs(engine, metadata);
    expect([...files.keys()]).toEqual([reference.path]);
    expect((await readFile(files.get(reference.path)!, "utf8"))).toContain('"nativeFloat":1.0');
    await writeFile(join(engine, reference.path), "changed");
    await expect(collectUltraExecutionIdentityProofs(engine, metadata)).rejects.toThrow();
  });

  it("rejects unbound origins, missing proofs, and a tampered lineage hash", async () => {
    const { engine, metadata, reference } = await fixture();
    const foreign = structuredClone(metadata); foreign[FIELD].proofs[0]!.sourceBrainId = "unrelated";
    expect(() => ultraExecutionIdentityProofReferences(foreign)).toThrow(/unbound/);
    const changed = structuredClone(metadata); changed.runtimeIdentityRebind.headSha256 = "0".repeat(64);
    expect(() => ultraExecutionIdentityProofReferences(changed)).toThrow(/terminate/);
    await rm(join(engine, reference.path));
    await expect(collectUltraExecutionIdentityProofs(engine, metadata)).rejects.toThrow(/ENOENT/);
  });

  it("authenticates original source ancestry without requiring an execution proof file", async () => {
    const { metadata } = await fixture();
    const noProofs = { brain_id: metadata.brain_id, runtimeIdentityRebind: metadata.runtimeIdentityRebind };
    expect(ultraRuntimeIdentityOrigins(noProofs)).toEqual(["source"]);
    expect(ultraExecutionIdentityProofReferences(noProofs)).toEqual([]);
    const changed = structuredClone(noProofs); changed.runtimeIdentityRebind.records[0]!.sourceBrainId = "forged";
    expect(() => ultraRuntimeIdentityOrigins(changed)).toThrow();
  });
});
