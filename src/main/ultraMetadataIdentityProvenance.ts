/** Selected immutable Stop roots, not additional running/learned parents. */
import { createHash } from "node:crypto";
import { ultraPointer } from "./executionCheckpointPortability";
import { ultraRuntimeIdentityOrigins } from "./ultraIdentityProvenance";
import { canonicalNativeJsonValues } from "./nativeJsonValues";
import { wholeBrainCatalogCanonical as canonical } from "./wholeBrainCatalogPortability";

export const ULTRA_METADATA_IDENTITY_FIELD = "ultra_metadata_identity_provenance";
const PREFIX = "origin/ultra-metadata-publications/", SHA = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const hash = (value: string) => createHash("sha256").update(value).digest("hex");
const object = (value: unknown): Record<string, any> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native metadata identity proof requires a closed object.");
  return value as Record<string, any>;
};
export interface UltraMetadataIdentityProof {
  enginePath: string; sourceBrainId: string; sourceMetadataSha256: string;
  sourceParent: Record<string, any>;
}

export function metadataIdentityRecord(metadata: Record<string, any>, proof: UltraMetadataIdentityProof): Record<string, any> {
  ultraRuntimeIdentityOrigins(metadata);
  const records = metadata.runtimeIdentityRebind?.records;
  const matches = Array.isArray(records) ? records.filter(record => record.sourceBrainId === proof.sourceBrainId &&
    canonical(record.sourceParent) === canonical(proof.sourceParent.pointer) &&
    record.sourceMetadataSha256 === proof.sourceParent.metadataSha256) : [];
  if (matches.length !== 1) throw new Error("Native metadata proof differs from its exact original identity lineage record.");
  return matches[0];
}

export function checkedMetadataIdentityProofs(metadata: Record<string, any>, metadataText?: string): readonly UltraMetadataIdentityProof[] {
  const field = metadata[ULTRA_METADATA_IDENTITY_FIELD];
  if (field === undefined) return [];
  const value = object(field);
  if (Object.keys(value).sort().join(",") !== "format,proofs,version" || value.format !== "omni-ultra-metadata-identity-provenance" ||
      value.version !== 1 || !Array.isArray(value.proofs) || !value.proofs.length) throw new Error("Native metadata identity proof has another closed schema.");
  const seen = new Set<string>();
  const wirePaths = [[ULTRA_METADATA_IDENTITY_FIELD, "version"], ["runtimeIdentityRebind", "version"]];
  const links: Array<{ original: string[]; copied: string[] }> = [];
  for (const [index, raw] of value.proofs.entries()) {
    const proof = object(raw), parent = object(proof.sourceParent);
    if (Object.keys(proof).sort().join(",") !== "enginePath,sourceBrainId,sourceMetadataSha256,sourceParent" ||
        !ID.test(proof.sourceBrainId) || !SHA.test(proof.sourceMetadataSha256) ||
        proof.enginePath !== `${PREFIX}${proof.sourceMetadataSha256}/engine` || seen.has(proof.enginePath) ||
        Object.keys(parent).sort().join(",") !== "format,metadataSha256,pointer,version" ||
        parent.format !== "omni-ultra-complete-brain-state" || parent.version !== 1 || !SHA.test(parent.metadataSha256)) {
      throw new Error("Native metadata identity proof repeats or escapes its selected immutable root.");
    }
    const pointer = ultraPointer(parent.pointer);
    if (pointer.owner !== `brain-ultra-complete:${hash(proof.sourceBrainId)}`) throw new Error("Native metadata proof has another original brain owner.");
    const record = metadataIdentityRecord(metadata, proof as UltraMetadataIdentityProof);
    const path = [ULTRA_METADATA_IDENTITY_FIELD, "proofs", String(index), "sourceParent"];
    const lineageIndex = metadata.runtimeIdentityRebind.records.indexOf(record);
    const original = ["runtimeIdentityRebind", "records", String(lineageIndex)];
    wirePaths.push([...path, "version"], [...path, "pointer", "version"], [...path, "pointer", "revision"],
      [...path, "pointer"], [...original, "sourceParent"]);
    for (const role of ["neural", "memory"]) wirePaths.push([...original, role, "version"],
      [...original, role, "pointer", "version"], [...original, role, "pointer", "revision"]);
    for (const count of ["neurons", "assemblies", "synapses"]) wirePaths.push([...original, "memory", "counts", count]);
    links.push({ original: [...original, "sourceParent"], copied: [...path, "pointer"] });
    seen.add(proof.enginePath);
  }
  if (metadataText !== undefined) {
    // One bounded traversal for the whole proof list, not one full metadata
    // parse for every source/version/count field in a long clone lineage.
    const values = canonicalNativeJsonValues(metadataText, wirePaths);
    for (const path of wirePaths) {
      const name = path.at(-1), encoded = values.get(JSON.stringify(path))!;
      if (name === "version" && encoded !== "1" || ["revision", "neurons", "assemblies", "synapses"].includes(name!) && !/^(?:0|[1-9][0-9]*)$/.test(encoded)) {
        throw new Error("Native metadata proof must retain exact integer protocol tags.");
      }
    }
    for (const link of links) if (values.get(JSON.stringify(link.original)) !== values.get(JSON.stringify(link.copied))) {
      throw new Error("Native metadata proof changed its exact original pointer lexemes.");
    }
  }
  return value.proofs as readonly UltraMetadataIdentityProof[];
}
