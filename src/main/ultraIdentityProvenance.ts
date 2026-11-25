/** Exact metadata-referenced original execution authorship, not a directory scan. */
import { createHash } from "node:crypto";
import { lstat } from "node:fs/promises";
import { join } from "node:path";
import { rewriteNativeJsonValues } from "./nativeJsonValues";
import { ultraPointer } from "./executionCheckpointPortability";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

export const ULTRA_IDENTITY_PROVENANCE_FIELD = "ultra_execution_identity_provenance";
const SHA = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, CHECKPOINT = /^[a-f0-9]{32}$/;
const object = (value: unknown): Record<string, any> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native execution provenance needs a closed object.");
  return value as Record<string, any>;
};
const hash = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
const canonical = (value: unknown): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]` : value && typeof value === "object"
  ? `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}` : JSON.stringify(value);

/** Native proof writers use canonical Python JSON. Preserve 1.0 and exponent
 * lexemes when checking its nested manifest SHA, rather than parse/stringify. */
function objectMemberText(text: string, member: string): string {
  const value = object(JSON.parse(text))[member]; object(value);
  const rewritten = rewriteNativeJsonValues(text, new Map([[JSON.stringify([member]), "null"]]));
  let start = 0, sourceEnd = text.length, rewrittenEnd = rewritten.length;
  while (start < Math.min(sourceEnd, rewrittenEnd) && text[start] === rewritten[start]) start += 1;
  while (sourceEnd > start && rewrittenEnd > start && text[sourceEnd - 1] === rewritten[rewrittenEnd - 1]) { sourceEnd -= 1; rewrittenEnd -= 1; }
  if (rewritten.slice(start, rewrittenEnd) !== "null") throw new Error("Native original manifest cannot be located exactly.");
  return text.slice(start, sourceEnd);
}

export interface UltraIdentityProofReference {
  path: string; sha256: string; sourceBrainId: string; checkpointId: string;
  manifestSha256: string; diagnosticManifestSha256: string;
}
/** Validate runtime ancestry even when there are no retained execution proofs.
 * The caller must bind this metadata to its actual complete parent first.
 */
export function ultraRuntimeIdentityOrigins(raw: unknown): readonly string[] {
  const metadata = object(raw);
  if (metadata.runtimeIdentityRebind == null) return [];
  const lineage = object(metadata.runtimeIdentityRebind);
  if (!ID.test(metadata.brain_id) || Object.keys(lineage).sort().join(",") !== "format,headSha256,records,version" ||
      lineage.format !== "omni-ultra-runtime-identity-rebind" || lineage.version !== 1 || !Array.isArray(lineage.records) || !lineage.records.length) {
    throw new Error("Native execution provenance lacks its authenticated runtime lineage.");
  }
  const origins = new Set<string>();
  let prior: string | undefined, priorSha: string | null = null;
  for (const entry of lineage.records) {
    const record = object(entry);
    if (Object.keys(record).sort().join(",") !== "brainId,memory,neural,previousSha256,sourceBrainId,sourceMetadataSha256,sourceParent" ||
        !ID.test(record.sourceBrainId) || !ID.test(record.brainId) || record.sourceBrainId === record.brainId ||
        !SHA.test(record.sourceMetadataSha256) || record.previousSha256 !== priorSha ||
        prior !== undefined && prior !== record.sourceBrainId) throw new Error("Native provenance lineage has another source identity.");
    const neuralComponent = object(record.neural), memoryComponent = object(record.memory), counts = object(memoryComponent.counts);
    if (Object.keys(neuralComponent).sort().join(",") !== "format,pointer,version" || neuralComponent.format !== "omni-ultra-native-neural-component" || neuralComponent.version !== 1 ||
        Object.keys(memoryComponent).sort().join(",") !== "counts,format,pointer,version" || memoryComponent.format !== "omni-ultra-native-memory-component" || memoryComponent.version !== 1 ||
        Object.keys(counts).sort().join(",") !== "assemblies,neurons,synapses" || Object.values(counts).some(count => !Number.isSafeInteger(count) || Number(count) < 0)) throw new Error("Native lineage has another exact source component closure.");
    const parent = ultraPointer(record.sourceParent), neural = ultraPointer(neuralComponent.pointer), memory = ultraPointer(memoryComponent.pointer);
    if (parent.owner !== `brain-ultra-complete:${hash(record.sourceBrainId)}` || neural.revision !== memory.revision || neural.revision > parent.revision) {
      throw new Error("Native provenance lineage changed its source component frontier.");
    }
    origins.add(record.sourceBrainId); prior = record.brainId; priorSha = hash(canonical(record));
  }
  if (prior !== metadata.brain_id || lineage.headSha256 !== priorSha) throw new Error("Native provenance lineage does not terminate at this runtime.");
  return Object.freeze([...origins]);
}

export function ultraExecutionIdentityProofReferences(raw: unknown): readonly UltraIdentityProofReference[] {
  const metadata = object(raw), declaration = metadata[ULTRA_IDENTITY_PROVENANCE_FIELD];
  if (declaration == null) return [];
  const value = object(declaration);
  if (Object.keys(value).sort().join(",") !== "format,proofs,version" || value.format !== "omni-ultra-execution-identity-provenance" ||
      value.version !== 1 || !Array.isArray(value.proofs) || !value.proofs.length || metadata.runtimeIdentityRebind == null) throw new Error("Native execution provenance lacks its authenticated runtime lineage.");
  const origins = new Set(ultraRuntimeIdentityOrigins(metadata)), paths = new Set<string>();
  for (const entry of value.proofs) {
    const reference = object(entry);
    if (Object.keys(reference).sort().join(",") !== "checkpointId,diagnosticManifestSha256,manifestSha256,path,sha256,sourceBrainId" ||
        !SHA.test(reference.sha256) || reference.path !== `origin/ultra-runtime-identities/${reference.sha256}.json` || paths.has(reference.path) ||
        !origins.has(reference.sourceBrainId) || !CHECKPOINT.test(reference.checkpointId) || !SHA.test(reference.manifestSha256) ||
        !SHA.test(reference.diagnosticManifestSha256)) throw new Error("Native execution provenance includes an unbound or repeated proof.");
    paths.add(reference.path);
  }
  return value.proofs;
}

export async function collectUltraExecutionIdentityProofs(engine: string, raw: unknown,
  options: WholeBrainCatalogReadOptions = {}): Promise<Map<string, string>> {
  const metadata = object(raw), references = ultraExecutionIdentityProofReferences(metadata), files = new Map<string, string>();
  // The input metadata must be the actual already Store-validated parent,
  // not a caller-provided list of origin paths.
  const actual = await readWholeBrainCatalogMetadata(join(engine, "brain.json"), options);
  if (canonical(actual.value) !== canonical(metadata)) throw new Error("Native provenance metadata changed from its authoritative source.");
  await admitWholeBrainCatalogMemory(options, references.length * 4096 + 65536, "native original-execution proof inventory");
  for (const reference of references) {
    options.signal?.throwIfAborted();
    for (const relative of ["origin", "origin/ultra-runtime-identities"]) {
      const info = await lstat(join(engine, relative));
      if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Unsafe native execution provenance ancestor.");
    }
    const path = join(engine, reference.path), source = await readWholeBrainCatalogMetadata(path, options), proof = object(source.value);
    await admitWholeBrainCatalogMemory(options, source.raw.length * 20 + 65536, "native original-execution proof lexemes");
    const manifest = object(proof.manifest), diagnostic = object(proof.diagnosticManifest), text = source.raw.toString("utf8");
    if (hash(source.raw) !== reference.sha256 || Object.keys(proof).sort().join(",") !== "checkpointId,diagnosticManifest,diagnosticManifestSha256,format,manifest,manifestSha256,sourceBrainId,version" ||
        proof.format !== "omni-ultra-original-execution-identity" || proof.version !== 1 || proof.sourceBrainId !== reference.sourceBrainId ||
        proof.checkpointId !== reference.checkpointId || proof.manifestSha256 !== reference.manifestSha256 ||
        proof.diagnosticManifestSha256 !== reference.diagnosticManifestSha256 || hash(objectMemberText(text, "manifest")) !== reference.manifestSha256 ||
        hash(objectMemberText(text, "diagnosticManifest")) !== reference.diagnosticManifestSha256 || manifest.brainId !== reference.sourceBrainId ||
        manifest.checkpointId !== reference.checkpointId || manifest.version !== 3 || manifest.ultraNative !== true ||
        diagnostic.format !== "omni-ultra-core-delta-resume" || diagnostic.version !== 1 || diagnostic.bindingId !== manifest.bindingId ||
        manifest.journal?.manifestSha256 !== reference.diagnosticManifestSha256) throw new Error("Native original execution proof changed its source or byte binding.");
    files.set(reference.path, path);
  }
  if (canonical((await readWholeBrainCatalogMetadata(join(engine, "brain.json"), options)).value) !== canonical(metadata)) {
    throw new Error("Native source parent changed while verifying its original authorship proofs.");
  }
  return files;
}
