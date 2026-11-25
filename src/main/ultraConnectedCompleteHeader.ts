/** Closed metadata shape only. Live/file authority comes from the actual parent reader. */
import { createHash } from "node:crypto";
import { ultraAsciiJson } from "../shared/ultraQualifiedIdentity";
import type { UltraCatalogStatePointer } from "../shared/wholeBrainInspection";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const hash = (value: string): string => createHash("sha256").update(value).digest("hex");
const object = (value: unknown): Row => { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid closed Ultra connected metadata object."); return value as Row; };
const fields = (value: Row, names: string[]): void => { if (Object.keys(value).sort().join(",") !== names.sort().join(",")) throw new Error("Ultra connected metadata fields differ."); };
function text(value: unknown, maximum = 4096): string {
  if (typeof value !== "string" || !value || value.includes("\0") || Buffer.byteLength(value) > maximum || /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(value)) throw new Error("Invalid bounded Ultra connected identity.");
  return value;
}
function sha(value: unknown): string { if (typeof value !== "string" || !SHA.test(value)) throw new Error("Invalid Ultra connected SHA256."); return value; }
function list(value: unknown): unknown[] { if (!Array.isArray(value)) throw new Error("Invalid Ultra connected identity inventory."); return value; }
function canonical(value: unknown): unknown { return Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
  ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value; }
function pointer(value: unknown): UltraCatalogStatePointer {
  const row = object(value); fields(row, ["format", "version", "owner", "generation", "revision", "manifestSha256"]);
  if (row.format !== "omni-ultra-state-pointer" || row.version !== 1 || typeof row.generation !== "string" || !/^gen-[a-f0-9]{32}$/.test(row.generation) || !Number.isSafeInteger(row.revision) || Number(row.revision) < 0) throw new Error("Invalid Ultra connected Store pointer.");
  text(row.owner); sha(row.manifestSha256); return row as unknown as UltraCatalogStatePointer;
}
export interface UltraCompleteParentHeader {
  format: "omni-ultra-complete-brain-state"; version: 1; pointer: UltraCatalogStatePointer; metadataSha256: string;
}
export interface UltraConnectedCurrentParent {
  regionId: string; parentIds: string[]; sourceBrainId: string; sourceEnginePath: string; sourceOriginalParent: UltraCompleteParentHeader; sourceMetadataSha256: string;
  currentBrainId: string; currentEnginePath: string; currentParent: UltraCompleteParentHeader; currentMetadataSha256: string;
}
export interface UltraConnectedCompleteHeader {
  format: "omni-ultra-connected-complete-components"; version: 1;
  ownership: { format: "omni-ultra-connected-ownership"; version: 2; bridgeRegionId: string; sha256: string;
    components: Array<{ regionId: string; parentIds: string[]; completeSha256: string; runtimeSha256: string; nativeOwnerIds: string[]; qualifiedOwnerAddresses: [string, string][] }> };
  neural: { format: "omni-ultra-native-neural-component"; version: 1; pointer: UltraCatalogStatePointer };
  bridge: { nativeIdentity: { format: "omni-ultra-native-construction-identity"; version: 1; constructionOwner: string };
    memory: { format: "omni-ultra-native-memory-component"; version: 1; pointer: UltraCatalogStatePointer; counts: { neurons: number; assemblies: number; synapses: number } } };
  parents: UltraConnectedCurrentParent[];
}
export function componentEnginePath(regionId: string, role: "source" | "current", generation?: string): string {
  text(regionId);
  if (role === "current") {
    if (typeof generation !== "string" || !/^gen-[a-f0-9]{32}$/.test(generation)) throw new Error("Current Ultra components require an immutable parent generation path.");
    return `ultra-connected/${hash(regionId)}/current/${generation}/engine`;
  }
  if (role !== "source" || generation !== undefined) throw new Error("Invalid Ultra connected component engine role.");
  return `ultra-connected/${hash(regionId)}/source/engine`;
}
function parent(value: unknown, brainId: unknown): UltraCompleteParentHeader {
  const row = object(value); fields(row, ["format", "version", "pointer", "metadataSha256"]);
  if (typeof brainId !== "string" || !ID.test(brainId) || row.format !== "omni-ultra-complete-brain-state" || row.version !== 1 || pointer(row.pointer).owner !== "brain-ultra-complete:" + hash(brainId)) throw new Error("Ultra connected child has another complete parent identity.");
  sha(row.metadataSha256); return row as unknown as UltraCompleteParentHeader;
}
export function validateConnectedCompleteHeader(value: unknown, metadataValue?: unknown): UltraConnectedCompleteHeader {
  const row = object(value); fields(row, ["format", "version", "ownership", "neural", "bridge", "parents"]);
  if (row.format !== "omni-ultra-connected-complete-components" || row.version !== 1 || !list(row.parents).length) throw new Error("Invalid explicit Ultra connected complete header.");
  const neural = object(row.neural); fields(neural, ["format", "version", "pointer"]);
  if (neural.format !== "omni-ultra-native-neural-component" || neural.version !== 1) throw new Error("Invalid Ultra connected neural component.");
  const bridge = object(row.bridge); fields(bridge, ["nativeIdentity", "memory"]);
  const identity = object(bridge.nativeIdentity); fields(identity, ["format", "version", "constructionOwner"]);
  if (identity.format !== "omni-ultra-native-construction-identity" || identity.version !== 1 || pointer(neural.pointer).owner !== "brain-ultra:" + hash(text(identity.constructionOwner, 1024))) throw new Error("Ultra connected neural Store has another native namespace.");
  const memory = object(bridge.memory); fields(memory, ["format", "version", "pointer", "counts"]);
  if (memory.format !== "omni-ultra-native-memory-component" || memory.version !== 1) throw new Error("Invalid actual bridge memory component.");
  pointer(memory.pointer); const counts = object(memory.counts); fields(counts, ["neurons", "assemblies", "synapses"]);
  for (const count of Object.values(counts)) if (!Number.isSafeInteger(count) || Number(count) < 0) throw new Error("Invalid actual bridge memory count.");
  const ownership = object(row.ownership); fields(ownership, ["format", "version", "bridgeRegionId", "components", "sha256"]);
  if (ownership.format !== "omni-ultra-connected-ownership" || ownership.version !== 2) throw new Error("Ultra connected complete header needs ownership descriptor2.");
  const { sha256: checksum, ...body } = ownership;
  if (sha(checksum) !== hash(ultraAsciiJson(canonical(body)))) throw new Error("Ultra connected ownership checksum differs.");
  const regionIds = new Set<string>(), ownerAddresses = new Set<string>(); const components: Row[] = [];
  for (const item of list(ownership.components)) {
    const component = object(item); fields(component, ["regionId", "parentIds", "completeSha256", "runtimeSha256", "nativeOwnerIds", "qualifiedOwnerAddresses"]);
    const regionId = text(component.regionId); if (regionIds.has(regionId)) throw new Error("Duplicate Ultra connected region."); regionIds.add(regionId);
    sha(component.completeSha256); sha(component.runtimeSha256); list(component.parentIds).forEach(value => text(value));
    const original = list(component.nativeOwnerIds), qualified = list(component.qualifiedOwnerAddresses);
    if (original.length !== qualified.length) throw new Error("Ultra connected native owner inventory differs.");
    qualified.forEach((address, index) => {
      const pair = list(address);
      if (pair.length !== 2 || pair[1] !== text(original[index]) || ownerAddresses.has(ultraAsciiJson(pair))) throw new Error("Ultra connected learned address lost or duplicated its original native identity.");
      const scope = text(pair[0]);
      if (scope !== regionId) { const nested: unknown = JSON.parse(scope); if (!Array.isArray(nested) || nested.length !== 2 || nested[0] !== regionId || typeof nested[1] !== "string" || !nested[1] || ultraAsciiJson(nested) !== scope) throw new Error("Ultra connected nested learned scope differs."); }
      ownerAddresses.add(ultraAsciiJson(pair));
    });
    if (regionId !== ownership.bridgeRegionId) components.push(component);
  }
  if (!regionIds.has(text(ownership.bridgeRegionId)) || components.length !== list(row.parents).length) throw new Error("Ultra connected parents do not close their actual components.");
  list(row.parents).forEach((item, index) => {
    const record = object(item), component = components[index]!;
    fields(record, ["regionId", "parentIds", "sourceBrainId", "sourceEnginePath", "sourceOriginalParent", "sourceMetadataSha256", "currentBrainId", "currentEnginePath", "currentParent", "currentMetadataSha256"]);
    const parentIds = list(record.parentIds);
    if (record.regionId !== component.regionId || !parentIds.length || new Set(parentIds).size !== parentIds.length || parentIds.some(id => typeof id !== "string" || !ID.test(id)) || JSON.stringify(parentIds) !== JSON.stringify(component.parentIds)) throw new Error("Ultra connected parent order/identity differs.");
    parent(record.sourceOriginalParent, record.sourceBrainId); const current = parent(record.currentParent, record.currentBrainId);
    if (record.sourceBrainId !== record.currentBrainId || !parentIds.includes(record.sourceBrainId) || sha(record.sourceMetadataSha256) !== component.completeSha256 ||
        record.sourceEnginePath !== componentEnginePath(String(record.regionId), "source") || record.currentEnginePath !== componentEnginePath(String(record.regionId), "current", current.pointer.generation)) throw new Error("Ultra connected original/current source or immutable path differs.");
    sha(record.currentMetadataSha256);
  });
  if (metadataValue !== undefined) {
    const metadata = object(metadataValue);
    if (ultraAsciiJson(canonical(metadata.ultra_connected)) !== ultraAsciiJson(canonical(row)) || ultraAsciiJson(canonical(metadata.mutable_state)) !== ultraAsciiJson(canonical(neural)) ||
        ultraAsciiJson(canonical(object(metadata.substrate).persistence)) !== ultraAsciiJson(canonical(memory)) || ultraAsciiJson(canonical(metadata.nativeIdentity)) !== ultraAsciiJson(canonical(identity))) throw new Error("Ultra connected header differs from actual global bridge components.");
  }
  return structuredClone(row) as unknown as UltraConnectedCompleteHeader;
}
