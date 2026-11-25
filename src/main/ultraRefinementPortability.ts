/** Closed recovery metadata and derived paths; neither grants live ownership. */
import { createHash } from "node:crypto";
import type { UltraCatalogStatePointer } from "../shared/wholeBrainInspection";

type Row = Record<string, unknown>;
export type UltraRefinementRegionAddress = readonly [string, string];
interface UltraRefinementHeadFields {
  format: "omni-ultra-native-refinement-head";
  brainId: string; regionId: string; ownerScope: string; operationId: string; status: "promoted" | "reverted";
  evidence: UltraCatalogStatePointer; before: UltraCatalogStatePointer; after: UltraCatalogStatePointer;
  beforeSha256: string; afterSha256: string; receipt: Row;
}
export type UltraRefinementHead = UltraRefinementHeadFields &
  ({ version: 1; regionAddress?: never } | { version: 2; regionAddress: UltraRefinementRegionAddress });
const SHA = /^[a-f0-9]{64}$/, ROLES = ["I", "II", "III", "IV", "V", "VI"];
const object = (value: unknown): Row => { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Ultra refinement requires closed metadata."); return value as Row; };
function fields(value: Row, expected: readonly string[]): void { if (Object.keys(value).sort().join(",") !== [...expected].sort().join(",")) throw new Error("Ultra refinement metadata fields differ."); }
function text(value: unknown, limit = Number.MAX_SAFE_INTEGER): string {
  if (typeof value !== "string" || !value || value.includes("\0") || Buffer.byteLength(value) > limit || /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(value)) throw new Error("Ultra refinement identity differs.");
  return value;
}
function digest(value: unknown): void { if (typeof value !== "string" || !SHA.test(value)) throw new Error("Ultra refinement digest differs."); }
function count(value: unknown, minimum = 0): number { if (!Number.isSafeInteger(value) || Number(value) < minimum) throw new Error("Ultra refinement count is not exact."); return Number(value); }
function pointer(value: unknown): UltraCatalogStatePointer {
  const row = object(value); fields(row, ["format", "version", "owner", "generation", "revision", "manifestSha256"]);
  if (row.format !== "omni-ultra-state-pointer" || row.version !== 1 || typeof row.generation !== "string" || !/^gen-[a-f0-9]{32}$/.test(row.generation)) throw new Error("Ultra refinement Store pointer differs.");
  text(row.owner); count(row.revision); digest(row.manifestSha256); return row as unknown as UltraCatalogStatePointer;
}
export function checkedUltraRefinementRegionAddress(value: unknown, originalRegionId?: string): UltraRefinementRegionAddress {
  if (!Array.isArray(value) || value.length !== 2) throw new Error("Ultra refinement region address must be one exact qualified pair.");
  text(value[0], 4096); text(value[1], 4096);
  if (originalRegionId !== undefined && value[1] !== originalRegionId) throw new Error("Ultra refinement region address lost its original cortical region ID.");
  return Object.freeze([value[0], value[1]]) as UltraRefinementRegionAddress;
}
/** Exactly Python ensure_ascii=False compact JSON, not escaped owner-ID JSON. */
export function ultraRefinementStoreRoot(address?: UltraRefinementRegionAddress): string {
  if (address === undefined) return "ultra-refinement";
  const checked = checkedUltraRefinementRegionAddress(address);
  return "ultra-refinement/" + createHash("sha256").update(JSON.stringify(checked), "utf8").digest("hex");
}
function receipt(value: unknown, regionId: string): Row {
  const row = object(value); fields(row, ["format", "version", "regionId", "reason", "currentProjectionAlgebraicallyEquivalent",
    "bitwiseRoundoffEquivalentForAllInputsProven", "empiricallyProbed", "algebraicallyProtected", "removedContacts", "removedLogicalContacts",
    "physicalDiskSpaceReclaimed", "allPossibleKnowledgeProven", "futureLearningEquivalent", "ageOrUseFrequencyEvidence", "allSixRolesChecked", "recoveryStateRetained"]);
  if (row.format !== "omni-ultra-native-connectivity-refinement" || row.version !== 1 || row.regionId !== regionId || row.reason !== "redundancy" || row.currentProjectionAlgebraicallyEquivalent !== true || row.recoveryStateRetained !== true) throw new Error("Ultra refinement receipt differs from its original current-function operation.");
  for (const name of ["bitwiseRoundoffEquivalentForAllInputsProven", "physicalDiskSpaceReclaimed", "allPossibleKnowledgeProven", "futureLearningEquivalent", "ageOrUseFrequencyEvidence"]) if (row[name] !== false) throw new Error("Ultra refinement receipt overstates recovery evidence.");
  if (!Array.isArray(row.removedContacts) || !row.removedContacts.length || count(row.removedLogicalContacts) !== row.removedContacts.length) throw new Error("Ultra refinement removed-contact closure differs.");
  const seen = new Set<string>();
  for (const item of row.removedContacts) {
    if (!Array.isArray(item) || item.length !== 3 || !ROLES.includes(item[0]) || !ROLES.includes(item[1])) throw new Error("Ultra refinement contact address differs.");
    count(item[2]); const key = JSON.stringify(item); if (seen.has(key)) throw new Error("Ultra refinement contact address is duplicated."); seen.add(key);
  }
  if (!Array.isArray(row.empiricallyProbed) || !Array.isArray(row.algebraicallyProtected) || row.allSixRolesChecked !== Boolean(row.empiricallyProbed.length)) throw new Error("Ultra refinement source coverage differs.");
  for (const item of row.empiricallyProbed) { const source = object(item); fields(source, ["sourceId", "sha256", "windows", "tokens"]); text(source.sourceId); digest(source.sha256); count(source.windows, 1); count(source.tokens, 1); }
  for (const item of row.algebraicallyProtected) { const source = object(item); fields(source, ["sourceId", "sha256", "coverageSha256"]); text(source.sourceId); digest(source.sha256); digest(source.coverageSha256); }
  return row;
}
export function checkedUltraRefinementHead(value: unknown): UltraRefinementHead {
  const row = object(value);
  fields(row, ["format", "version", "brainId", "regionId", "ownerScope", "operationId", "status", "before", "after", "evidence", "beforeSha256", "afterSha256", "receipt", ...(row.version === 2 ? ["regionAddress"] : [])]);
  if (row.format !== "omni-ultra-native-refinement-head" || row.version !== 1 && row.version !== 2 || row.status !== "promoted" && row.status !== "reverted") throw new Error("Ultra refinement recovery head differs.");
  for (const name of ["brainId", "regionId", "ownerScope", "operationId"]) text(row[name], 4096);
  const uuid = String(row.operationId).replace(/^urn:uuid:/, "").replace(/^\{|\}$/g, "").replaceAll("-", "");
  if (!/^[a-f0-9]{32}$/i.test(uuid)) throw new Error("Ultra refinement operation ID differs.");
  let previous = -1;
  for (const name of ["evidence", "before", "after"]) { const selected = pointer(row[name]); if (selected.owner !== row.ownerScope || selected.revision <= previous) throw new Error("Ultra refinement recovery scope/order changed."); previous = selected.revision; }
  digest(row.beforeSha256); digest(row.afterSha256); receipt(row.receipt, String(row.regionId));
  if (row.version === 2) checkedUltraRefinementRegionAddress(row.regionAddress, String(row.regionId));
  return structuredClone(row) as unknown as UltraRefinementHead;
}
