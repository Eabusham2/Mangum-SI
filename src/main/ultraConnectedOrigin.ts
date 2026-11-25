/** Native26 immutable merged birth. Verification is metadata-only; explicit
 * portability collection additionally verifies its complete learned closure.
 * Neither path names old core/plasticity/packed16 files.
 */
import { createHash } from "node:crypto";
import { lstat, realpath } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical, admitWholeBrainCatalogMemory,
  type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { readUltraPersistedForestCensus, ultraPersistedCensusSource, assertUltraForestCensusCurrent } from "./ultraPersistedResourceCensus";
import { ultraRuntimeIdentityOrigins } from "./ultraIdentityProvenance";
import { validateConnectedCompleteHeader, type UltraCompleteParentHeader } from "./ultraConnectedCompleteHeader";
import { collectUltraStateFiles } from "./ultraStatePortability";
import { streamFileSha256 } from "./streamingZip";
import { validateUltraConnectedNativeArchitectureDescriptor } from "./ultraConnectedArchitecture";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const fields = ["format", "formatVersion", "brainId", "descriptorSha256", "parameterChecksum", "enginePath", "sourceMetadataSha256", "completeParent", "initialCurriculumRerun", "nativeFormat", "sha256"];
const hash = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
const row = (value: unknown): Row => { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native connected origin requires a closed object."); return value as Row; };
const same = (a: unknown, b: unknown) => wholeBrainCatalogCanonical(a) === wholeBrainCatalogCanonical(b);
function freeze<T>(value: T): T { if (value && typeof value === "object" && !Object.isFrozen(value)) { Object.values(value).forEach(freeze); Object.freeze(value); } return value; }
export interface UltraConnectedOriginMarker {
  format: "omni-ultra-connected-origin"; formatVersion: 1; brainId: string; descriptorSha256: string; parameterChecksum: string;
  enginePath: "ultra-origin/engine"; sourceMetadataSha256: string; completeParent: UltraCompleteParentHeader;
  initialCurriculumRerun: false; nativeFormat: "ultra26"; sha256: string;
}
export type UltraConnectedOriginOptions = WholeBrainCatalogReadOptions & { allowAncestralIdentity?: boolean };
async function directory(path: string): Promise<void> {
  const info = await lstat(path);
  if (!info.isDirectory() || info.isSymbolicLink() || await realpath(path) !== resolve(path)) throw new Error("Native connected origin traverses an unowned directory.");
}
function markerValue(value: unknown): UltraConnectedOriginMarker {
  const marker = row(value);
  if (Object.keys(marker).length !== fields.length || fields.some(key => !Object.hasOwn(marker, key)) ||
      marker.format !== "omni-ultra-connected-origin" || marker.formatVersion !== 1 || marker.nativeFormat !== "ultra26" ||
      marker.enginePath !== "ultra-origin/engine" || marker.initialCurriculumRerun !== false || !ID.test(String(marker.brainId)) ||
      ["descriptorSha256", "parameterChecksum", "sourceMetadataSha256", "sha256"].some(key => !SHA.test(String(marker[key])))) throw new Error("Native connected origin has another exact birth schema.");
  const { sha256, ...body } = marker;
  if (hash(wholeBrainCatalogCanonical(body)) !== sha256) throw new Error("Native connected origin marker checksum differs.");
  return marker as unknown as UltraConnectedOriginMarker;
}

/** Actual complete metadata/parent checks, never a directory/weight scan. */
async function inspect(engine: string, currentBrainId: string, options: UltraConnectedOriginOptions) {
  if (!ID.test(currentBrainId)) throw new Error("Native connected origin needs its current runtime identity.");
  const entry = await lstat(engine);
  if (!entry.isDirectory() || entry.isSymbolicLink()) throw new Error("Native connected origin needs its owned current engine directory.");
  // Resolve the caller's storage root once (macOS /var is a normal alias),
  // then reject symlinks in the actual selected engine/origin components.
  engine = await realpath(engine);
  await directory(engine);
  const currentCensus = await readUltraPersistedForestCensus(engine, currentBrainId, undefined, options);
  const current = ultraPersistedCensusSource(currentCensus).metadata;
  const architecture = validateUltraConnectedNativeArchitectureDescriptor(row(current.config).native_architecture);
  const source = await readWholeBrainCatalogMetadata(join(engine, "ultra-connected-origin.json"), options);
  const marker = markerValue(source.value), currentRegions = row(current.connected_regions);
  if (currentRegions.format !== "omni-ultra-connected-regions" || currentRegions.formatVersion !== 1 || currentRegions.sha256 !== marker.descriptorSha256) throw new Error("Native merged origin differs from its actual selected source regions.");
  if (marker.brainId !== currentBrainId && (!options.allowAncestralIdentity || !ultraRuntimeIdentityOrigins(current).includes(marker.brainId))) throw new Error("Native merged origin author is outside authenticated runtime ancestry.");
  const originParent = join(dirname(engine), "ultra-origin"), originEngine = join(originParent, "engine");
  await directory(originParent); await directory(originEngine);
  const originCensus = await readUltraPersistedForestCensus(originEngine, marker.brainId, undefined, options);
  const origin = ultraPersistedCensusSource(originCensus);
  const originalArchitecture = validateUltraConnectedNativeArchitectureDescriptor(row(origin.metadata.config).native_architecture);
  if (origin.metadataSha256 !== marker.sourceMetadataSha256 || !same(origin.metadata.ultra_state, marker.completeParent) ||
      !same(origin.metadata.nativeIdentity, current.nativeIdentity) || originalArchitecture.sha256 !== architecture.sha256 ||
      !same(origin.metadata.connected_regions, currentRegions) || origin.hostBinding.parameterChecksum !== marker.parameterChecksum) throw new Error("Native connected origin lost its immutable complete parent, construction identity or learned-byte binding.");
  const head = validateConnectedCompleteHeader(origin.metadata.ultra_connected, origin.metadata);
  const after = await readWholeBrainCatalogMetadata(join(engine, "ultra-connected-origin.json"), options);
  if (!source.raw.equals(after.raw)) throw new Error("Native connected origin marker changed during inspection.");
  await assertUltraForestCensusCurrent(currentCensus, options); await assertUltraForestCensusCurrent(originCensus, options);
  return { engine, marker: freeze(structuredClone(marker)), markerSha256: hash(source.raw), originEngine, origin, head,
    currentMetadataSha256: currentCensus.source.metadataSha256 };
}

export async function verifyUltraConnectedOrigin(engine: string, currentBrainId: string,
  options: UltraConnectedOriginOptions = {}): Promise<UltraConnectedOriginMarker> {
  return (await inspect(engine, currentBrainId, options)).marker;
}

export interface UltraConnectedOriginArchive {
  readonly marker: UltraConnectedOriginMarker;
  readonly currentBrainId: string;
  readonly originalBrainId: string;
  readonly currentMetadataSha256: string;
  readonly originEngine: string;
}
interface File { relativePath: string; sourcePath: string; bytes: number; sha256: string }
const issuedArchives = new WeakMap<UltraConnectedOriginArchive, readonly Readonly<File>[]>();

/** Explicit copy/export action only. Ordinary provenance queries use verify. */
export async function collectUltraConnectedOrigin(engine: string, currentBrainId: string,
  options: UltraConnectedOriginOptions = {}): Promise<UltraConnectedOriginArchive> {
  const checked = await inspect(engine, currentBrainId, options);
  const archive = await collectUltraStateFiles(checked.originEngine, checked.marker.brainId, options);
  if (archive.metadataSha256 !== checked.marker.sourceMetadataSha256 || !same(archive.parent, checked.marker.completeParent)) throw new Error("Native immutable birth changed before collection.");
  // The generic complete2 collector owns recursive source/current learned and
  // execution closure. Do not copy a top-level neural-only substitute.
  for (const parent of checked.head.parents) for (const path of [parent.sourceEnginePath, parent.currentEnginePath]) {
    if (!archive.files.has(path + "/brain.json")) throw new Error("Native origin archive lacks its complete recursive source/current dependencies.");
  }
  await admitWholeBrainCatalogMemory(options, 65536 + (archive.files.size + 2) * 1024, "native immutable origin file custody");
  const files: File[] = [];
  const add = async (relativePath: string, sourcePath: string, knownSha?: string) => {
    options.signal?.throwIfAborted(); const info = await lstat(sourcePath);
    if (!info.isFile() || info.isSymbolicLink() || !Number.isSafeInteger(info.size)) throw new Error("Native immutable origin includes an invalid file.");
    files.push({ relativePath, sourcePath, bytes: info.size, sha256: knownSha ?? await streamFileSha256(sourcePath) });
  };
  await add("engine/ultra-connected-origin.json", join(checked.engine, "ultra-connected-origin.json"), checked.markerSha256);
  await add("ultra-origin/engine/brain.json", archive.metadataSourcePath, archive.metadataSha256);
  for (const [path, source] of archive.files) {
    const leaf = basename(path), embedded = /^([a-f0-9]{64})\.bin$/.exec(leaf);
    // Packed leaves were already fully checked by collectUltraStateFiles.
    await add("ultra-origin/engine/" + path, source, embedded?.[1]);
  }
  const result: UltraConnectedOriginArchive = Object.freeze({ marker: checked.marker, currentBrainId, originalBrainId: checked.marker.brainId,
    currentMetadataSha256: checked.currentMetadataSha256, originEngine: checked.originEngine });
  issuedArchives.set(result, Object.freeze(files.map(file => Object.freeze(file)))); return result;
}

/** No caller-supplied list/path/boolean can manufacture portability custody. */
export function* verifiedUltraConnectedOriginFiles(value: UltraConnectedOriginArchive): Iterable<Readonly<File>> {
  const files = issuedArchives.get(value);
  if (!files) throw new Error("Native origin copy requires its exact main-verified archive.");
  yield* files;
}
