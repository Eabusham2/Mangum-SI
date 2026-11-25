/** Native format2 archive scopes, without legacy tensor or packed aliases. */
import { lstat, mkdir, mkdtemp, readFile, realpath } from "node:fs/promises";
import { join } from "node:path";
import { collectUltraStateFiles, isUltraSavedState, safeUltraStatePath, ultraStateFileNames, type NativeUltraStateArchive } from "./ultraStatePortability";
import { copyMutableFileIsolated } from "./mutableFileIsolation";
import { streamFileSha256, type ExtractedZipArchive, type StreamingZipSource } from "./streamingZip";
import { admitWholeBrainCatalogMemory, safeWholeBrainCatalogPath, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { safeNativeExecutionPath } from "./executionCheckpointPortability";
import { collectUltraExecutionIdentityProofs } from "./ultraIdentityProvenance";
import { verifiedUltraConnectedOriginFiles, verifyUltraConnectedOrigin, type UltraConnectedOriginArchive } from "./ultraConnectedOrigin";

const SHA = /^[a-f0-9]{64}$/;
const scopes = ["current", "origin"] as const;
type Scope = typeof scopes[number];
const object = (value: unknown): Record<string, any> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native archive requires a closed object.");
  return value as Record<string, any>;
};
const canonical = (value: unknown): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]` :
  value !== null && typeof value === "object" ? `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}` : JSON.stringify(value);

export interface NativeUltraArchiveDeclaration {
  format: "omni-ultra-native-parent-archive";
  version: 1 | 2;
  currentParent: Readonly<Record<string, unknown>>;
  originParent: Readonly<Record<string, unknown>>;
  references?: { current: Record<string, string>; origin: Record<string, string> };
  immutableBirth?: { format: "omni-ultra-connected-birth-archive"; version: 1;
    enginePath: "ultra-origin/engine"; markerSha256: string };
}
export interface NativeUltraArchiveCapture {
  declaration: NativeUltraArchiveDeclaration;
  archives: Record<Scope, NativeUltraStateArchive>;
  sources: StreamingZipSource[];
}
export interface NativeUltraArchiveView { engine: string; archive: NativeUltraStateArchive; extraFiles: ReadonlyMap<string, string>;
  originLayout: "engine-origin" | "sibling-ultra-origin" }
type Options = WholeBrainCatalogReadOptions & { checkDisk(bytes: number): Promise<void> };

export async function collectNativeUltraArchive(inputs: Record<Scope, { engine: string; metadata: unknown }>,
  options: WholeBrainCatalogReadOptions = {}, connectedOrigin?: UltraConnectedOriginArchive): Promise<NativeUltraArchiveCapture> {
  const archives = {} as Record<Scope, NativeUltraStateArchive>;
  const sources: StreamingZipSource[] = [];
  const connected = object(inputs.current.metadata).ultra_connected !== undefined || object(inputs.origin.metadata).ultra_connected !== undefined;
  if (connected !== (connectedOrigin !== undefined) || connected && scopes.some(scope => object(inputs[scope].metadata).ultra_connected === undefined)) {
    throw new Error("Connected native archives require their actual verified immutable birth, not a legacy origin substitute.");
  }
  const birthFiles = connectedOrigin ? [...verifiedUltraConnectedOriginFiles(connectedOrigin)] : undefined;
  for (const scope of scopes) {
    const input = inputs[scope], metadata = object(input.metadata);
    if (!isUltraSavedState(metadata) || metadata.config?.hardware_tier !== "ultra-workstation" || typeof metadata.brain_id !== "string") {
      throw new Error("A native Ultra archive needs complete native current and origin parents; no legacy conversion was attempted.");
    }
    archives[scope] = await collectUltraStateFiles(input.engine, metadata.brain_id, options);
    for (const relative of ultraStateFileNames(archives[scope])) {
      const generated = archives[scope].generatedFiles?.get(relative);
      sources.push(generated ? { name: `native/${scope}/${relative}`, contents: generated.contents } :
        { name: `native/${scope}/${relative}`, sourcePath: archives[scope].files.get(relative)! });
    }
    for (const [relative, sourcePath] of await collectUltraExecutionIdentityProofs(input.engine, metadata, options)) {
      await admitWholeBrainCatalogMemory(options, 65536 + (sources.length + 1) * 1024, "native archive retained source inventory");
      sources.push({ name: `native-provenance/${scope}/${relative.split("/").at(-1)!}`, sourcePath });
    }
  }
  let immutableBirth: NativeUltraArchiveDeclaration["immutableBirth"];
  if (connectedOrigin) {
    // The generator accepts only the exact main-issued custody object. Reuse
    // its original marker and sibling closure; never recreate birth metadata.
    const files = birthFiles!;
    const marker = files.find(file => file.relativePath === "engine/ultra-connected-origin.json");
    const original = files.find(file => file.relativePath === "ultra-origin/engine/brain.json");
    if (!marker || !original || await realpath(inputs.origin.engine) !== connectedOrigin.originEngine ||
        original.sha256 !== archives.origin.metadataSha256 || connectedOrigin.originalBrainId !== archives.origin.brainId ||
        ![connectedOrigin.currentMetadataSha256, original.sha256].includes(archives.current.metadataSha256) ||
        canonical(archives.origin.parent) !== canonical(connectedOrigin.marker.completeParent)) throw new Error("Native archive birth differs from its exact selected complete parents.");
    const prefix = "ultra-origin/engine/";
    const originalFiles = new Map(files.filter(file => file.relativePath.startsWith(prefix)).map(file => [file.relativePath.slice(prefix.length), file]));
    if (originalFiles.size !== archives.origin.files.size + 1 || [...archives.origin.files].some(([name, path]) => originalFiles.get(name)?.sourcePath !== path)) throw new Error("Native archive sibling birth closure differs from verified file custody.");
    sources.push({ name: "native-birth/ultra-connected-origin.json", sourcePath: marker.sourcePath });
    immutableBirth = { format: "omni-ultra-connected-birth-archive", version: 1, enginePath: "ultra-origin/engine", markerSha256: marker.sha256 };
  }
  return { declaration: { format: "omni-ultra-native-parent-archive", version: connected ? 2 : 1,
    currentParent: archives.current.parent, originParent: archives.origin.parent, ...(immutableBirth ? { immutableBirth } : {}) }, archives, sources };
}

/** Private actual engine views enable the same exact reader and rebind RPC.
 * Extracted archive entries stay unchanged, including local-ref placeholders.
 */
export async function prepareNativeUltraArchiveViews(archive: ExtractedZipArchive, declaration: unknown,
  metadata: Record<Scope, unknown>, mode: unknown, repositoryRoot: string, options: Options): Promise<Record<Scope, NativeUltraArchiveView>> {
  // Import is sealed bundle DATA only. Even a genuine local picker owner
  // supplied by an internal caller cannot salvage missing old backings or
  // make an imported retention token/session an installation-local grant.
  options = { ...options, pendingMediaData: undefined };
  const value = object(declaration);
  const connected = value.version === 2;
  const fields = ["currentParent", "format", "originParent", "version", ...(connected ? ["immutableBirth"] : []), ...(value.references === undefined ? [] : ["references"])];
  if (Object.keys(value).sort().join(",") !== fields.sort().join(",") ||
      value.format !== "omni-ultra-native-parent-archive" || value.version !== 1 && value.version !== 2 ||
      (mode === "referenced-local") !== (value.references !== undefined)) throw new Error("Native archive parent/reference declaration is invalid.");
  const birth = connected ? object(value.immutableBirth) : undefined;
  if (birth && (Object.keys(birth).sort().join(",") !== "enginePath,format,markerSha256,version" || birth.format !== "omni-ultra-connected-birth-archive" || birth.version !== 1 || birth.enginePath !== "ultra-origin/engine" || typeof birth.markerSha256 !== "string" || !SHA.test(birth.markerSha256))) throw new Error("Native archive immutable birth declaration differs.");
  const references = value.references === undefined ? undefined : object(value.references);
  if (references && Object.keys(references).sort().join(",") !== "current,origin") throw new Error("Native local references need both exact scopes.");
  const views = {} as Record<Scope, NativeUltraArchiveView>;
  const ownedRoot = await realpath(archive.root);
  const viewsRoot = await mkdtemp(join(ownedRoot, ".native-engines-"));
  for (const scope of scopes) {
    options.signal?.throwIfAborted();
    const state = object(metadata[scope]);
    if (!isUltraSavedState(state) || state.config?.hardware_tier !== "ultra-workstation" || typeof state.brain_id !== "string" ||
        connected !== (state.ultra_connected !== undefined) ||
        canonical(value[scope === "current" ? "currentParent" : "originParent"]) !== canonical(state.ultra_state)) {
      throw new Error("Native archive declaration differs from its exact current/origin parent.");
    }
    const engine = connected ? join(viewsRoot, ...(scope === "current" ? ["engine"] : ["ultra-origin", "engine"])) : join(viewsRoot, scope);
    await mkdir(engine, { recursive: true });
    const extraFiles = new Map<string, string>();
    const prefix = `native/${scope}/`, declared = [...archive.entries.keys()].filter(name => name.startsWith(prefix));
    const refs = references ? object(references[scope]) : undefined;
    if (!declared.length || refs && (Object.keys(refs).length !== declared.length ||
        Object.keys(refs).some(relative => !archive.entries.has(prefix + relative)))) throw new Error("Native archive local reference inventory is incomplete.");
    for (const name of declared) {
      const relative = name.slice(prefix.length);
      if (!safeUltraStatePath(relative)) throw new Error("Native archive contains an unowned Store path.");
      let source = archive.entries.get(name)!.path, expected: string | undefined;
      if (refs) {
        const sha = refs[relative];
        if (typeof sha !== "string" || !SHA.test(sha) || (await lstat(source)).size !== Buffer.byteLength(`Local content reference ${sha}\n`) ||
            (await readFile(source, "utf8")) !== `Local content reference ${sha}\n`) {
          throw new Error("Native local reference changed from its explicit native file declaration.");
        }
        source = join(repositoryRoot, ".blobs", sha); expected = sha;
        const info = await lstat(source);
        if (!info.isFile() || info.isSymbolicLink() || await streamFileSha256(source) !== sha) throw new Error("A native local reference is unavailable or has changed.");
      }
      const info = await lstat(source);
      await options.checkDisk(info.size);
      await copyMutableFileIsolated(source, join(engine, ...relative.split("/")), expected ? { expectedSha256: expected } : undefined);
    }
    const metadataName = scope === "current" ? "state/engine.json" : "origin/state/engine.json";
    const metadataPath = archive.entries.get(metadataName)?.path;
    if (!metadataPath) throw new Error("Native archive omits its actual source metadata.");
    await options.checkDisk((await lstat(metadataPath)).size);
    await copyMutableFileIsolated(metadataPath, join(engine, "brain.json"));
    const actual = await collectUltraStateFiles(engine, state.brain_id, options);
    const actualNames = new Set(ultraStateFileNames(actual));
    if (declared.length !== actualNames.size || declared.some(name => !actualNames.has(name.slice(prefix.length)))) {
      throw new Error("Native archive namespace differs from its exact committed Store closure.");
    }
    for (const [name, entry] of archive.entries) {
      let relative: string | undefined;
      if (name.startsWith(`catalog/${scope}/`)) {
        relative = name.slice(`catalog/${scope}/`.length);
        if (!safeWholeBrainCatalogPath(relative)) continue; // projection is archive metadata, not an engine file
      } else if (name.startsWith(`execution/${scope}/`)) {
        relative = name.slice(`execution/${scope}/`.length);
        if (!safeNativeExecutionPath(relative)) throw new Error("Unsafe native archived execution path.");
      } else if (name === (scope === "current" ? "conversation/neural-ledger.sqlite3" : "origin/conversation/neural-ledger.sqlite3")) {
        relative = "conversation.sqlite3";
      } else if (name.startsWith(`native-provenance/${scope}/`)) {
        const file = name.slice(`native-provenance/${scope}/`.length);
        if (!/^[a-f0-9]{64}\.json$/.test(file) || await streamFileSha256(entry.path) !== file.slice(0, -5)) throw new Error("Native original authorship proof has changed.");
        relative = `origin/ultra-runtime-identities/${file}`;
      } else if (name.startsWith(`native-aux/${scope}/`)) {
        relative = name.slice(`native-aux/${scope}/`.length);
        if (relative !== "events.sqlite3") throw new Error("Native archive includes an unowned auxiliary file.");
      }
      if (relative) {
        await options.checkDisk((await lstat(entry.path)).size);
        await copyMutableFileIsolated(entry.path, join(engine, ...relative.split("/")));
        extraFiles.set(relative, join(engine, ...relative.split("/")));
      }
    }
    const proofs = await collectUltraExecutionIdentityProofs(engine, state, options);
    const declaredProofs = [...extraFiles.keys()].filter(name => name.startsWith("origin/ultra-runtime-identities/"));
    if (proofs.size !== declaredProofs.length || declaredProofs.some(name => !proofs.has(name))) throw new Error("Native archive contains missing or unreferenced original authorship proofs.");
    views[scope] = { engine: await realpath(engine), archive: actual, extraFiles, originLayout: connected ? "sibling-ultra-origin" : "engine-origin" };
  }
  const birthNames = [...archive.entries.keys()].filter(name => name.startsWith("native-birth/"));
  if (connected) {
    const name = "native-birth/ultra-connected-origin.json", entry = archive.entries.get(name);
    if (birthNames.length !== 1 || !entry || await streamFileSha256(entry.path) !== birth!.markerSha256) throw new Error("Native archive omitted or changed its original immutable birth marker.");
    const marker = join(views.current.engine, "ultra-connected-origin.json");
    await options.checkDisk((await lstat(entry.path)).size);
    await copyMutableFileIsolated(entry.path, marker, { expectedSha256: String(birth!.markerSha256) });
    (views.current.extraFiles as Map<string, string>).set("ultra-connected-origin.json", marker);
    await verifyUltraConnectedOrigin(views.current.engine, String(object(metadata.current).brain_id), { ...options, allowAncestralIdentity: true });
  } else if (birthNames.length) throw new Error("Single native archive cannot acquire an undeclared connected birth.");
  for (const name of archive.entries.keys()) if ((name.startsWith("native/") || name.startsWith("native-provenance/") || name.startsWith("native-aux/") || name.startsWith("native-birth/")) &&
      !/^native\/(?:current|origin)\//.test(name) && !/^native-provenance\/(?:current|origin)\/[a-f0-9]{64}\.json$/.test(name) &&
      !/^native-aux\/(?:current|origin)\/events\.sqlite3$/.test(name) && name !== "native-birth/ultra-connected-origin.json") {
    throw new Error("Native archive contains an undeclared scope.");
  }
  return views;
}
