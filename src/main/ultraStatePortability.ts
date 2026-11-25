/** Exact same-identity Ultra parent/component custody, never legacy tensor aliases.
 * Identity cloning/merging requires a separate complete-parent rebind; copying
 * a cursor or editing only brain.json is deliberately not that operation.
 */
import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdir, open, opendir, readFile, realpath } from "node:fs/promises";
import { dirname, join, relative, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { checkedUltraExecutionState, checkedUltraStore, nativeExecutionFiles, safeNativeExecutionPath, ultraPointer } from "./executionCheckpointPortability";
import { admitWholeBrainCatalogMemory, collectWholeBrainCatalog, collectWholeBrainCatalogLineage, readWholeBrainCatalogMetadata,
  safeWholeBrainCatalogPath, wholeBrainCatalogCanonical, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { copyMutableFileIsolated, writeMutableFileIsolated } from "./mutableFileIsolation";
import { validateConnectedCompleteHeader } from "./ultraConnectedCompleteHeader";
import { collectUltraExecutionIdentityProofs } from "./ultraIdentityProvenance";
import { validateNeuralConversationLedger } from "./neuralConversationIntegrity";
import { sqliteFilename } from "./sqliteFilename";
import { checkedUltraRefinementHead, ultraRefinementStoreRoot } from "./ultraRefinementPortability";
import { connectedExecutionEntries } from "./connectedExecutionPortability";
import { checkedUltraAliasReceipts, checkedUltraNativeResume } from "./ultraConnectedResume";
import { collectUltraIdleSpeechFiles, safeIdleSpeechPath } from "./idleSpeechPortability";
import { metadataPublicationAncestors } from "./ultraMetadataPublication";
import { checkedMetadataIdentityProofs, metadataIdentityRecord } from "./ultraMetadataIdentityProvenance";
import { savedAgentOperationFiles, safeAgentOperationPath } from "./savedAgentOperationFiles";
import { savedToolIntentFiles } from "./savedToolIntents";
import { streamFileSha256 } from "./streamingZip";
import { checkedImaginationAttemptPointer, checkedImaginationStorageData, checkedImaginationNoBackingData, type InheritedImaginationStorageData } from "./ultraInheritedImagination";
import { requireSpillPoolAuthority, type SpillPoolAuthority, type PendingMediaDataFile } from "./spillPoolAuthority";

const SHA = /^[a-f0-9]{64}$/;
const hash = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
const issuedArchives = new WeakMap<NativeUltraStateArchive, { metadataSourcePath: string; metadataSha256: string;
  brainId: string; files: ReadonlyMap<string, string>; children: readonly NativeUltraStateArchive[];
  generated: ReadonlyMap<string, NativeUltraGeneratedDataFile>; pending: readonly PendingImaginationCensus[]; sensitiveImaginationData: boolean }>();
const issuedGeneratedData = new WeakMap<NativeUltraGeneratedDataFile, { contents: Uint8Array; bytes: number; sha256: string }>();
type FileIdentity = readonly [bigint, bigint, bigint, bigint, bigint, bigint];
type PendingImaginationCensus = { engine: string; options: WholeBrainCatalogReadOptions;
  directories: Array<{ path: string; identity: FileIdentity; membership: boolean }>;
  missing: string[]; files: Array<{ relative: string; path: string; identity: FileIdentity; sha256: string }>;
  external?: { authority: SpillPoolAuthority; files: readonly PendingMediaDataFile[] };
  generated?: ReadonlyMap<string, NativeUltraGeneratedDataFile> };
const pendingMediaName = /^(?:[a-f0-9]{32}|[a-f0-9]{64})\.(?:png|wav|mp4)$/;
const pendingMediaTemporary = /^\.(?:[a-f0-9]{32}|[a-f0-9]{64})\.(?:png|wav|mp4)\.[a-f0-9]{32}\.tmp$/;
const fileIdentity = (value: { dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint; nlink: bigint }): FileIdentity =>
  [value.dev, value.ino, value.size, value.mtimeNs, value.ctimeNs, value.nlink];
const sameFileIdentity = (left: FileIdentity, right: FileIdentity): boolean => left.every((value, index) => value === right[index]);

/** DATA policy only; it is not an anonymizer or an inherited execution grant. */
export function hasInheritedImaginationData(metadata: unknown): boolean {
  return connectedExecutionEntries(metadata).some(entry => entry.ultraNativeResume?.version === 4 &&
    (entry.ultraNativeResume.imaginationChoices.length > 0 || entry.ultraNativeResume.imaginationIntents.length > 0));
}

export function requireUnsanitizedInheritedImaginationArchive(source: NativeUltraStateArchive, savedInstance: unknown): void {
  const issued = issuedArchives.get(source);
  if (!issued) throw new Error("Inherited media policy needs its actual main-issued DATA archive inventory.");
  if (!issued.sensitiveImaginationData) return;
  if (!savedInstance || typeof savedInstance !== "object" || Array.isArray(savedInstance) ||
      Object.keys(savedInstance).sort().join(",") !== "content,version" ||
      (savedInstance as Record<string, unknown>).version !== 1 ||
      (savedInstance as Record<string, unknown>).content !== "unsanitized") {
    throw new Error("Inherited cue/intent/pending-media DATA requires an explicit unsanitized saved-instance contract; no sanitized projection was manufactured.");
  }
}

function safePendingImaginationPath(value: string): boolean {
  const match = /^inherited-imagination\/[a-f0-9]{64}\/[a-f0-9]{32}\/(.+)$/.exec(value);
  if (!match) return false;
  return match[1] === "result.json" || match[1] === "pending-files.jsonl" ||
    /^pending-no-backing\.[a-f0-9]{64}\.json$/.test(match[1]!) ||
    /^intermediates\/(?:0|[1-9][0-9]*)\.activity$/.test(match[1]!) ||
    match[1]!.startsWith("artifacts/") && (pendingMediaName.test(match[1]!.slice(10)) || pendingMediaTemporary.test(match[1]!.slice(10)));
}
function object(value: unknown): Record<string, any> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Ultra saved state requires a closed object.");
  return value as Record<string, any>;
}

export function isUltraSavedState(value: unknown): boolean {
  return !!value && typeof value === "object" && !Array.isArray(value) &&
    object(value).ultra_state?.format === "omni-ultra-complete-brain-state";
}

export function safeUltraStatePath(value: string): boolean {
  const proof = /^origin\/ultra-metadata-publications\/[a-f0-9]{64}\/engine\/(.+)$/.exec(value);
  if (proof) return safeUltraStatePath(proof[1]!) || proof[1] === "brain.json" || proof[1] === "conversation.sqlite3" ||
    proof[1] === "events.sqlite3" || /^origin\/ultra-runtime-identities\/[a-f0-9]{64}\.json$/.test(proof[1]!) ||
    safeWholeBrainCatalogPath(proof[1]!) || safeNativeExecutionPath(proof[1]!) || safeAgentOperationPath(proof[1]!) ||
    /^operational-tool-intents\/[a-f0-9-]{36}\.json$/i.test(proof[1]!);
  const child = /^ultra-connected\/[a-f0-9]{64}\/(?:source|current\/gen-[a-f0-9]{32})\/engine\/(.+)$/.exec(value);
  if (child) return safeUltraStatePath(child[1]!) || child[1] === "brain.json" ||
    child[1] === "conversation.sqlite3" || child[1] === "events.sqlite3" ||
    /^origin\/ultra-runtime-identities\/[a-f0-9]{64}\.json$/.test(child[1]!) ||
    safeWholeBrainCatalogPath(child[1]!) || safeNativeExecutionPath(child[1]!) || safeAgentOperationPath(child[1]!) ||
    /^operational-tool-intents\/[a-f0-9-]{36}\.json$/i.test(child[1]!);
  return safeIdleSpeechPath(value) || /^connected-executions\/[a-f0-9]{64}\/result\.json$/.test(value) ||
    safePendingImaginationPath(value) ||
    /^ultra-state\/(?:host|neural|memory)\/OWNER\.json$/.test(value) ||
    /^ultra-state\/(?:host|neural|memory)\/gen-[a-f0-9]{32}\/(?:generation\.json|manifest\.json|blobs\/[a-f0-9]{64}\.bin)$/.test(value) ||
    /^ultra-refinement\/(?:[a-f0-9]{64}\/)?(?:OWNER\.json|gen-[a-f0-9]{32}\/(?:generation\.json|manifest\.json|blobs\/[a-f0-9]{64}\.bin))$/.test(value);
}

async function ownedDirectory(path: string): Promise<void> {
  const info = await lstat(path);
  if (!info.isDirectory() || info.isSymbolicLink() || await realpath(path) !== resolve(path)) {
    throw new Error("Ultra component engine traverses an unowned directory.");
  }
}

async function ownedChildEngine(engine: string, relative: string): Promise<string> {
  let path = engine;
  for (const part of relative.split("/")) { path = join(path, part); await ownedDirectory(path); }
  return path;
}

async function assertArchiveSourceCurrent(source: NativeUltraStateArchive): Promise<void> {
  const issued = issuedArchives.get(source), before = source.sourceBefore;
  if (!issued) throw new Error("Ultra source has no exact inventory custody.");
  requireGeneratedArchiveData(source, issued.generated);
  const after = await lstat(source.metadataSourcePath, { bigint: true });
  if (!after.isFile() || after.isSymbolicLink() || before.device !== after.dev || before.inode !== after.ino ||
      before.bytes !== after.size || before.modified !== after.mtimeNs || hash(await readFile(source.metadataSourcePath)) !== source.metadataSha256) {
    throw new Error("Ultra authoritative component parent changed during archive capture.");
  }
  for (const child of issued.children) await assertArchiveSourceCurrent(child);
  for (const census of issued.pending) await verifyPendingImaginationCensus(census);
}

async function requirePendingDirectories(census: PendingImaginationCensus): Promise<void> {
  for (const row of census.directories) {
    const current = await lstat(row.path, { bigint: true });
    const identity = fileIdentity(current);
    if (!current.isDirectory() || current.isSymbolicLink() || identity[0] !== row.identity[0] || identity[1] !== row.identity[1] ||
        row.membership && !sameFileIdentity(identity, row.identity) ||
        await realpath(row.path) !== resolve(row.path)) throw new Error("Declared pending-media directory changed during DATA capture.");
  }
  for (const path of census.missing) {
    try { await lstat(path); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") continue; throw error; }
    throw new Error("Declared pending-media namespace changed after its empty/absent DATA census.");
  }
}

async function hashPendingImaginationFile(census: PendingImaginationCensus, path: string, expected?: FileIdentity): Promise<{ identity: FileIdentity; sha256: string }> {
  const before = await lstat(path, { bigint: true }), identity = fileIdentity(before);
  if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1n || before.size < 0n || before.size > BigInt(Number.MAX_SAFE_INTEGER) ||
      expected && !sameFileIdentity(identity, expected)) throw new Error("Pending media DATA is not its exact unaliased regular file.");
  await admitWholeBrainCatalogMemory(census.options, 196608, "pending media bounded hash scratch");
  await requirePendingDirectories(census);
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    if (!sameFileIdentity(fileIdentity(await file.stat({ bigint: true })), identity)) throw new Error("Pending media file changed before its admitted read.");
    const scratch = Buffer.alloc(65536), digest = createHash("sha256"); let offset = 0;
    while (offset < Number(before.size)) {
      census.options.signal?.throwIfAborted();
      const read = await file.read(scratch, 0, Math.min(65536, Number(before.size) - offset), offset);
      if (!read.bytesRead) throw new Error("Pending media file ended before its exact census extent.");
      digest.update(scratch.subarray(0, read.bytesRead)); offset += read.bytesRead;
    }
    await requirePendingDirectories(census);
    if (!sameFileIdentity(fileIdentity(await file.stat({ bigint: true })), identity) ||
        !sameFileIdentity(fileIdentity(await lstat(path, { bigint: true })), identity)) throw new Error("Pending media DATA changed during bounded hashing.");
    return { identity, sha256: digest.digest("hex") };
  } finally { await file.close(); }
}

async function pendingStorageData(census: PendingImaginationCensus, directory: string, attempt: unknown): Promise<ReadonlyMap<number, Readonly<InheritedImaginationStorageData>>> {
  const rows = new Map<number, Readonly<InheritedImaginationStorageData>>(), path = join(directory, "pending-files.jsonl");
  let before;
  try { before = await lstat(path, { bigint: true }); }
  catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return rows; throw error; }
  if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1n || before.size < 0n || before.size > BigInt(Number.MAX_SAFE_INTEGER))
    throw new Error("Pending storage DATA descriptor is not its original unaliased file.");
  const identity = fileIdentity(before);
  const input = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  const current = async (): Promise<void> => {
    await requirePendingDirectories(census);
    if (!sameFileIdentity(fileIdentity(await input.stat({ bigint: true })), identity) ||
        !sameFileIdentity(fileIdentity(await lstat(path, { bigint: true })), identity))
      throw new Error("Pending storage DATA changed during bounded parsing.");
  };
  try {
    await current();
    const scratch = Buffer.alloc(65536), order = { planned: 0, reserved: 1, bound: 2, retired: 3 };
    let offset = 0, pending: Buffer = Buffer.alloc(0);
    while (offset < Number(before.size)) {
      census.options.signal?.throwIfAborted();
      const result = await input.read(scratch, 0, Math.min(scratch.length, Number(before.size) - offset), offset);
      if (!result.bytesRead) throw new Error("Pending storage DATA ended before its original extent.");
      offset += result.bytesRead;
      const block = scratch.subarray(0, result.bytesRead); let start = 0;
      for (;;) {
        const newline = block.indexOf(10, start);
        const end = newline < 0 ? block.length : newline;
        const size = pending.length + end - start;
        if (size > 65536) throw new Error("Closed pending storage DATA row exceeds its bounded schema workspace.");
        if (newline < 0) { pending = Buffer.concat([pending, block.subarray(start)]); break; }
        await admitWholeBrainCatalogMemory(census.options, 196608 + size * 24 + rows.size * 4096, "pending media closed DATA row parsing");
        await current();
        const line = Buffer.concat([pending, block.subarray(start, end)]);
        const value = checkedImaginationStorageData(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(line)), attempt);
        const previous = rows.get(value.ordinal);
        if (!previous && value.state !== "planned") throw new Error("Pending storage DATA lost its original preallocation declaration.");
        if (previous && (previous.role !== value.role || previous.logicalPath !== value.logicalPath || order[value.state] < order[previous.state]))
          throw new Error("Pending storage DATA changed its original ordinal/role.");
        await admitWholeBrainCatalogMemory(census.options, 196608 + (rows.size + 1) * 4096, "pending media retained storage DATA rows");
        await current();
        rows.set(value.ordinal, value); pending = Buffer.alloc(0); start = newline + 1;
      }
    }
    await current(); // Partial final bytes remain in the raw archive, never a completed step/grant.
    return rows;
  } finally { await input.close(); }
}

/** Internal FILE-DATA validation only; never issues archive or execution custody. */
export async function verifyPendingImaginationCensus(census: PendingImaginationCensus): Promise<void> {
  await requirePendingDirectories(census);
  for (const file of census.files) {
    const current = await hashPendingImaginationFile(census, file.path, file.identity);
    if (current.sha256 !== file.sha256) throw new Error("Pending media DATA bytes changed after the original census.");
  }
  if (census.external) await requireSpillPoolAuthority(census.external.authority).requirePendingMediaDataFiles(census.external.files, census.options);
  await requirePendingDirectories(census);
}

/** Internal FILE-DATA reader; the enclosing archive still requires its own issuer. */
export async function collectPendingImaginationNamespace(engine: string, attempt: unknown, files: Map<string, string>,
  options: WholeBrainCatalogReadOptions): Promise<PendingImaginationCensus> {
  const record = checkedImaginationAttemptPointer(attempt).record;
  const namespace = `inherited-imagination/${record.rootExecutionId}/${record.rootActionId}`;
  const census: PendingImaginationCensus = { engine, options, directories: [], missing: [], files: [] };
  await admitWholeBrainCatalogMemory(options, 196608, "pending media namespace census");
  const captureDirectory = async (path: string, membership = false): Promise<boolean> => {
    await requirePendingDirectories(census);
    let value;
    try { value = await lstat(path, { bigint: true }); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") { census.missing.push(path); return false; } throw error; }
    if (!value.isDirectory() || value.isSymbolicLink() || await realpath(path) !== resolve(path)) throw new Error("Pending media namespace traverses an unowned/reparse directory.");
    await admitWholeBrainCatalogMemory(options, 196608 + (census.directories.length + census.files.length + 1) * 4096, "pending media retained census descriptors");
    await requirePendingDirectories(census);
    census.directories.push({ path, identity: fileIdentity(value), membership });
    await requirePendingDirectories(census);
    return true;
  };
  if (!await captureDirectory(engine)) throw new Error("Pending media lost its actual selected engine.");
  let directory = engine;
  const components = namespace.split("/");
  for (const [index, part] of components.entries()) {
    directory = join(directory, part);
    if (!await captureDirectory(directory, index === components.length - 1)) return census;
  }
  const storage = await pendingStorageData(census, directory, attempt);
  const logical = new Set([...storage.values()].flatMap(value => value.logicalPath === null ? [] : [value.logicalPath]));
  const walk = async (path: string, kind: "root" | "artifacts" | "intermediates"): Promise<void> => {
    await requirePendingDirectories(census);
    for await (const entry of await opendir(path, { bufferSize: 1 })) {
      options.signal?.throwIfAborted();
      const child = join(path, entry.name), name = relative(engine, child).split("\\").join("/");
      if (kind === "root" && (entry.name === "artifacts" || entry.name === "intermediates")) {
        if (!await captureDirectory(child, true)) throw new Error("Pending media artifact directory disappeared during census.");
        await walk(child, entry.name); continue;
      }
      if (!safePendingImaginationPath(name) || kind === "intermediates" && !logical.has(`intermediates/${entry.name}`) ||
          entry.isSymbolicLink() || entry.isDirectory() || !entry.isFile()) throw new Error("Unknown/reparse/special file in the declared pending-media namespace.");
      await admitWholeBrainCatalogMemory(options, 196608 + (census.directories.length + census.files.length + files.size + 1) * 4096,
        "pending media retained file descriptors");
      await requirePendingDirectories(census);
      const checked = await hashPendingImaginationFile(census, child);
      census.files.push({ relative: name, path: child, ...checked });
      files.set(name, child);
    }
    await requirePendingDirectories(census);
  };
  await walk(directory, "root");
  const storageFile = census.files.find(file => file.relative === `${namespace}/pending-files.jsonl`);
  const noBacking = new Set<string>();
  for (const file of census.files.filter(file => /^pending-no-backing\.[a-f0-9]{64}\.json$/.test(relative(directory, file.path)))) {
    if (relative(directory, file.path) !== `pending-no-backing.${file.sha256}.json`) throw new Error("Pending no-backing DATA changed its own content address.");
    await admitWholeBrainCatalogMemory(options, 196608 + Number(file.identity[2]) * 24 + storage.size * 4096, "pending media no-backing snapshot parsing");
    await requirePendingDirectories(census);
    const snapshot = await readWholeBrainCatalogMetadata(file.path, options, { bytes: Number(file.identity[2]), sha256: file.sha256 });
    const value = checkedImaginationNoBackingData(snapshot.value, attempt, storage);
    if (storageFile && value.storageDataSha256 === storageFile.sha256) {
      for (const entry of value.entries) {
        if (storage.get(entry.ordinal)?.state !== "reserved") throw new Error("No-backing DATA cannot replace a bound/unknown original backing.");
        noBacking.add(entry.logicalPath);
      }
    } // Historical companion DATA remains preserved, never current permission.
  }
  const localLogical = new Set(census.files.map(file => file.relative.slice(namespace.length + 1)));
  for (const name of noBacking) localLogical.add(name);
  const missingStorage = [...storage.values()].filter(value => value.logicalPath !== null && !localLogical.has(value.logicalPath));
  if (missingStorage.length && options.pendingMediaData) {
    const authority = requireSpillPoolAuthority(options.pendingMediaData);
    const external = await authority.pendingMediaDataFiles(engine, attempt, storage, localLogical, options);
    census.external = { authority, files: external }; // Includes actual prepared/no-backing witnesses, even when files.length=0.
    await requirePendingDirectories(census);
    for (const file of external) {
      if (files.has(file.relativePath)) throw new Error("Pending media external DATA collides with its original namespace inventory.");
      files.set(file.relativePath, file.path);
    }
    const absent = await authority.pendingMediaNoBacking(external, options);
    if (absent.length) {
      if (!storageFile || absent.some(entry => storage.get(entry.ordinal)?.state !== "reserved"))
        throw new Error("Pending no-backing snapshot has no exact original reserved descriptor bytes.");
      const value = checkedImaginationNoBackingData({ format: "omni-ultra-native-media-no-backing", version: 1,
        operationId: record.operationId, intentSha256: record.intentSha256, storageDataSha256: storageFile.sha256, entries: absent }, attempt, storage);
      await admitWholeBrainCatalogMemory(options, 196608 + absent.length * 4096, "pending media generated no-backing DATA");
      await authority.requirePendingMediaDataFiles(external, options); await requirePendingDirectories(census);
      const contents = Buffer.from(wholeBrainCatalogCanonical(value) + "\n", "utf8"), sha256 = hash(contents);
      const entry = Object.freeze({ contents, bytes: contents.length, sha256 });
      issuedGeneratedData.set(entry, { contents, bytes: entry.bytes, sha256 });
      census.generated = new Map([[`${namespace}/pending-no-backing.${sha256}.json`, entry]]);
    }
  } else if (missingStorage.some(value => value.state === "reserved" || value.state === "bound")) {
    throw new Error("Pending external media awaits its current installation-local DATA read authority; no old grant was imported.");
  }
  await verifyPendingImaginationCensus(census);
  return census;
}

/** These are frozen child engine snapshots, not live original SQLite owners. */
async function collectChildAuxiliary(engine: string, metadata: Record<string, any>, files: Map<string, string>,
  options: WholeBrainCatalogReadOptions): Promise<void> {
  // Immutable child/origin snapshots retain pending outcomes as passive data;
  // their original intents are hash-bound prerequisites, never new approvals.
  for (const [name, path] of await savedToolIntentFiles(engine)) files.set(`operational-tool-intents/${name}`, path);
  for (const [path, source] of await savedAgentOperationFiles(engine, options)) files.set(path, source);
  const catalog = await collectWholeBrainCatalog(engine, metadata, options);
  const lineage = await collectWholeBrainCatalogLineage(engine, metadata, options);
  for (const file of [...(catalog?.files.values() ?? []), ...lineage.files.values()]) {
    if (!file.sourcePath) throw new Error("Ultra child catalog has no immutable physical source.");
    files.set(file.relativePath, file.sourcePath);
  }
  for (const [path, source] of await collectUltraExecutionIdentityProofs(engine, metadata, options)) files.set(path, source);
  options.signal?.throwIfAborted();
  const execution = await nativeExecutionFiles(engine, metadata.brain_id);
  options.signal?.throwIfAborted();
  for (const [path, source] of execution.files) files.set(path, source);
  for (const name of ["conversation.sqlite3", "events.sqlite3"]) {
    const path = join(engine, name);
    let before;
    try { before = await lstat(path, { bigint: true }); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT" || name === "conversation.sqlite3" && metadata.conversation !== undefined) throw error;
      continue;
    }
    if (!before.isFile() || before.isSymbolicLink()) throw new Error("Ultra child SQL state is not an immutable regular file.");
    if (name === "conversation.sqlite3") validateNeuralConversationLedger(path, metadata.brain_id, metadata);
    else {
      const database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
      try { if (database.prepare("PRAGMA quick_check").get()?.quick_check !== "ok") throw new Error("Ultra child event state failed SQLite integrity."); }
      finally { database.close(); }
    }
    const after = await lstat(path, { bigint: true });
    if (before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs) {
      throw new Error("Ultra immutable child SQL state changed during validation.");
    }
    files.set(name, path);
  }
}

export interface NativeUltraStateArchive {
  brainId: string;
  metadataSha256: string;
  metadataSourcePath: string;
  files: ReadonlyMap<string, string>;
  /** Derived sealed snapshot DATA only; no invented physical source path. */
  generatedFiles?: ReadonlyMap<string, NativeUltraGeneratedDataFile>;
  /** Complete authoritative parent; child CURRENT convenience files are omitted. */
  parent: Readonly<Record<string, unknown>>;
  sourceBefore: Readonly<{ device: bigint; inode: bigint; bytes: bigint; modified: bigint }>;
}

export interface NativeUltraGeneratedDataFile { readonly contents: Uint8Array; readonly bytes: number; readonly sha256: string; }

function requireGeneratedArchiveData(source: NativeUltraStateArchive, expected: ReadonlyMap<string, NativeUltraGeneratedDataFile>): void {
  if ((source.generatedFiles?.size ?? 0) !== expected.size) throw new Error("Ultra generated snapshot DATA inventory changed.");
  for (const [name, entry] of expected) {
    const issued = issuedGeneratedData.get(entry);
    if (source.generatedFiles?.get(name) !== entry || !issued || entry.contents !== issued.contents || entry.bytes !== issued.bytes ||
        entry.sha256 !== issued.sha256 || entry.contents.byteLength !== issued.bytes || hash(entry.contents) !== issued.sha256)
      throw new Error("Ultra generated snapshot DATA lost its original admitted bytes/seal.");
  }
}

/** Exact physical + derived DATA namespace of an actually issued archive. */
export function* ultraStateFileNames(source: NativeUltraStateArchive): IterableIterator<string> {
  const issued = issuedArchives.get(source);
  if (!issued || issued.files.size !== source.files.size || [...issued.files].some(([name, path]) => source.files.get(name) !== path))
    throw new Error("Ultra file names require the unchanged actual archive inventory.");
  requireGeneratedArchiveData(source, issued.generated);
  yield* issued.files.keys(); yield* issued.generated.keys();
}

function pendingArchiveFile(source: NativeUltraStateArchive, name: string): PendingMediaDataFile | undefined {
  const issued = issuedArchives.get(source);
  if (!issued || issued.metadataSourcePath !== source.metadataSourcePath || issued.metadataSha256 !== source.metadataSha256 ||
      issued.brainId !== source.brainId || issued.files.get(name) !== source.files.get(name))
    throw new Error("Pending media copy needs its unchanged actual archive inventory.");
  const engine = dirname(source.metadataSourcePath);
  for (const census of issued.pending) {
    const prefix = relative(engine, census.engine).split("\\").join("/");
    for (const file of census.external?.files ?? []) {
      if (name === (prefix ? `${prefix}/` : "") + file.relativePath && source.files.get(name) === file.path) return file;
    }
  }
  for (const child of issued.children) {
    const prefix = relative(engine, dirname(child.metadataSourcePath)).split("\\").join("/") + "/";
    if (name.startsWith(prefix)) return pendingArchiveFile(child, name.slice(prefix.length));
  }
  return undefined;
}

/** Actual issued archive + current local read actor at the real copy boundary. */
export async function copyUltraStateFile(source: NativeUltraStateArchive, name: string, target: string,
  options: WholeBrainCatalogReadOptions & { checkDisk(bytes: number): Promise<void> }): Promise<void> {
  const issued = issuedArchives.get(source);
  if (!issued || !safeUltraStatePath(name) || !source.files.has(name) && !issued.generated.has(name)) throw new Error("Ultra copy is outside its exact selected inventory.");
  requireGeneratedArchiveData(source, issued.generated);
  const generated = issued.generated.get(name);
  if (generated) {
    await options.checkDisk(generated.bytes);
    await admitWholeBrainCatalogMemory(options, 196608 + generated.bytes * 3, "pending media snapshot DATA materialization");
    await assertArchiveSourceCurrent(source);
    await writeMutableFileIsolated(target, generated.contents);
    if ((await lstat(target)).size !== generated.bytes || await streamFileSha256(target) !== generated.sha256)
      throw new Error("Generated pending DATA changed during actual private staging.");
    await assertArchiveSourceCurrent(source);
    return;
  }
  const pending = pendingArchiveFile(source, name);
  await mkdir(dirname(target), { recursive: true });
  if (pending) {
    await assertArchiveSourceCurrent(source);
    await pending.copyTo(target, options);
    await assertArchiveSourceCurrent(source);
  } else {
    const path = source.files.get(name)!;
    await options.checkDisk((await lstat(path)).size);
    await copyMutableFileIsolated(path, target);
  }
}

/** Validate native queue links against issued exact recursive complete sources.
 * The native files already live in those SOURCE/CURRENT closures, not copied
 * aliases containing legacy core/plasticity files. Only declared results add
 * root-local files. No renderer flag can manufacture a selected source.
 */
async function collectNativeQueueFiles(engine: string, metadata: Record<string, any>, metadataSha256: string,
  children: readonly NativeUltraStateArchive[], files: Map<string, string>, options: WholeBrainCatalogReadOptions,
  pending: PendingImaginationCensus[]): Promise<void> {
  const entries = connectedExecutionEntries(metadata);
  if (!entries.length) return;
  if (metadata.ultra_connected === undefined) throw new Error("Native inherited queue has no exact connected complete source forest.");
  type Source = { engine: string; metadata: Record<string, any>; sha256: string };
  const sources = new Map<string, Source>();
  const visit = async (child: NativeUltraStateArchive): Promise<void> => {
    const issued = issuedArchives.get(child);
    if (!issued) throw new Error("Native inherited cursor source has no main-issued complete custody.");
    await assertArchiveSourceCurrent(child);
    const path = join(child.metadataSourcePath, ".."), key = resolve(path);
    const raw = await readWholeBrainCatalogMetadata(child.metadataSourcePath, options,
      { bytes: Number(child.sourceBefore.bytes), sha256: child.metadataSha256 });
    if (hash(raw.raw) !== child.metadataSha256 || sources.has(key)) throw new Error("Native inherited source identity is changed or duplicated.");
    sources.set(key, { engine: path, metadata: object(raw.value), sha256: child.metadataSha256 });
    for (const nested of issued.children) await visit(nested);
  };
  for (const child of children) await visit(child);
  const root: Source = { engine, metadata, sha256: metadataSha256 };
  const logicalResult = (source: Source, value: string): string | undefined =>
    value.startsWith("engine/") ? resolve(source.engine, value.slice(7)) : undefined;
  const completionPath = (source: Source, entry: Record<string, any>, depth = 0): string => {
    if (depth > 128) throw new Error("Native inherited completion exceeds its closed lineage depth.");
    const local = `engine/connected-executions/${entry.id}/result.json`;
    if (entry.completion.resultPath === local) return join(source.engine, "connected-executions", entry.id, "result.json");
    // An adopted completed turn keeps its original receipt and author. Only
    // the exact immediate ORIGINAL parent queue can attest that older path.
    const declaration = source.metadata.ultra_connected?.parents?.find((parent: Record<string, any>) => parent.regionId === entry.regionPath[0]);
    const parent = declaration && sources.get(resolve(source.engine, declaration.sourceEnginePath));
    const lineage = entry.lineage, last = lineage.at(-1);
    const prior = parent && connectedExecutionEntries(parent.metadata).find(item => item.id === last?.executionId && ["complete", "stopped"].includes(item.status));
    if (!parent || !last || last.parentId !== parent.metadata.brain_id || !prior ||
        entry.completion.sha256 !== prior.completion.sha256 || entry.completion.turnId !== prior.completion.turnId ||
        wholeBrainCatalogCanonical(lineage.slice(0, -1)) !== wholeBrainCatalogCanonical(prior.lineage) ||
        logicalResult(source, entry.completion.resultPath) === undefined ||
        logicalResult(source, entry.completion.resultPath) !== logicalResult(parent, prior.completion.resultPath)) {
      throw new Error("Native inherited result is neither canonical engine-owned nor its exact preserved ORIGINAL completion.");
    }
    return completionPath(parent, prior, depth + 1);
  };
  const selected = (entry: Record<string, any>, resumed: boolean): Source => {
    const logical = resumed ? entry.resumeEnginePath : entry.sourceEnginePath;
    if (typeof logical !== "string" || logical !== "engine" && !logical.startsWith("engine/")) throw new Error("Native inherited cursor lost its engine-owned complete source path.");
    const relative = logical === "engine" ? "" : logical.slice(7);
    const source = sources.get(resolve(engine, relative));
    if (!source || source.metadata.brain_id !== entry.parentId) throw new Error("Native inherited cursor is outside its exact selected SOURCE/CURRENT forest.");
    if (resumed) {
      const proof = checkedUltraNativeResume(entry.ultraNativeResume, entry.parentId);
      if (proof.currentMetadataSha256 !== source.sha256 || wholeBrainCatalogCanonical(proof.currentParent) !== wholeBrainCatalogCanonical(source.metadata.ultra_state)) {
        throw new Error("Native resumed cursor differs from its exact selected CURRENT complete parent.");
      }
    }
    return source;
  };
  for (const entry of entries) {
    if (entry.runtimeFiles !== undefined) throw new Error("Native inherited cursor cannot use legacy runtime-file seals.");
    let original: Record<string, any> | undefined;
    for (const resumed of entry.resumeEnginePath === undefined ? [false] : [false, true]) {
      options.signal?.throwIfAborted();
      const source = selected(entry, resumed), execution = await nativeExecutionFiles(source.engine, entry.parentId);
      const checkpoint = resumed ? entry.resumeCheckpointId : entry.sourceCheckpointId;
      const digest = resumed ? entry.resumeManifestSha256 : entry.sourceManifestSha256;
      const manifest = execution.manifests.find(item => item.name === `.execution/${checkpoint}/m-${digest}.json`)?.value;
      const binding = resumed ? entry.ultraNativeResume.bindingId : entry.sourceBindingId;
      if (!manifest || manifest.version !== 3 || manifest.ultraNative !== true || manifest.bindingId !== binding ||
          manifest.frontier.turnId !== entry.originalTurnId || execution.active?.checkpointId !== checkpoint || execution.active?.manifestSha256 !== digest) {
        throw new Error("Native inherited payload/owner/frontier differs from its selected capsule proof.");
      }
      if (resumed) checkedUltraAliasReceipts(entry.ultraNativeResume, manifest, original!);
      else original = manifest;
    }
    if (entry.ultraNativeResume?.version === 4) {
      // Only exact artifacts declared by this authenticated root queue add
      // files. Import preserves bytes/authors; it grants no old execution or
      // installation/session authority and never scans a media directory.
      for (const intent of entry.ultraNativeResume.imaginationIntents) {
        const artifact = intent.artifact;
        if (artifact === null) {
          if (intent.attempt !== undefined && intent.attempt !== null)
            pending.push(await collectPendingImaginationNamespace(engine, intent.attempt, files, options));
          continue;
        }
        let path = engine;
        const parts = (artifact.path as string).split("/");
        for (const part of parts.slice(0, -1)) { path = join(path, part); await ownedDirectory(path); }
        path = join(path, parts.at(-1)!);
        const name = relative(engine, path).split("\\").join("/");
        if (!safeUltraStatePath(name)) throw new Error("Native imagination artifact escapes its selected complete source.");
        const before = await lstat(path, { bigint: true });
        if (!before.isFile() || before.isSymbolicLink() || before.size !== BigInt(artifact.bytes)) throw new Error("Native imagination artifact changed its exact file extent.");
        if (await streamFileSha256(path) !== artifact.sha256) throw new Error("Native imagination artifact checksum changed.");
        const after = await lstat(path, { bigint: true });
        if (before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size ||
            before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs) throw new Error("Native imagination artifact changed during bounded reading.");
        files.set(name, path);
        const resultPath = join(engine, artifact.resultPath), resultName = relative(engine, resultPath).split("\\").join("/");
        if (!safeUltraStatePath(resultName)) throw new Error("Native imagination canonical result escaped its selected complete source.");
        const resultBefore = await lstat(resultPath, { bigint: true });
        if (!resultBefore.isFile() || resultBefore.isSymbolicLink() || resultBefore.size !== BigInt(artifact.resultBytes) ||
            await streamFileSha256(resultPath) !== artifact.resultSha256) throw new Error("Native imagination canonical result changed bytes.");
        const resultAfter = await lstat(resultPath, { bigint: true });
        if (resultBefore.dev !== resultAfter.dev || resultBefore.ino !== resultAfter.ino || resultBefore.size !== resultAfter.size ||
            resultBefore.mtimeNs !== resultAfter.mtimeNs || resultBefore.ctimeNs !== resultAfter.ctimeNs) throw new Error("Native imagination canonical result changed during bounded reading.");
        files.set(resultName, resultPath);
      }
    }
    if (entry.completion !== undefined) {
      const path = completionPath(root, entry), name = relative(engine, path).split("\\").join("/");
      if (!safeUltraStatePath(name)) throw new Error("Native inherited result escapes its owned complete source tree.");
      await ownedDirectory(dirname(dirname(path)));
      await ownedDirectory(dirname(path));
      const before = await lstat(path, { bigint: true });
      if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1n) throw new Error("Native inherited result is not an independently owned regular receipt.");
      const result = await readWholeBrainCatalogMetadata(path, options,
        { bytes: Number(before.size), sha256: entry.completion.sha256 });
      const after = await lstat(path, { bigint: true });
      if (hash(result.raw) !== entry.completion.sha256 || object(result.value).turnId !== entry.completion.turnId ||
          before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs) {
        throw new Error("Native inherited result changed its exact source bytes or historical turn author.");
      }
      files.set(name, path);
    }
  }
}

/** Collect only the globally committed parent and its exact declared children. */
export async function collectUltraStateFiles(engine: string, expectedBrainId: string,
  options: WholeBrainCatalogReadOptions = {}): Promise<NativeUltraStateArchive> {
  options.signal?.throwIfAborted();
  const metadataPath = join(engine, "brain.json");
  const before = await lstat(metadataPath, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink()) throw new Error("Ultra metadata is not an owned regular file.");
  const source = await readWholeBrainCatalogMetadata(metadataPath, options);
  const metadata = object(source.value);
  if (!isUltraSavedState(metadata) || metadata.brain_id !== expectedBrainId) throw new Error("Ultra parent belongs to a different brain.");
  const components = { neural: object(metadata.mutable_state), memory: object(object(metadata.substrate).persistence) };
  const checked = await checkedUltraExecutionState(engine, metadata, components, source.raw.toString("utf8"), options);
  const priorHosts = metadata.ultraMetadataPublication === undefined ? [] : metadataPublicationAncestors(checked.host);
  const refinement: Array<{ pointer: ReturnType<typeof ultraPointer>; manifest: Record<string, any>; root: string }> = [];
  if (metadata.ultra_refinement_head != null) {
    const head = checkedUltraRefinementHead(metadata.ultra_refinement_head);
    const options = head.version === 2 ? { regionAddress: head.regionAddress } : undefined;
    const root = ultraRefinementStoreRoot(options?.regionAddress);
    for (const key of ["evidence", "before", "after"] as const) {
      const pointer = ultraPointer(head[key]);
      if (pointer.owner !== head.ownerScope || refinement.length && pointer.revision <= refinement.at(-1)!.pointer.revision) {
        throw new Error("Ultra refinement recovery scope/order changed.");
      }
      refinement.push({ pointer, root, manifest: await checkedUltraStore(engine, "refinement", pointer, options) });
    }
  }
  const metadataEnvelope = source.raw.length * 12 + Object.values(checked).reduce((total, component) =>
    total + component.nodeCount * 256 + component.blobs.length * 512, 0) + refinement.reduce((total, item) =>
      total + item.manifest.nodeCount * 256 + item.manifest.blobs.length * 512, 0) + priorHosts.reduce((total, item) =>
      total + item.manifest.nodeCount * 256 + item.manifest.blobs.length * 512, 0);
  await admitWholeBrainCatalogMemory(options, metadataEnvelope, "Ultra exact parent/component inventory");
  const files = new Map<string, string>();
  const children: NativeUltraStateArchive[] = [];
  for (const role of ["host", "neural", "memory"] as const) {
    options.signal?.throwIfAborted();
    const pointer = ultraPointer(role === "host" ? metadata.ultra_state.pointer : components[role].pointer);
    const prefix = `ultra-state/${role}`, generation = `${prefix}/${pointer.generation}`;
    files.set(`${prefix}/OWNER.json`, join(engine, prefix, "OWNER.json"));
    for (const name of ["generation.json", "manifest.json"]) files.set(`${generation}/${name}`, join(engine, generation, name));
    for (const blob of checked[role].blobs as Array<{ sha256: string }>) {
      if (!SHA.test(blob.sha256)) throw new Error("Ultra component returned an invalid blob identity.");
      const name = `${generation}/blobs/${blob.sha256}.bin`;
      files.set(name, join(engine, name));
    }
  }
  for (const { pointer, manifest, root } of refinement) {
    const prefix = `${root}/${pointer.generation}`;
    files.set(`${root}/OWNER.json`, join(engine, root, "OWNER.json"));
    for (const name of ["generation.json", "manifest.json", ...manifest.blobs.map((blob: { sha256: string }) => `blobs/${blob.sha256}.bin`)]) {
      const relative = `${prefix}/${name}`;
      files.set(relative, join(engine, relative));
    }
  }
  // Only the decreasing, semantically verified previous host chain belongs
  // to this metadata publication. Never inventory orphan host generations or
  // accept an older learned pointer without that issued ancestry proof.
  for (const { pointer, manifest } of priorHosts) {
    const prefix = `ultra-state/host/${pointer.generation}`;
    for (const name of ["generation.json", "manifest.json", ...manifest.blobs.map((blob: { sha256: string }) => `blobs/${blob.sha256}.bin`)]) {
      const relative = `${prefix}/${name}`;
      files.set(relative, join(engine, relative));
    }
  }
  for (const proof of checkedMetadataIdentityProofs(metadata, source.raw.toString("utf8"))) {
    options.signal?.throwIfAborted();
    const proofEngine = await ownedChildEngine(engine, proof.enginePath);
    const child = await collectUltraStateFiles(proofEngine, proof.sourceBrainId, options);
    const selected = await readWholeBrainCatalogMetadata(child.metadataSourcePath, options,
      { bytes: Number(child.sourceBefore.bytes), sha256: proof.sourceMetadataSha256 });
    const original = object(selected.value), record = metadataIdentityRecord(metadata, proof);
    if (child.metadataSha256 !== proof.sourceMetadataSha256 || wholeBrainCatalogCanonical(child.parent) !== wholeBrainCatalogCanonical(proof.sourceParent) ||
        original.ultraMetadataPublication === undefined || wholeBrainCatalogCanonical(original.mutable_state) !== wholeBrainCatalogCanonical(record.neural) ||
        wholeBrainCatalogCanonical(original.substrate?.persistence) !== wholeBrainCatalogCanonical(record.memory)) {
      throw new Error("Native metadata identity proof lost its exact stopped original/learned source boundary.");
    }
    const auxiliary = new Map<string, string>();
    await collectChildAuxiliary(proofEngine, original, auxiliary, options);
    files.set(`${proof.enginePath}/brain.json`, child.metadataSourcePath);
    for (const [path, physical] of [...child.files, ...auxiliary]) files.set(`${proof.enginePath}/${path}`, physical);
    children.push(child);
    await admitWholeBrainCatalogMemory(options, metadataEnvelope + files.size * 1024, "Ultra immutable metadata identity provenance custody");
  }
  if (metadata.ultra_connected !== undefined) {
    const header = validateConnectedCompleteHeader(metadata.ultra_connected, metadata);
    for (const parent of header.parents) {
      for (const role of ["source", "current"] as const) {
        options.signal?.throwIfAborted();
        const relative = role === "source" ? parent.sourceEnginePath : parent.currentEnginePath;
        const childEngine = await ownedChildEngine(engine, relative);
        const child = await collectUltraStateFiles(childEngine, role === "source" ? parent.sourceBrainId : parent.currentBrainId, options);
        const expectedParent = role === "source" ? parent.sourceOriginalParent : parent.currentParent;
        const expectedSha = role === "source" ? parent.sourceMetadataSha256 : parent.currentMetadataSha256;
        if (child.metadataSha256 !== expectedSha || wholeBrainCatalogCanonical(child.parent) !== wholeBrainCatalogCanonical(expectedParent)) {
          throw new Error("Ultra recursive source/current child differs from its exact authoritative component binding.");
        }
        const auxiliary = new Map<string, string>();
        const childMetadata = object((await readWholeBrainCatalogMetadata(child.metadataSourcePath, options,
          { bytes: Number(child.sourceBefore.bytes), sha256: child.metadataSha256 })).value);
        await collectChildAuxiliary(childEngine, childMetadata, auxiliary, options);
        files.set(`${relative}/brain.json`, child.metadataSourcePath);
        for (const [path, source] of [...child.files, ...auxiliary]) files.set(`${relative}/${path}`, source);
        children.push(child);
        await admitWholeBrainCatalogMemory(options, metadataEnvelope + files.size * 1024, "Ultra recursive complete component custody");
      }
    }
  }
  const pending: PendingImaginationCensus[] = [];
  await collectNativeQueueFiles(engine, metadata, hash(source.raw), children, files, options, pending);
  const generated = new Map<string, NativeUltraGeneratedDataFile>();
  for (const census of pending) {
    const prefix = relative(engine, census.engine).split("\\").join("/");
    for (const [name, entry] of census.generated ?? []) generated.set((prefix ? `${prefix}/` : "") + name, entry);
  }
  for (const child of children) {
    const prefix = relative(engine, dirname(child.metadataSourcePath)).split("\\").join("/");
    for (const [name, entry] of child.generatedFiles ?? []) generated.set(`${prefix}/${name}`, entry);
  }
  if ([...generated.keys()].some(name => files.has(name))) throw new Error("Derived pending DATA collides with an original physical source.");
  for (const [name, path] of await collectUltraIdleSpeechFiles(engine, metadata, source.raw.toString("utf8"), options)) files.set(name, path);
  // Recheck the authoritative source after all physical hashes. Child CURRENT
  // may legitimately advance; only this exact parent is exported, not orphans.
  const after = await lstat(metadataPath, { bigint: true });
  if (!after.isFile() || after.isSymbolicLink() || before.dev !== after.dev || before.ino !== after.ino ||
      before.size !== after.size || before.mtimeNs !== after.mtimeNs || hash(await readFile(metadataPath)) !== hash(source.raw)) {
    throw new Error("Ultra authoritative parent changed during archive capture; retry from its new boundary.");
  }
  await admitWholeBrainCatalogMemory(options, metadataEnvelope + files.size * 1024, "Ultra retained archive-file custody");
  const result = Object.freeze({ brainId: expectedBrainId, metadataSha256: hash(source.raw), metadataSourcePath: metadataPath, files, generatedFiles: generated,
    parent: Object.freeze({ ...metadata.ultra_state, pointer: Object.freeze({ ...ultraPointer(metadata.ultra_state.pointer) }) }), sourceBefore: Object.freeze({
      device: before.dev, inode: before.ino, bytes: before.size, modified: before.mtimeNs }) });
  issuedArchives.set(result, { metadataSourcePath: metadataPath, metadataSha256: result.metadataSha256,
    brainId: expectedBrainId, files: new Map(files), generated: new Map(generated), children: Object.freeze(children), pending: Object.freeze(pending),
    sensitiveImaginationData: hasInheritedImaginationData(metadata) || children.some(child => {
      const selected = issuedArchives.get(child);
      if (!selected) throw new Error("Inherited media sensitivity lost its actual recursive DATA inventory.");
      return selected.sensitiveImaginationData;
    }) });
  await assertArchiveSourceCurrent(result);
  return result;
}

/** Install into an owned staging engine, preserving identity and independent files.
 * The caller's normal repository transaction publishes the staging directory.
 * This does not copy source permissions, grants, OS credentials or live processes.
 */
export async function stageUltraStateFiles(source: NativeUltraStateArchive, targetEngine: string,
  options: WholeBrainCatalogReadOptions & { checkDisk(bytes: number): Promise<void> }): Promise<NativeUltraStateArchive> {
  options.signal?.throwIfAborted();
  const issued = issuedArchives.get(source);
  if (!issued || issued.metadataSourcePath !== source.metadataSourcePath || issued.metadataSha256 !== source.metadataSha256 ||
      issued.brainId !== source.brainId || issued.files.size !== source.files.size ||
      [...issued.files].some(([name, path]) => source.files.get(name) !== path)) {
    throw new Error("Ultra staging requires its unchanged main-verified source inventory.");
  }
  const root = await lstat(targetEngine);
  if (!root.isDirectory() || root.isSymbolicLink()) throw new Error("Ultra state installation needs an owned staging engine.");
  for (const path of [join(targetEngine, "ultra-state"), join(targetEngine, "brain.json")]) {
    try {
      await lstat(path);
      throw new Error("Ultra state installation cannot overwrite a saved brain or native state.");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
  }
  await assertArchiveSourceCurrent(source);
  let bytes = (await lstat(source.metadataSourcePath)).size;
  for (const [name, file] of source.files) {
    if (!safeUltraStatePath(name)) throw new Error("Ultra staging inventory includes an unowned path.");
    const stat = await lstat(file);
    if (!stat.isFile() || stat.isSymbolicLink()) throw new Error("Ultra staging source is not a regular file.");
    bytes += stat.size;
    if (!Number.isSafeInteger(bytes)) throw new Error("Ultra staging byte inventory exceeds exact arithmetic.");
  }
  for (const file of source.generatedFiles?.values() ?? []) { bytes += file.bytes; if (!Number.isSafeInteger(bytes)) throw new Error("Generated Ultra DATA exceeds exact byte accounting."); }
  await options.checkDisk(bytes);
  for (const name of ultraStateFileNames(source)) {
    options.signal?.throwIfAborted();
    const target = join(targetEngine, name);
    await mkdir(join(target, ".."), { recursive: true });
    if (/\/gen-[a-f0-9]{32}\/manifest\.json$/.test(name)) {
      await mkdir(join(target, "..", "blobs"), { recursive: true });
    }
    await copyUltraStateFile(source, name, target, options);
  }
  await copyMutableFileIsolated(source.metadataSourcePath, join(targetEngine, "brain.json"));
  await assertArchiveSourceCurrent(source);
  const installed = await collectUltraStateFiles(targetEngine, source.brainId, { ...options, pendingMediaData: undefined });
  const expectedNames = [...ultraStateFileNames(source)], actualNames = new Set(ultraStateFileNames(installed));
  if (installed.metadataSha256 !== source.metadataSha256 || actualNames.size !== expectedNames.length ||
      expectedNames.some(name => !actualNames.has(name))) throw new Error("Ultra staged state changed from its exact source parent/DATA closure.");
  return installed;
}
