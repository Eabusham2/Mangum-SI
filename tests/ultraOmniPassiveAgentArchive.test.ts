/** Opt-in retained BJ9p6U FILE-PROTOCOL checks only. The existing fixture's
 * UI readiness/runtime-card declarations are NOT application initialization,
 * training or model-quality evidence. Originals are read as opaque files;
 * no SQLite connection, Python, Worker, constructor or reseal touches them. */
import { createHash } from "node:crypto";
import { lstat, mkdir, mkdtemp, opendir, readFile, realpath, rm, statfs, writeFile } from "node:fs/promises";
import { freemem, tmpdir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it, vi } from "vitest";
import { assertNativeOmniEngineState, BrainRepository } from "../src/main/brainRepository";
import { copyMutableFileIsolated } from "../src/main/mutableFileIsolation";
import { requireDiskWrite } from "../src/main/diskSpace";
import { extractStreamingZip, streamFileSha256 } from "../src/main/streamingZip";
import { collectWholeBrainCatalogArchive } from "../src/main/wholeBrainCatalogArchive";
import { wholeBrainCatalogCanonical } from "../src/main/wholeBrainCatalogPortability";
import { collectUltraConnectedOrigin } from "../src/main/ultraConnectedOrigin";
import { collectNativeUltraArchive } from "../src/main/ultraOmniArchive";
import { collectUltraStateFiles } from "../src/main/ultraStatePortability";
import { AGENT_OPERATION_DATA_REQUIRED_FEATURE, savedAgentOperationFiles, validateSavedAgentOperationFiles } from "../src/main/savedAgentOperationFiles";
import { checkedAgentOperationRecord, type AgentOperationRecord, type AgentOperationRequest, type AgentOperationDispatchIntent,
  type AgentOperationPacketReference } from "../src/main/agentOperationJournal";
import { validateSavedToolIntent } from "../src/main/savedToolIntents";
import type { BrainStorageOperationHooks } from "../src/main/brainStorageOperations";
import type { ChatOutputDelivery } from "../src/shared/chatOutputDelivery";
import { repositoryAgentAccountingFixture } from "./fixtures/repositoryAgentAccounting";

vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, adaptiveDiskReserve: () => 1024 ** 3,
    requireDiskWrite: async (path: string, components: import("../src/main/diskSpace").DiskSpaceComponents) => {
      const measured = await actual.readDiskSpace(path), report = actual.calculateDiskSpaceReport({ ...measured, components });
      const mandatoryReserveBytes = 1024 ** 3, scoped = { ...report, mandatoryReserveBytes,
        projectedAboveReserveBytes: Math.max(0, report.projectedRemainingBytes - mandatoryReserveBytes),
        paused: report.projectedRemainingBytes <= mandatoryReserveBytes };
      if (scoped.paused) throw new actual.DiskReservePauseError(scoped);
      return scoped;
    } };
}); // Explicitly approved diagnostic floor; physical measurements remain real.

const retained = "/Users/eyadabushama/.codex/omni-ultra-connected-evidence.BJ9p6U";
const brainId = "1b66bac9-ff56-4d84-9b99-e57ac6e60d0d";
const original = join(retained, "repository", brainId);
const mib = 1024 ** 2, limits = Object.freeze({ sourceFiles: 4096, sourceBytes: 64 * mib,
  scratchBytes: 512 * mib, metadataBytes: 128 * mib, addedDataBytes: 64 * 1024 });
const hash = (raw: Uint8Array | string) => createHash("sha256").update(raw).digest("hex");
interface FileRow { relative: string; bytes: number; sha256: string; }
interface ScratchIndex {
  format: "omni-bj9p6u-file-protocol-scratch"; version: 1; brainId: string; original: string; sourceRepository: string;
  inventory: FileRow[]; logicalSourceBytes: number; physicalSourceBytes: number;
  currentMetadataSha256: string; originMetadataSha256: string; birthSha256: string;
}
async function admit(bytes: number, _purpose = "file-protocol metadata"): Promise<void> {
  const heap = getHeapStatistics();
  if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > limits.metadataBytes ||
      bytes > Math.min(freemem(), heap.heap_size_limit - heap.used_heap_size))
    throw new Error("Bounded actual file-protocol metadata RAM is unavailable.");
}
async function checkDisk(path: string, bytes: number) {
  if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > limits.scratchBytes) throw new Error("File-protocol scratch forecast exceeds its diagnostic bound.");
  return await requireDiskWrite(path, { operationWriteBytes: bytes });
}
async function json(path: string): Promise<any> {
  const stat = await lstat(path);
  if (!stat.isFile() || stat.isSymbolicLink()) throw new Error("File-protocol metadata is not a plain file.");
  await admit(stat.size * 8 + 65536); return JSON.parse(await readFile(path, "utf8"));
}
async function census(root: string): Promise<{ inventory: FileRow[]; bytes: number; physical: number }> {
  await admit(8 * mib, "bounded original file inventory");
  const inventory: FileRow[] = []; let bytes = 0, physical = 0;
  async function visit(path: string, depth = 0): Promise<void> {
    if (depth > 24) throw new Error("Fixture directory depth exceeds the explicit source bound.");
    const directory = await lstat(path);
    if (!directory.isDirectory() || directory.isSymbolicLink()) throw new Error("Fixture inventory traverses an unsafe directory.");
    for await (const entry of await opendir(path)) {
      const named = join(path, entry.name);
      if (entry.isSymbolicLink()) throw new Error("Fixture inventory refuses a symbolic link.");
      if (entry.isDirectory()) { await visit(named, depth + 1); continue; }
      const stat = await lstat(named);
      if (!entry.isFile() || !stat.isFile() || stat.isSymbolicLink() || !Number.isSafeInteger(stat.size) || stat.size < 0)
        throw new Error("Fixture inventory refuses a non-regular/unsafe extent.");
      bytes += stat.size; physical += stat.blocks * 512;
      if (inventory.length >= limits.sourceFiles || bytes > limits.sourceBytes || physical > limits.scratchBytes)
        throw new Error("Retained fixture exceeds the approved source size/file bound.");
      inventory.push({ relative: relative(root, named).split("\\").join("/"), bytes: stat.size, sha256: await streamFileSha256(named) });
    }
  }
  await visit(root); return { inventory, bytes, physical };
}
interface ConversationBaseline { path: string; sha256: string; }
async function conversationSemantics(path: string) {
  const before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink() || before.size > 4n * 1024n * 1024n)
    throw new Error("Semantic ledger comparison requires its bounded plain disposable file.");
  await admit(8 * mib, "readonly SQLite comparison workspace");
  const db = new DatabaseSync(path, { readOnly: true });
  try {
    db.exec("PRAGMA query_only=ON; PRAGMA cache_size=-1024; BEGIN;");
    const schemaSize = db.prepare("SELECT COUNT(*) AS n,COALESCE(SUM(LENGTH(CAST(sql AS BLOB))),0) AS bytes FROM sqlite_schema").get()!;
    const metaSize = db.prepare("SELECT COUNT(*) AS n,COALESCE(SUM(LENGTH(CAST(key AS BLOB))+LENGTH(CAST(value AS BLOB))),0) AS bytes FROM meta").get()!;
    const entrySize = db.prepare(`SELECT COUNT(*) AS n,COALESCE(SUM(LENGTH(CAST(payload_json AS BLOB))+
      LENGTH(CAST(entry_key AS BLOB))+LENGTH(CAST(kind AS BLOB))+LENGTH(CAST(created_at AS BLOB))+
      LENGTH(CAST(payload_sha256 AS BLOB))+LENGTH(CAST(previous_sha256 AS BLOB))+LENGTH(CAST(row_sha256 AS BLOB))),0) AS bytes FROM entries`).get()!;
    for (const [size, maxRows, maxBytes] of [[schemaSize, 64, 65536], [metaSize, 64, 65536], [entrySize, 4096, mib]] as const) {
      if (typeof size.n !== "number" || !Number.isSafeInteger(size.n) || size.n < 0 || size.n > maxRows ||
          typeof size.bytes !== "number" || !Number.isSafeInteger(size.bytes) || size.bytes < 0 || size.bytes > maxBytes)
        throw new Error("Semantic ledger comparison exceeds its actual row/metadata bound.");
    }
    await admit(65536 + (Number(schemaSize.bytes) + Number(metaSize.bytes) + Number(entrySize.bytes)) * 16,
      "exact readonly ledger schema and rows");
    const schema = db.prepare("SELECT type,name,tbl_name,rootpage,sql FROM sqlite_schema ORDER BY type,name,tbl_name").all();
    const meta = db.prepare("SELECT key,value FROM meta ORDER BY key").all();
    const entries = db.prepare(`SELECT sequence,entry_key,kind,created_at,attention_epoch,payload_json,
      payload_sha256,previous_sha256,row_sha256 FROM entries ORDER BY sequence`).all();
    const quickCheck = db.prepare("PRAGMA quick_check").all();
    expect(quickCheck).toEqual([{ quick_check: "ok" }]);
    // Exact raw payload strings/chain columns are compared, not normalized
    // JSON. No replacement ledger/Source/authorization owner is constructed.
    const counts = db.prepare(`SELECT COUNT(*) AS total,
      SUM(CASE WHEN kind='message' THEN 1 ELSE 0 END) AS messages,
      SUM(CASE WHEN kind='action' THEN 1 ELSE 0 END) AS actions,
      SUM(CASE WHEN kind='trace' THEN 1 ELSE 0 END) AS traces,MAX(attention_epoch) AS attention_epoch FROM entries`).get()!;
    const head = db.prepare("SELECT sequence,row_sha256 FROM entries ORDER BY sequence DESC LIMIT 1").get();
    const summary = { format: "omni-conversation-ledger", formatVersion: 1, totalEntries: Number(counts.total ?? 0),
      messageCount: Number(counts.messages ?? 0), actionCount: Number(counts.actions ?? 0), traceCount: Number(counts.traces ?? 0),
      headSequence: Number(head?.sequence ?? 0), headSha256: head?.row_sha256 ?? "0".repeat(64), attentionEpoch: Number(counts.attention_epoch ?? 0) };
    return { schema, meta, entries, quickCheck, summary,
      semanticSha256: hash(wholeBrainCatalogCanonical({ schema, meta, entries, quickCheck, summary })) };
  } finally {
    db.close();
    const after = await lstat(path, { bigint: true });
    if (!after.isFile() || after.isSymbolicLink() || before.dev !== after.dev || before.ino !== after.ino ||
        before.size !== after.size || before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs)
      throw new Error("Readonly ledger comparison changed its selected file frontier.");
  }
}
async function equalConversation(baseline: ConversationBaseline, working: string) {
  const stat = await lstat(baseline.path);
  if (!stat.isFile() || stat.isSymbolicLink() || await streamFileSha256(baseline.path) !== baseline.sha256)
    throw new Error("Disposable baseline no longer matches the ORIGINAL raw ledger hash.");
  const originalState = await conversationSemantics(baseline.path), currentState = await conversationSemantics(working);
  expect(currentState).toEqual(originalState);
  expect(await streamFileSha256(baseline.path)).toBe(baseline.sha256);
  return originalState;
}
async function unchanged(root: string, inventory: readonly FileRow[], workingConversation?: ConversationBaseline): Promise<void> {
  for (const file of inventory) {
    const path = join(root, ...file.relative.split("/")), stat = await lstat(path);
    const exact = stat.isFile() && !stat.isSymbolicLink() && stat.size === file.bytes && await streamFileSha256(path) === file.sha256;
    if (!exact && file.relative === "conversation/ledger.sqlite3" && workingConversation) {
      if (workingConversation.sha256 !== file.sha256) throw new Error("Working ledger exception lost its original immutable baseline hash.");
      await equalConversation(workingConversation, path); continue;
    }
    if (!exact)
      throw new Error(`Original file-protocol bytes changed: ${file.relative}`);
  }
}
function operation(): BrainStorageOperationHooks {
  const signal = new AbortController().signal;
  return { signal, checkpoint: async () => { signal.throwIfAborted(); }, checkDisk };
}
async function footprint(roots: readonly string[]): Promise<number> {
  let physical = 0, files = 0;
  const visit = async (root: string): Promise<void> => {
    for await (const entry of await opendir(root)) {
      const path = join(root, entry.name), info = await lstat(path);
      if (info.isSymbolicLink()) throw new Error("Scratch budget refuses a symbolic link.");
      if (info.isDirectory()) await visit(path);
      else {
        if (!info.isFile() || ++files > limits.sourceFiles * 8) throw new Error("Scratch file bound exceeded.");
        physical += info.blocks * 512;
        if (!Number.isSafeInteger(physical) || physical > limits.scratchBytes) throw new Error("Actual scratch footprint exceeds512MiB.");
      }
    }
  };
  for (const root of roots) await visit(root); return physical;
}
async function addPassiveData(engine: string, retainedAttempt?: string) {
  // New inert DATA in scratch only. These schema-valid historical tuples are
  // NOT genuine tool authorization, delivered outcomes or native turn grants.
  const operationId = "98765432-1234-4234-8234-123456789abc", files = new Map<string, Buffer>();
  let bytes = 0;
  const put = async (relative: string, raw: Buffer) => {
    bytes += raw.length;
    if (bytes > limits.addedDataBytes) throw new Error("Added passive fixture data exceeds64KiB.");
    await admit(raw.length * 8 + 65536, "passive data fixture");
    const path = join(engine, ...relative.split("/")); await mkdir(dirname(path), { recursive: true });
    const present = await lstat(path).catch(error => { if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw error; });
    if (present) {
      // Only the specifically retained 16255 failed attempt may reuse these
      // six deterministic DATA files. This never overwrites or mints a grant.
      if (retainedAttempt !== "16255" || !present.isFile() || present.isSymbolicLink() || present.size !== raw.length ||
          await streamFileSha256(path) !== hash(raw)) throw new Error("Retained passive data is not the exact original failed-attempt fixture.");
    } else {
      await checkDisk(dirname(path), raw.length); await writeFile(path, raw, { flag: "wx", mode: 0o600 });
    }
    files.set(relative, raw); return relative;
  };
  const record = async (value: AgentOperationRecord) => {
    const parsed = checkedAgentOperationRecord(value), raw = Buffer.from(`${JSON.stringify(parsed, null, 2)}\n`), sha256 = hash(raw);
    const leaf = parsed.format === "omni-agent-operation-request" ? `request-${sha256}.json`
      : `${parsed.format === "omni-agent-operation-dispatch-intent" ? "dispatch" : "packets"}/${parsed.ordinal}-${sha256}.json`;
    await put(`agent-operations/${operationId}/${leaf}`, raw); return sha256;
  };
  const delivery = (id: string, turnId: string): ChatOutputDelivery => ({ format: "omni-chat-result-delivery", version: 1,
    brainId: id, turnId, originalRequestId: `${id}-data-only-rpc`, originalMethod: "chat", executionId: null,
    inputSha256: hash("passive fixture input"), turnReceiptSha256: hash("passive fixture receipt DATA"),
    parentSha256: hash("passive fixture parent DATA"), resultSha256: hash("passive fixture result DATA") });
  const objective = Buffer.from(" \tOriginal e\u0301 ≠ é; العربية €𐐀\nKeep exact source IDs and whitespace.\n");
  const objectivePath = await put(`agent-operations/${operationId}/objective-${hash(objective)}.utf8`, objective);
  const intent = Buffer.from(`${JSON.stringify({ format: "omni-authorized-tool-intent", formatVersion: 1,
    state: "authorized-before-side-effects", id: operationId, brainId, requestId: "historical-data-request",
    toolId: "agents", action: "spawn", startedAt: "2026-10-28T00:00:00.000Z", permission: "auto",
    permissionRevision: "historical-DATA-not-permission", argumentKeys: ["objective"], argumentSha256: hash(objective),
    rawArgumentValuesRetained: false }, null, 2)}\n`);
  const intentPath = await put(`operational-tool-intents/${operationId}.json`, intent);
  await validateSavedToolIntent(join(engine, intentPath));
  const request: AgentOperationRequest = { format: "omni-agent-operation-request", version: 1, operationId,
    jobId: "01234567-1234-4234-8234-123456789abc", originBrainId: brainId, rootBrainId: "historical-original-root",
    parentDelivery: delivery(brainId, "historical-original-parent-turn"), actionEventId: "historical-parent-action", nativeActionId: null,
    intent: { path: intentPath, sha256: hash(intent) }, invocationSha256: hash("historical fixture invocation"),
    requestedWorkers: 1, bestWork: { enabled: true, explorationBranches: 8 },
    objective: { path: objectivePath, bytes: objective.length, sha256: hash(objective) } };
  const requestSha256 = await record(request);
  const dispatch: AgentOperationDispatchIntent = { format: "omni-agent-operation-dispatch-intent", version: 1,
    operationId, requestSha256, ordinal: 0, childBrainId: "historical-child", childTurnId: "historical-child-turn", objectiveSha256: hash(objective) };
  await record(dispatch);
  const packet = Buffer.from('{"dataOnly":true,"outcome":"original child €𐐀","historicalRuntime":{"pid":424242,"session":"never-restored","epoch":7}}\n');
  const packetPath = await put(`agent-observations/${operationId}/0-${hash(packet)}.jsonl`, packet);
  const reference: AgentOperationPacketReference = { format: "omni-agent-operation-packet-reference", version: 1,
    operationId, requestSha256, ordinal: 0, childBrainId: dispatch.childBrainId, childTurnId: dispatch.childTurnId,
    childDelivery: delivery(dispatch.childBrainId, dispatch.childTurnId), packet: { path: packetPath, bytes: packet.length, sha256: hash(packet) } };
  await record(reference);
  await savedAgentOperationFiles(engine, { admit });
  return { operationId, files, bytes, request, requestSha256, intentPath, objectivePath, packetPath };
}

describe("retained Complete2 public archive FILE-PROTOCOL only", () => {
  it.skipIf(process.env.OMNI_BJ_FILE_PROTOCOL_PREFLIGHT !== "1")("preflights current unpatched validators on one bounded isolated source copy", async () => {
    expect(await realpath(original)).toBe(resolve(original));
    const retainedIndex = await json(join(retained, "fixture.json"));
    expect(retainedIndex).toEqual({ format: "omni-tiny-complete2-file-fixture", version: 1, brainId });
    const source = await census(original), scratch = await realpath(await mkdtemp(join(tmpdir(), "omni-bj-file-protocol-")));
    const sourceRepository = join(scratch, "source"), directory = join(sourceRepository, brainId);
    await mkdir(sourceRepository); const repository = new BrainRepository(sourceRepository, undefined, { catalogAdmission: admit });
    await repository.initialize(); await mkdir(directory);
    await checkDisk(scratch, source.physical * 4 + 8 * mib);
    for (const file of source.inventory) {
      const target = join(directory, ...file.relative.split("/")); await mkdir(dirname(target), { recursive: true });
      await copyMutableFileIsolated(join(original, ...file.relative.split("/")), target, { expectedSha256: file.sha256 });
    }
    await unchanged(directory, source.inventory); await unchanged(original, source.inventory);
    const engine = join(directory, "engine"), metadata = await json(join(engine, "brain.json"));
    const birth = await collectUltraConnectedOrigin(engine, brainId, { admit });
    const originMetadata = await json(join(birth.originEngine, "brain.json"));
    assertNativeOmniEngineState(metadata, "Unmodified retained current fixture");
    assertNativeOmniEngineState(originMetadata, "Unmodified retained origin fixture");
    const scopes = { current: { engine, metadata }, origin: { engine: birth.originEngine, metadata: originMetadata } };
    const native = await collectNativeUltraArchive(scopes, { admit }, birth);
    const catalogs = await collectWholeBrainCatalogArchive({ current: { engineRoot: engine, metadata },
      origin: { engineRoot: birth.originEngine, metadata: originMetadata } }, { admit });
    expect(native.declaration.version).toBe(2); expect(catalogs.sources.length).toBeGreaterThan(0);
    const host = await json(join(directory, "brain.json")), uiOrigin = await json(join(directory, "origin.json"));
    expect(host.id).toBe(brainId); expect(uiOrigin.id).toBe(brainId); expect(uiOrigin.name).toBe(originMetadata.name);
    expect(host.originChecksum).toBe(uiOrigin.originChecksum);
    const { readiness: _readiness, provenance: _provenance, ...originBody } = uiOrigin;
    expect(hash(JSON.stringify({ ...originBody, originChecksum: undefined }))).toBe(uiOrigin.originChecksum);
    await unchanged(original, source.inventory);
    const index: ScratchIndex = { format: "omni-bj9p6u-file-protocol-scratch", version: 1, brainId, original, sourceRepository,
      inventory: source.inventory, logicalSourceBytes: source.bytes, physicalSourceBytes: source.physical,
      currentMetadataSha256: hash(await readFile(join(engine, "brain.json"))),
      originMetadataSha256: hash(await readFile(join(birth.originEngine, "brain.json"))),
      birthSha256: hash(await readFile(join(engine, "ultra-connected-origin.json"))) };
    await admit(65536 + source.inventory.length * 1024, "retained scratch index");
    await writeFile(join(scratch, "file-protocol-index.json"), JSON.stringify(index), { flag: "wx", mode: 0o600 });
    console.info(JSON.stringify({ scope: "FILE-PROTOCOL preflight only; initialized/trained app NOT qualified", scratch,
      files: source.inventory.length, logicalBytes: source.bytes, physicalBytes: source.physical,
      actualStatfsFreeBytes: (await statfs(scratch)).bavail * (await statfs(scratch)).bsize,
      currentMetadataSha256: index.currentMetadataSha256, birthSha256: index.birthSha256, limits }));
  }, 120_000);

  it.skipIf(process.env.OMNI_BJ_FILE_PROTOCOL_COMPARE_LEDGER !== "1")("compares only the retained outer ledger against an exact original disposable copy read-only", async () => {
    const scratch = "/private/var/folders/l1/3bjvcv150hv_srvsrj66t8jr0000gn/T/omni-bj-file-protocol-bi5Kh5";
    const index = await json(join(scratch, "file-protocol-index.json")) as ScratchIndex;
    expect(index.original).toBe(original); expect(index.brainId).toBe(brainId);
    const row = index.inventory.find(file => file.relative === "conversation/ledger.sqlite3");
    if (!row) throw new Error("Original scratch inventory lacks its immutable outer ledger hash.");
    const baselineDirectory = await mkdtemp(join(scratch, "outer-conversation-baseline-")), path = join(baselineDirectory, "ledger.sqlite3");
    await checkDisk(baselineDirectory, row.bytes);
    await copyMutableFileIsolated(join(original, row.relative), path, { expectedSha256: row.sha256 });
    const working = join(index.sourceRepository, brainId, row.relative);
    const beforeWorkingSha256 = await streamFileSha256(working), baseline = { path, sha256: row.sha256 };
    const state = await equalConversation(baseline, working);
    await unchanged(original, index.inventory);
    const comparison = { scope: "READONLY SEMANTICS ONLY; no runtime/authorization grant", baseline,
      working, beforeWorkingSha256, afterWorkingSha256: await streamFileSha256(working), semanticSha256: state.semanticSha256,
      schemaRows: state.schema.length, metaRows: state.meta.length, entries: state.entries.length, quickCheck: state.quickCheck,
      summary: state.summary, originalFilesRawUnchanged: index.inventory.length };
    expect(comparison.afterWorkingSha256).toBe(comparison.beforeWorkingSha256);
    await writeFile(join(baselineDirectory, "comparison.json"), JSON.stringify(comparison), { flag: "wx", mode: 0o600 });
    console.info(JSON.stringify(comparison));
  }, 30_000);

  it.skipIf(!process.env.OMNI_BJ_FILE_PROTOCOL_SCRATCH)("exports and freshly imports retained native scopes plus inert agent data through the public file APIs", async () => {
    const scratch = await realpath(process.env.OMNI_BJ_FILE_PROTOCOL_SCRATCH!);
    if (!scratch.startsWith(resolve(tmpdir()) + "/omni-bj-file-protocol-") &&
        !scratch.startsWith((await realpath(tmpdir())) + "/omni-bj-file-protocol-")) throw new Error("Only the actual disposable preflight directory is eligible.");
    const index = await json(join(scratch, "file-protocol-index.json")) as ScratchIndex;
    expect({ format: index.format, version: index.version, brainId: index.brainId, original: index.original })
      .toEqual({ format: "omni-bj9p6u-file-protocol-scratch", version: 1, brainId, original });
    expect(index.sourceRepository).toBe(join(scratch, "source"));
    const directory = join(index.sourceRepository, brainId), engine = join(directory, "engine");
    let workingConversation: ConversationBaseline | undefined;
    if (process.env.OMNI_BJ_FILE_PROTOCOL_LEDGER_BASELINE) {
      const baseline = await realpath(process.env.OMNI_BJ_FILE_PROTOCOL_LEDGER_BASELINE);
      if (!/^outer-conversation-baseline-[A-Za-z0-9]+$/.test(relative(scratch, dirname(baseline))) || baseline !== join(dirname(baseline), "ledger.sqlite3"))
        throw new Error("Only a disposable verified original-ledger baseline under this scratch is eligible.");
      const row = index.inventory.find(file => file.relative === "conversation/ledger.sqlite3");
      if (!row) throw new Error("Original conversation baseline is missing.");
      workingConversation = { path: baseline, sha256: row.sha256 };
    }
    await unchanged(directory, index.inventory, workingConversation); await unchanged(original, index.inventory);
    const retainedAttempt = process.env.OMNI_BJ_FILE_PROTOCOL_REUSE_PASSIVE;
    if (retainedAttempt && (retainedAttempt !== "16255" || scratch !== "/private/var/folders/l1/3bjvcv150hv_srvsrj66t8jr0000gn/T/omni-bj-file-protocol-bi5Kh5"))
      throw new Error("Only the known exact failed-attempt scratch is eligible for passive DATA reuse.");
    const added = await addPassiveData(engine, retainedAttempt), repository = new BrainRepository(index.sourceRepository, undefined, { catalogAdmission: admit });
    const receiver = await repositoryAgentAccountingFixture();
    try {
      await footprint([scratch, receiver.root]);
      const bundle = join(scratch, "current-agent-data.omni");
      await repository.exportBundle(brainId, bundle, "current", operation());
      const extracted = await extractStreamingZip(bundle, join(scratch, "archive-audit"), { checkDisk });
      const manifest = await json(extracted.entries.get("manifest.json")!.path);
      expect(manifest.requiredFeatures).toContain(AGENT_OPERATION_DATA_REQUIRED_FEATURE);
      expect(manifest.nativeUltra.version).toBe(2);
      expect(manifest.nativeUltra.immutableBirth.markerSha256).toBe(index.birthSha256);
      for (const [path, raw] of added.files) {
        const name = path.startsWith("operational-tool-intents/")
          ? `operational/current/${added.operationId}.json` : `agent-data/current/${path}`;
        expect(await readFile(extracted.entries.get(name)!.path)).toEqual(raw);
      }
      const imported = await receiver.repository.importBundle(bundle, {}, operation());
      expect(imported.id).toBe(brainId); expect(imported.config.idleCognition).toBe(false);
      expect(imported.config.storagePoolMode).toBe("auto"); expect(imported.config.storagePoolBytes).toBeGreaterThan(0);
      const importedDirectory = join(receiver.root, imported.id), importedEngine = join(importedDirectory, "engine");
      expect(hash(await readFile(join(importedEngine, "brain.json")))).toBe(index.currentMetadataSha256);
      expect(hash(await readFile(join(importedEngine, "ultra-connected-origin.json")))).toBe(index.birthSha256);
      const birth = await collectUltraConnectedOrigin(importedEngine, imported.id, { admit });
      expect(hash(await readFile(join(birth.originEngine, "brain.json")))).toBe(index.originMetadataSha256);
      expect(await readFile(join(importedDirectory, "origin.json"))).toEqual(await readFile(join(original, "origin.json")));
      for (const [relative, path] of (await collectUltraStateFiles(importedEngine, imported.id, { admit })).files) {
        const baseline = index.inventory.find(file => file.relative === `engine/${relative}`);
        if (baseline) expect(await streamFileSha256(path)).toBe(baseline.sha256);
      }
      for (const [path, raw] of added.files) expect(await readFile(join(importedEngine, path))).toEqual(raw);
      const data = await savedAgentOperationFiles(importedEngine, { admit });
      const intents = new Map([[added.intentPath, join(importedEngine, added.intentPath)]]);
      const validated = await validateSavedAgentOperationFiles(data, intents, { rootDirectory: importedEngine, admit });
      expect(validated.requests.get(added.operationId)).toEqual({ record: checkedAgentOperationRecord(added.request), sha256: added.requestSha256 });
      expect(validated.associations).toContainEqual({ format: "omni-agent-operation-association", version: 1,
        operationId: added.operationId, requestSha256: added.requestSha256, originBrainId: brainId,
        destinationBrainId: imported.id, disposition: "unresolved-data-only" });
      expect(receiver.installations).toHaveLength(1); expect(receiver.receipts).toHaveLength(1);
      expect(receiver.installations[0]!.binding().custody.binding()).toMatchObject({ kind: "import", sourceId: brainId, targetId: imported.id });
      expect(receiver.db.prepare("SELECT state FROM repository_agent_installs WHERE target_owner=?").get(imported.id)!.state).toBe("accounted");
      expect(Number(receiver.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes)).toBeGreaterThanOrEqual(added.bytes);
      expect(receiver.db.prepare("SELECT COUNT(*) AS n FROM active_runtime_ram").get()!.n).toBe(0);
      expect(receiver.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
      const aliases = receiver.db.prepare("SELECT * FROM leases ORDER BY token").all();
      await expect(receiver.repository.importBundle(bundle, {}, operation())).rejects.toThrow(/Native collision import requires its supervised complete-parent identity staging host/);
      expect(receiver.db.prepare("SELECT * FROM leases ORDER BY token").all()).toEqual(aliases);
      expect(hash(await readFile(join(importedEngine, "brain.json")))).toBe(index.currentMetadataSha256);
      await unchanged(original, index.inventory);
      await unchanged(directory, index.inventory, workingConversation); // ONLY exact-equal outer SQLite header/layout changes are permitted.
      const physicalBytes = await footprint([scratch, receiver.root]);
      console.info(JSON.stringify({ scope: "PUBLIC FILE-PROTOCOL ONLY; app-init/training/readiness unqualified", scratch,
        sourceFiles: index.inventory.length, addedDataBytes: added.bytes, importedId: imported.id,
        currentMetadataSha256: index.currentMetadataSha256, originMetadataSha256: index.originMetadataSha256,
        birthSha256: index.birthSha256, storagePoolBytes: imported.config.storagePoolBytes, physicalBytes,
        actualStatfsFreeBytes: (await statfs(scratch)).bavail * (await statfs(scratch)).bsize,
        collision: "honest missing-real-rebind refusal; original imported owner preserved", limits }));
      await rm(extracted.root, { recursive: true, force: false });
    } finally { await receiver.close(); }
  }, 240_000);
});
