/** Same-owner metadata-only Stop ancestry; never an identity-rebind shortcut. */
import { createHash } from "node:crypto";
import { lstat, realpath } from "node:fs/promises";
import { join, resolve } from "node:path";
import { checkedUltraStore, checkedUltraStoreSourceText, nativeExecutionFiles, ultraPointer } from "./executionCheckpointPortability";
import { connectedExecutionEntries } from "./connectedExecutionPortability";
import { UltraNativeHostTreeWire } from "./ultraNativeTreeWire";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember } from "./nativeJsonValues";
import { ultraRuntimeIdentityOrigins } from "./ultraIdentityProvenance";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical,
  type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

const SHA = /^[a-f0-9]{64}$/;
const FIELD = "ultraMetadataPublication";
const hash = (raw: string | Uint8Array): string => createHash("sha256").update(raw).digest("hex");
const object = (value: unknown): Record<string, any> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native metadata publication requires a closed object.");
  return value as Record<string, any>;
};
export interface UltraMetadataAncestor {
  pointer: ReturnType<typeof ultraPointer>;
  manifest: Record<string, any>;
}
const issued = new WeakMap<Record<string, any>, readonly UltraMetadataAncestor[]>();
export function metadataPublicationAncestors(host: Record<string, any>): readonly UltraMetadataAncestor[] {
  const entries = issued.get(host);
  if (!entries) throw new Error("Native metadata publication has no verified prior-host custody.");
  return entries;
}

export function checkedMetadataPublication(value: unknown, brainId: string, revision: number, wire: string): Record<string, any> {
  const item = object(value), parent = object(item.sourceParent);
  if (Object.keys(item).sort().join(",") !== "executionId,format,operation,resultPath,resultSha256,sha256,sourceParent,version" ||
      item.format !== "omni-ultra-metadata-publication" || item.version !== 1 || canonicalNativeJsonMember(wire, "version") !== "1" ||
      item.operation !== "inherited-stop" || [item.executionId, item.resultSha256, item.sha256].some(value => typeof value !== "string" || !SHA.test(value)) ||
      item.resultPath !== `engine/connected-executions/${item.executionId}/result.json` ||
      hash(omitNativeJsonObjectMember(wire, "sha256")) !== item.sha256 ||
      Object.keys(parent).sort().join(",") !== "format,metadataSha256,pointer,version" ||
      parent.format !== "omni-ultra-complete-brain-state" || parent.version !== 1 || !SHA.test(parent.metadataSha256)) {
    throw new Error("Native metadata publication has another closed same-owner Stop receipt.");
  }
  const pointer = ultraPointer(parent.pointer);
  const parentWire = canonicalNativeJsonMember(wire, "sourceParent"), pointerWire = canonicalNativeJsonMember(parentWire, "pointer");
  if (canonicalNativeJsonMember(parentWire, "version") !== "1" || canonicalNativeJsonMember(pointerWire, "version") !== "1" ||
      !/^(?:0|[1-9][0-9]*)$/.test(canonicalNativeJsonMember(pointerWire, "revision"))) {
    throw new Error("Native metadata source pointer must retain its exact integer protocol tags.");
  }
  if (pointer.owner !== `brain-ultra-complete:${hash(brainId)}` || pointer.revision >= revision || !Number.isSafeInteger(revision)) {
    throw new Error("Native metadata publication ancestry must strictly decrease the same actual owner revision.");
  }
  return item;
}

function stripped(wire: string, fields: readonly string[]): string {
  const body = object(JSON.parse(wire));
  for (const key of fields) if (Object.hasOwn(body, key)) wire = omitNativeJsonObjectMember(wire, key);
  return wire;
}

function resultMessage(value: unknown, entry: Record<string, any>, brainId: string, prefix: string, epoch: number): Record<string, any> | null {
  const result = object(value);
  if (Object.keys(result).sort().join(",") !== "actions,brainId,executionId,idempotentCompletion,inheritedNative,inputReceiptRetained,learnedRuntimeResident,message,stopped,text,turnCommitted,turnId" ||
      result.brainId !== brainId || result.executionId !== entry.id || result.turnId !== entry.rootTurnId || result.text !== prefix ||
      wholeBrainCatalogCanonical(result.actions) !== "[]" || ["stopped", "inheritedNative", "inputReceiptRetained"].some(key => result[key] !== true) ||
      ["turnCommitted", "learnedRuntimeResident", "idempotentCompletion"].some(key => result[key] !== false)) throw new Error("Native Stop result changed its exact source frontier.");
  if (!prefix) { if (result.message !== null) throw new Error("Empty Stop prefix cannot invent a message."); return null; }
  const message = object(result.message), expected = { id: hash(wholeBrainCatalogCanonical(["inherited-stopped-prefix-1", entry.id])),
    role: "brain", content: prefix, created_at: message.created_at, turn_id: entry.rootTurnId, attention_epoch: epoch,
    generation_end: "stopped", inheritedNative: { executionId: entry.id, parentId: entry.parentId, originalTurnId: entry.originalTurnId } };
  if (wholeBrainCatalogCanonical(message) !== wholeBrainCatalogCanonical(expected) || typeof message.created_at !== "string" ||
      !/(?:Z|[+-]\d\d:\d\d)$/.test(message.created_at) || !Number.isFinite(Date.parse(message.created_at))) throw new Error("Native stopped-prefix message changed its execution authorship.");
  return message;
}

function expectedConversation(before: Record<string, any>, message: Record<string, any> | null): Record<string, any> {
  if (!message) return before;
  const sequence = before.headSequence + 1;
  const row = { sequence, entryKey: `message:${message.id}`, kind: "message", createdAt: message.created_at,
    attentionEpoch: message.attention_epoch, payloadSha256: hash(wholeBrainCatalogCanonical(message)), previousSha256: before.headSha256 };
  return { ...before, totalEntries: before.totalEntries + 1, messageCount: before.messageCount + 1,
    attentionEpoch: Math.max(before.attentionEpoch, message.attention_epoch), headSequence: sequence,
    headSha256: hash(wholeBrainCatalogCanonical(row)) };
}

async function sourcePrefix(engine: string, entry: Record<string, any>): Promise<string> {
  const resumed = entry.resumeEnginePath !== undefined, logical = resumed ? entry.resumeEnginePath : entry.sourceEnginePath;
  if (typeof logical !== "string" || !logical.startsWith("engine/") || logical.includes("\\") ||
      logical.split("/").some(part => !part || part === "." || part === "..")) throw new Error("Stop capsule escapes its owned engine path.");
  let source = engine;
  for (const part of logical.slice(7).split("/")) {
    source = join(source, part); const info = await lstat(source);
    if (!info.isDirectory() || info.isSymbolicLink() || await realpath(source) !== resolve(source)) throw new Error("Stop capsule path is not independently owned.");
  }
  const files = await nativeExecutionFiles(source, entry.parentId);
  const checkpoint = resumed ? entry.resumeCheckpointId : entry.sourceCheckpointId;
  const digest = resumed ? entry.resumeManifestSha256 : entry.sourceManifestSha256;
  const manifest = files.manifests.find(item => item.name === `.execution/${checkpoint}/m-${digest}.json`)?.value;
  if (!manifest || manifest.version !== 3 || manifest.frontier.turnId !== entry.originalTurnId ||
      manifest.bindingId !== (resumed ? entry.ultraNativeResume.bindingId : entry.sourceBindingId) ||
      files.active?.checkpointId !== checkpoint || files.active?.manifestSha256 !== digest ||
      typeof manifest.presentation.publishedText !== "string") throw new Error("Stop prefix differs from its exact source capsule binding.");
  return manifest.presentation.publishedText;
}

export async function checkedMetadataPublicationHistory(engine: string, metadata: Record<string, any>, metadataText: string,
  host: Record<string, any>, options: WholeBrainCatalogReadOptions = {}): Promise<void> {
  const ancestors: UltraMetadataAncestor[] = [];
  let current = new UltraNativeHostTreeWire(checkedUltraStoreSourceText(host)), currentMetadata = metadata;
  let currentWire = current.json("metadata"), revision = current.integer("revision");
  if (currentWire !== omitNativeJsonObjectMember(metadataText, "ultra_state")) throw new Error("Native host metadata loses exact source float lexemes.");
  let admitted = Buffer.byteLength(metadataText) * 16;
  while (currentMetadata[FIELD] !== undefined) {
    options.signal?.throwIfAborted();
    const receipt = checkedMetadataPublication(currentMetadata[FIELD], metadata.brain_id, revision,
      canonicalNativeJsonMember(currentWire, FIELD));
    const pointer = ultraPointer(receipt.sourceParent.pointer);
    const path = join(engine, "ultra-state", "host", pointer.generation, "manifest.json");
    const size = Number((await lstat(path)).size);
    admitted += size * 48 + 131072;
    await admitWholeBrainCatalogMemory(options, admitted, "Ultra exact metadata-only prior-host ancestry");
    const previousManifest = await checkedUltraStore(engine, "host", pointer);
    const previous = new UltraNativeHostTreeWire(checkedUltraStoreSourceText(previousManifest));
    const previousWire = previous.json("metadata"), before = object(previous.value("metadata"));
    if (previous.integer("revision") !== pointer.revision || previous.integer("version") !== 2 ||
        previous.value("format") !== "omni-ultra-complete-brain-state" || previous.value("brainId") !== metadata.brain_id ||
        hash(previousWire) !== receipt.sourceParent.metadataSha256 || before.brain_id !== metadata.brain_id) {
      throw new Error("Metadata-only Stop lost its exact previous same-owner Complete host.");
    }
    previous.unchanged(current);
    const allowed = ["connected_executions", "conversation", "updated_at", FIELD, "ultraLiveBoundary"];
    if (stripped(previousWire, allowed) !== stripped(currentWire, allowed) || currentMetadata.ultraLiveBoundary !== undefined || !before.ultra_connected) {
      throw new Error("Metadata-only Stop changed unrelated source/configuration/learned metadata.");
    }
    if (typeof currentMetadata.updated_at !== "string" || !/(?:Z|[+-]\d\d:\d\d)$/.test(currentMetadata.updated_at) ||
        !Number.isFinite(Date.parse(currentMetadata.updated_at))) throw new Error("Native Stop metadata has no actual host publication date.");
    const queue = object(before.connected_executions), matches = connectedExecutionEntries(before).filter(entry => entry.id === receipt.executionId);
    if (matches.length !== 1 || !["queued", "suspended"].includes(matches[0]!.status)) throw new Error("Metadata-only Stop has no exact previous pending entry.");
    const entry = matches[0]!, prefix = await sourcePrefix(engine, entry);
    const resultPath = join(engine, receipt.resultPath.slice(7)), info = await lstat(resultPath);
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1) throw new Error("Native Stop result is not independently owned.");
    const result = await readWholeBrainCatalogMetadata(resultPath, options, { bytes: info.size, sha256: receipt.resultSha256 });
    if (hash(result.raw) !== receipt.resultSha256 || hash(wholeBrainCatalogCanonical(result.value)) !== receipt.resultSha256) throw new Error("Native Stop result changed its canonical receipt bytes.");
    const epoch = before.fresh_attention_boundary?.epoch ?? 0;
    if (!Number.isSafeInteger(epoch) || epoch < 0) throw new Error("Native Stop attention frontier is invalid.");
    const message = resultMessage(result.value, entry, metadata.brain_id, prefix, epoch);
    const stopped = { ...entry, status: "stopped", completion: { resultPath: receipt.resultPath, sha256: receipt.resultSha256, turnId: entry.rootTurnId } };
    const expectedQueue = { ...queue, entries: queue.entries.map((row: Record<string, any>) => row.id === entry.id ? stopped : row) };
    if (wholeBrainCatalogCanonical(currentMetadata.connected_executions) !== wholeBrainCatalogCanonical(expectedQueue) ||
        wholeBrainCatalogCanonical(currentMetadata.conversation) !== wholeBrainCatalogCanonical(expectedConversation(before.conversation, message))) {
      throw new Error("Metadata-only Stop changed another execution or more than its exact chained prefix row.");
    }
    ancestors.push(Object.freeze({ pointer: Object.freeze({ ...pointer }), manifest: previousManifest }));
    current = previous; currentMetadata = before; currentWire = previousWire; revision = pointer.revision;
  }
  const neural = ultraPointer(currentMetadata.mutable_state.pointer), memory = ultraPointer(currentMetadata.substrate.persistence.pointer);
  if (neural.revision !== revision || memory.revision !== revision) {
    ultraRuntimeIdentityOrigins(currentMetadata);
    const head = currentMetadata.runtimeIdentityRebind?.records?.at(-1);
    if (!head || revision !== head.sourceParent.revision + 1 ||
        wholeBrainCatalogCanonical(currentMetadata.mutable_state) !== wholeBrainCatalogCanonical(head.neural) ||
        wholeBrainCatalogCanonical(currentMetadata.substrate.persistence) !== wholeBrainCatalogCanonical(head.memory)) {
      throw new Error("Older native child revisions lack an exact verified metadata/identity publication boundary.");
    }
  }
  issued.set(host, Object.freeze(ancestors));
}
