/** Main-owned native identity staging; never a cursor-only rename. */
import { lstat, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { isAbsolute, join, resolve } from "node:path";
import { streamFileSha256 } from "./streamingZip";
import { ultraPointer } from "./executionCheckpointPortability";
import { collectUltraStateFiles, type NativeUltraStateArchive } from "./ultraStatePortability";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { ENGINE_REQUEST_NO_DEADLINE } from "./engineSupervisor";
import { consumeUltraRebindManifest, type UltraRebindFileManifest } from "./ultraRebindManifest";
import { connectedExecutionEntries, connectedMetadataWithoutAgentTurn } from "./connectedExecutionPortability";

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/;
const retainedStages = new WeakMap<object, string>();
/** Only a supervised request for this exact fresh stage can issue custody. */
export function pendingUltraStageRetirement(error: unknown): string | undefined {
  return error !== null && typeof error === "object" ? retainedStages.get(error) : undefined;
}
const hash = (value: Uint8Array): string => createHash("sha256").update(value).digest("hex");
const object = (value: unknown): Record<string, any> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native identity receipt requires a closed object.");
  return value as Record<string, any>;
};
const canonical = (value: unknown): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]` :
  value !== null && typeof value === "object" ? `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}` : JSON.stringify(value);
const same = (first: unknown, second: unknown): boolean => canonical(first) === canonical(second);

export interface UltraCompleteRebindTransport {
  request(method: "stage_ultra_complete_rebind", params: {
    source_engine: string; destination_engine: string; new_brain_id: string; new_brain_name?: string;
    omit_agent_checkpoint_id?: string; omit_agent_turn_id?: string; omit_agent_action_id?: string;
    omit_agent_inherited_execution_id?: string;
  }, timeoutMs: number, signal?: AbortSignal): Promise<unknown>;
}
export type CommittedAgentForkBoundary = Readonly<{ checkpointId: string; turnId: string; actionId: string; inheritedExecutionId?: string }>;
export interface UltraRebindFile { path: string; bytes: number; sha256: string }
interface UltraCompleteRebindBase {
  format: "omni-ultra-complete-rebind-result";
  sourceBrainId: string;
  brainId: string;
  sourceParent: Record<string, unknown>;
  parent: Record<string, unknown>;
  learnedOwnerIdsPreserved: true;
  modelConstructed: false;
}
export type UltraCompleteRebindReceipt = UltraCompleteRebindBase & (
  { version: 1; files: readonly UltraRebindFile[] } |
  { version: 2; fileManifest: UltraRebindFileManifest });
const verifiedInventories = new WeakMap<UltraCompleteRebindReceipt, { root: string; files: ReadonlyMap<string, Readonly<{ bytes: number; sha256: string }>> }>();
/** Transport may be retired. Only the exact issued receipt can read its sealed
 * inventory, one descriptor at a time; callers must copy with this SHA. */
export function* verifiedUltraRebindFiles(receipt: UltraCompleteRebindReceipt): Iterable<Readonly<{
  relativePath: string; sourcePath: string; bytes: number; sha256: string;
}>> {
  const issued = verifiedInventories.get(receipt);
  if (!issued) throw new Error("Native copy requires its exact main-verified staging receipt.");
  for (const [relativePath, descriptor] of issued.files) yield Object.freeze({ relativePath,
    sourcePath: join(issued.root, ...relativePath.split("/")), ...descriptor });
}

function relativeFile(value: unknown): value is string {
  return typeof value === "string" && value.length > 0 && !isAbsolute(value) && !value.includes("\\") &&
    !value.includes(":") && !/[\x00-\x1f]/.test(value) && value.split("/").every(part => part && part !== "." && part !== "..");
}

function nativeIdentity(value: unknown): Record<string, unknown> {
  const identity = object(value);
  if (Object.keys(identity).sort().join(",") !== "constructionOwner,format,version" ||
      identity.format !== "omni-ultra-native-construction-identity" || identity.version !== 1 ||
      typeof identity.constructionOwner !== "string" || !identity.constructionOwner ||
      identity.constructionOwner.includes("\0") || Buffer.byteLength(identity.constructionOwner) > 1024) {
    throw new Error("Native identity staging requires its exact immutable construction lineage.");
  }
  return identity;
}

function checkedReceipt(raw: unknown, source: NativeUltraStateArchive, targetId: string): UltraCompleteRebindReceipt {
  const value = object(raw);
  const inventoryKey = value.version === 2 ? "fileManifest" : "files";
  if (Object.keys(value).sort().join(",") !== `brainId,${inventoryKey},format,learnedOwnerIdsPreserved,modelConstructed,parent,sourceBrainId,sourceParent,version` ||
      value.format !== "omni-ultra-complete-rebind-result" || ![1, 2].includes(value.version) || value.sourceBrainId !== source.brainId ||
      value.brainId !== targetId || value.learnedOwnerIdsPreserved !== true || value.modelConstructed !== false) {
    throw new Error("Native identity staging did not return the exact requested no-model receipt.");
  }
  const sourceParent = ultraPointer(value.sourceParent), parent = ultraPointer(value.parent);
  if (!same(sourceParent, source.parent.pointer) || parent.revision <= sourceParent.revision) {
    throw new Error("Native identity receipt is not bound to its original accepted parent.");
  }
  if (value.version === 1) {
    if (!Array.isArray(value.files)) throw new Error("Native identity receipt omits its file inventory.");
    const names = new Set<string>();
    for (const rawFile of value.files) {
      const file = checkedFileRecord(rawFile);
      if (names.has(file.path)) throw new Error("Native identity receipt repeats a file.");
      names.add(file.path);
    }
    if (!names.has("brain.json")) throw new Error("Native identity receipt omits the authoritative parent metadata.");
  } else {
    const manifest = object(value.fileManifest);
    if (Object.keys(manifest).sort().join(",") !== "bytes,entries,path,sha256" || manifest.path !== ".ultra-stage-receipt.jsonl" ||
        !Number.isSafeInteger(manifest.bytes) || manifest.bytes <= 0 || !Number.isSafeInteger(manifest.entries) || manifest.entries < 1 ||
        typeof manifest.sha256 !== "string" || !SHA.test(manifest.sha256)) throw new Error("Native identity receipt has an invalid streamed file manifest.");
  }
  return value as UltraCompleteRebindReceipt;
}

function checkedFileRecord(raw: unknown): UltraRebindFile {
  const file = object(raw);
  if (Object.keys(file).sort().join(",") !== "bytes,path,sha256" || !relativeFile(file.path) ||
      file.path === ".ultra-stage-receipt.jsonl" || !Number.isSafeInteger(file.bytes) || file.bytes < 0 ||
      typeof file.sha256 !== "string" || !SHA.test(file.sha256)) throw new Error("Native identity receipt has an unsafe or invalid file.");
  return file as UltraRebindFile;
}

async function checkFile(root: string, file: UltraRebindFile): Promise<void> {
  const parts = file.path.split("/");
  for (let end = 1; end < parts.length; end += 1) {
    const directory = await lstat(join(root, ...parts.slice(0, end)));
    if (!directory.isDirectory() || directory.isSymbolicLink()) throw new Error("Native identity file traverses an unsafe directory.");
  }
  const path = join(root, ...parts), before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1n || before.size !== BigInt(file.bytes) ||
      await streamFileSha256(path) !== file.sha256) throw new Error("Native identity file differs from its exact receipt.");
  const after = await lstat(path, { bigint: true });
  if (before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs ||
      !after.isFile() || after.isSymbolicLink() || after.nlink !== 1n) throw new Error("Native identity file changed during verification.");
}

/** The worker exclusively creates destination; its caller owns repository rollback/publication. */
export async function stageUltraCompleteRebind(transport: UltraCompleteRebindTransport, sourceEngine: string,
  destinationEngine: string, sourceBrainId: string, brainId: string,
  options: WholeBrainCatalogReadOptions & { checkDisk(bytes: number): Promise<void>; targetName?: string;
    agentFork?: CommittedAgentForkBoundary }): Promise<UltraCompleteRebindReceipt> {
  if (!ID.test(sourceBrainId) || !ID.test(brainId) || sourceBrainId === brainId || resolve(sourceEngine) === resolve(destinationEngine)) {
    throw new Error("Native identity staging requires distinct explicit source and destination identities.");
  }
  if (options.targetName !== undefined && (!options.targetName || options.targetName.length > 120 || /[\x00-\x1f\x7f]/.test(options.targetName))) {
    throw new Error("Native identity staging requires a valid destination display name.");
  }
  options.signal?.throwIfAborted();
  try {
    await lstat(destinationEngine);
    throw new Error("Native identity destination must not already exist.");
  } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
  const source = await collectUltraStateFiles(sourceEngine, sourceBrainId, options);
  const sourceMetadata = object(JSON.parse((await readFile(source.metadataSourcePath)).toString("utf8")));
  const agentFork = options.agentFork;
  const inherited = agentFork?.inheritedExecutionId;
  const inheritedEntry = inherited !== undefined ? connectedExecutionEntries(sourceMetadata).find(entry => entry.id === inherited) : undefined;
  if (agentFork && (!/^[a-f0-9]{32}$/.test(agentFork.checkpointId) || !/^[a-f0-9]{32}$/.test(agentFork.actionId) || !ID.test(agentFork.turnId) ||
      (inherited === undefined ? sourceMetadata.ultra_execution?.checkpointId !== agentFork.checkpointId || sourceMetadata.ultra_execution?.status !== "suspended" ||
        sourceMetadata.ultra_execution?.frontier?.turnId !== agentFork.turnId :
        !SHA.test(inherited) || inheritedEntry?.status !== "suspended" || inheritedEntry.rootTurnId !== agentFork.turnId ||
        inheritedEntry.resumeCheckpointId !== agentFork.checkpointId || sourceMetadata.ultra_execution != null))) {
    throw new Error("Native agent identity staging lost its exact selected suspended source.");
  }
  const constructionIdentity = nativeIdentity(sourceMetadata.nativeIdentity);
  let bytes = (await lstat(source.metadataSourcePath)).size;
  for (const path of source.files.values()) bytes += (await lstat(path)).size;
  if (!Number.isSafeInteger(bytes + 16 * 1024 * 1024)) throw new Error("Native identity staging exceeds exact storage accounting.");
  // The worker separately admits every actual source/ledger/runtime file.
  await options.checkDisk(bytes + 16 * 1024 * 1024);
  let result: unknown;
  try {
    result = await transport.request("stage_ultra_complete_rebind", {
      source_engine: resolve(sourceEngine), destination_engine: resolve(destinationEngine), new_brain_id: brainId,
      ...(options.targetName === undefined ? {} : { new_brain_name: options.targetName }),
      ...(agentFork ? { omit_agent_checkpoint_id: agentFork.checkpointId, omit_agent_turn_id: agentFork.turnId,
        omit_agent_action_id: agentFork.actionId } : {}),
      ...(inherited === undefined ? {} : { omit_agent_inherited_execution_id: inherited })
    }, ENGINE_REQUEST_NO_DEADLINE, options.signal);
  } catch (error) {
    const data = error !== null && typeof error === "object" ? (error as { data?: Record<string, unknown> }).data : undefined;
    if (data?.nativeStageRetirementPending === true && data.sourceUnaffected === true && data.stagePath === resolve(destinationEngine)) {
      retainedStages.set(error as object, resolve(destinationEngine));
    }
    throw error;
  }
  const receipt = checkedReceipt(result, source, brainId);
  const root = await lstat(destinationEngine);
  if (!root.isDirectory() || root.isSymbolicLink()) throw new Error("Native identity staging returned an unsafe destination.");
  let declared: Set<string>, retireTransport: (() => Promise<void>) | undefined;
  const verifiedFiles = new Map<string, Readonly<{ bytes: number; sha256: string }>>();
  if (receipt.version === 2) {
    const transportFiles = await consumeUltraRebindManifest(destinationEngine, receipt.fileManifest, async value => {
      const file = checkedFileRecord(value);
      options.signal?.throwIfAborted(); await checkFile(destinationEngine, file);
      verifiedFiles.set(file.path, Object.freeze({ bytes: file.bytes, sha256: file.sha256 }));
      return file.path;
    }, options);
    declared = transportFiles.names; retireTransport = transportFiles.dispose;
  } else {
    const memory = receipt.files.reduce((total, file) => total + Buffer.byteLength(file.path) * 3 + 1024, 65536);
    await admitWholeBrainCatalogMemory(options, memory, "native copy retained legacy transport inventory");
    declared = new Set();
    for (const file of receipt.files) {
      options.signal?.throwIfAborted(); await checkFile(destinationEngine, file); declared.add(file.path);
      verifiedFiles.set(file.path, Object.freeze({ bytes: file.bytes, sha256: file.sha256 }));
    }
  }
  if (!declared.has("brain.json")) throw new Error("Native identity receipt omits the authoritative parent metadata.");
  const destination = await collectUltraStateFiles(destinationEngine, brainId, options);
  const targetMetadata = object(JSON.parse((await readFile(destination.metadataSourcePath)).toString("utf8")));
  if (!same(receipt.parent, destination.parent.pointer) || !same(constructionIdentity, nativeIdentity(targetMetadata.nativeIdentity)) ||
      !same(sourceMetadata.mutable_state, targetMetadata.mutable_state) ||
      !same(sourceMetadata.substrate?.persistence, targetMetadata.substrate?.persistence)) {
    throw new Error("Native identity staging changed the original learned owners or component pointers.");
  }
  if (options.targetName !== undefined && (targetMetadata.name !== options.targetName || targetMetadata.config?.name !== options.targetName)) {
    throw new Error("Native identity staging did not seal the requested destination name.");
  }
  if (agentFork && (targetMetadata.ultra_execution !== undefined || [...declared].some(path => path.startsWith(".execution/")))) {
    throw new Error("Native agent stage cannot adopt the parent's suspended invocation or runtime lease.");
  }
  if (inherited !== undefined && !same(targetMetadata.connected_executions,
      connectedMetadataWithoutAgentTurn(sourceMetadata, inherited).connected_executions)) {
    throw new Error("Native agent stage changed historical queue custody or adopted a live inherited turn.");
  }
  if ([...destination.files.keys()].some(name => !declared.has(name)) ||
      hash(await readFile(source.metadataSourcePath)) !== source.metadataSha256) {
    throw new Error("Native identity staging lost a declared component or its exact source boundary.");
  }
  await retireTransport?.();
  Object.freeze(receipt.parent); Object.freeze(receipt.sourceParent);
  if (receipt.version === 2) Object.freeze(receipt.fileManifest);
  else { for (const file of receipt.files) Object.freeze(file); Object.freeze(receipt.files); }
  Object.freeze(receipt);
  verifiedInventories.set(receipt, { root: destinationEngine, files: verifiedFiles });
  return receipt;
}
