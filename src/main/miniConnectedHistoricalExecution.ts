/** Quiescence-only read of inert format-9 execution history. No copy, payload decode or retirement. */
import { createHash } from "node:crypto";
import type { BigIntStats } from "node:fs";
import { lstat, opendir, realpath } from "node:fs/promises";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { canonicalBasicData } from "./basicNativeArchitecture";
import { checkedMiniConnectedBestWork } from "./miniConnectedBestWork";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember } from "./nativeJsonValues";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

const CAPSULE = /^[a-f0-9]{32}$/;
const MANIFEST = /^m-([a-f0-9]{64})\.json$/;
const ACTIVITY = /^(t|recall)-(0|[1-9][0-9]*)\.(safetensors|sqlite3)$/;
const TURN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const DIGEST = /^[a-f0-9]{64}$/;
const DIAGNOSTIC = "omni-core-delta-resume-1";
const ROOT = "omni-mini-connected-engine";
const RECOVERY_UTILITIES = new Map<string, readonly string[]>([["utility.calculate", ["evaluate"]],
  ["utility.convert", ["duration", "list", "time", "units"]]]);
const count = (value: unknown, minimum = 0): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= minimum;
const sha = (value: unknown): value is string => typeof value === "string" && DIGEST.test(value);
const digest = (value: Buffer | string) => createHash("sha256").update(value).digest("hex");
const sameStamp = (a: BigIntStats, b: BigIntStats) => a.dev === b.dev && a.ino === b.ino && a.mode === b.mode &&
  a.size === b.size && a.mtimeNs === b.mtimeNs && a.ctimeNs === b.ctimeNs && a.nlink === b.nlink;
const refuse = (reason: string): never => { throw new Error(`Connected Mini Fork needs a quiescent saved parent: ${reason}.`); };
type Row = Record<string, unknown>;
const row = (value: unknown): Row => value && typeof value === "object" && !Array.isArray(value)
  ? value as Row : refuse("malformed execution evidence");
const fields = (value: Row, required: readonly string[], optional: readonly string[] = []) =>
  required.every(key => Object.hasOwn(value, key)) && Object.keys(value).every(key => required.includes(key) || optional.includes(key));

function receipt(value: unknown, minimum = 1, extra: readonly string[] = []) {
  const data = row(value);
  if (!fields(data, ["sha256", "bytes", ...extra]) || !sha(data.sha256) || !count(data.bytes, minimum))
    return refuse("malformed historical file receipt");
  return { sha256: data.sha256, bytes: data.bytes };
}

function closedText(raw: Buffer): string {
  const text = raw.toString("utf8");
  if (!Buffer.from(text, "utf8").equals(raw) || canonicalNativeJsonMember(`{"item":${text}}`, "item") !== text)
    return refuse("noncanonical execution metadata");
  return text;
}

function closedActivityMap(value: unknown): Map<string, unknown> {
  const data = row(value);
  if (!fields(data, ["kind", "entries"]) || data.kind !== "map" || !Array.isArray(data.entries))
    return refuse("malformed historical activity map");
  const result = new Map<string, unknown>();
  for (const entry of data.entries) {
    if (!Array.isArray(entry) || entry.length !== 2 || typeof entry[0] !== "string" || result.has(entry[0]))
      return refuse("unknown or duplicate historical activity key");
    result.set(entry[0], entry[1]);
  }
  return result;
}

function checkNeuralReceiptNames(value: unknown, regions: number): void {
  let banks = 0, states: string | undefined, cohort: string | undefined;
  const stateRoles = new Set<string>(), regionRoles = new Set<string>();
  for (const [path, evidence] of Object.entries(row(value))) {
    receipt(evidence);
    if (/^mini-connected-banks\/[a-f0-9]{32}\.safetensors$/.test(path)) { banks++; continue; }
    const state = /^mini-connected-state\/([a-f0-9]{32})\/(conversation|replay|working)\.sqlite3$/.exec(path);
    if (state) {
      if (states !== undefined && states !== state[1]) refuse("mixed historical application cohorts");
      states = state[1]; stateRoles.add(state[2]!); continue;
    }
    const regional = /^mini-connected-live\/([a-f0-9]{32})\/(0|[1-9][0-9]*)-(core|activity)\.safetensors$/.exec(path);
    if (!regional || !count(Number(regional[2])) || Number(regional[2]) >= regions || cohort !== undefined && cohort !== regional[1])
      return refuse("unknown historical neural role");
    cohort = regional[1]; regionRoles.add(`${regional[2]}-${regional[3]}`);
  }
  if (banks !== 1 || stateRoles.size !== 3 || regionRoles.size !== 2 * regions)
    refuse("incomplete historical Connected Mini source roles");
}

function parseManifest(value: unknown, text: string, brainId: string, capsuleId: string, regions: number) {
  const manifest = row(value), frontier = row(manifest.frontier), binding = row(manifest.binding), worker = row(manifest.worker);
  const phases = ["single-pass", "selected-replay", "private-search"], privateSearch = manifest.phase === "private-search";
  const presentation = row(manifest.presentation), journal = row(manifest.journal), compatibility = row(manifest.runtimeCompatibility);
  if (!fields(manifest, ["format", "version", "brainId", "checkpointId", "status", "bindingId", "binding", "phase", "frontier",
      "minimumContextTokens", "journal", "files", "payload", "worker", "backend", "runtimeCompatibility", "presentation", "neuralFiles"],
      ["connectedMiniBestWork"]) ||
      manifest.format !== "omni-native-execution-checkpoint" || manifest.version !== 2 || manifest.status !== "suspended" ||
      manifest.backend !== "cpu" || manifest.brainId !== brainId || manifest.checkpointId !== capsuleId ||
      typeof manifest.phase !== "string" || !phases.includes(manifest.phase) || !count(manifest.minimumContextTokens) ||
      !fields(frontier, ["checkpointId", "turnId", "inputSha256", "lastStreamSequence", "sampledTokens", "publishedTokens", "phase", "exactSupportedResume"]) ||
      frontier.checkpointId !== capsuleId || typeof frontier.turnId !== "string" || !TURN.test(frontier.turnId) || !sha(frontier.inputSha256) ||
      frontier.phase !== (privateSearch ? "native-private-search-boundary" : "native-text-token-boundary") || frontier.exactSupportedResume !== true ||
      !count(frontier.lastStreamSequence) || !count(frontier.sampledTokens) || !count(frontier.publishedTokens) || frontier.publishedTokens > frontier.sampledTokens ||
      privateSearch && (frontier.sampledTokens !== 0 || frontier.publishedTokens !== 0 || presentation.publishedText !== "") ||
      !fields(binding, ["brainId", "turnId", "attentionEpoch", "connectedMiniSourceSha256", "connectedMiniRuntimeSha256"], ["trustedBackendExtensionsSha256"]) ||
      binding.brainId !== brainId || binding.turnId !== frontier.turnId || !count(binding.attentionEpoch) ||
      !sha(binding.connectedMiniSourceSha256) || !sha(binding.connectedMiniRuntimeSha256) ||
      Object.hasOwn(binding, "trustedBackendExtensionsSha256") && !sha(binding.trustedBackendExtensionsSha256) ||
      manifest.bindingId !== digest(canonicalBasicData(binding)) || worker.brainId !== brainId || worker.turnId !== frontier.turnId ||
      !fields(journal, ["format", "bindingId", "manifestSha256", "ownerCount", "bytes"]) || journal.format !== DIAGNOSTIC ||
      journal.bindingId !== manifest.bindingId || !sha(journal.manifestSha256) || !count(journal.ownerCount, 1) || !count(journal.bytes, 1) ||
      !fields(compatibility, ["declaration", "sha256"]) || !sha(compatibility.sha256) ||
      compatibility.sha256 !== digest(canonicalNativeJsonMember(text, ["runtimeCompatibility", "declaration"]))) {
    return refuse("unknown or malformed historical Connected Mini capsule");
  }
  if (Object.hasOwn(manifest, "connectedMiniBestWork")) checkedMiniConnectedBestWork(manifest.connectedMiniBestWork);
  const activity = closedActivityMap(manifest.payload);
  if (activity.size !== 5 || !["context", "cursor", "continuation", "globalRng", "activityClock"].every(key => activity.has(key)) ||
      row(activity.get("cursor")).kind !== (privateSearch ? "best-work-search" : "generation"))
    return refuse("unknown historical Connected Mini cursor body");
  const clock = closedActivityMap(activity.get("activityClock")), elapsed = clock.get("elapsed");
  if (clock.size !== 4 || clock.get("format") !== "omni-native-activity-clock" || clock.get("version") !== 1 ||
      clock.get("paused") !== true || typeof elapsed !== "number" || !Number.isFinite(elapsed) || elapsed < 0)
    return refuse("historical Connected Mini cursor has no exact paused clock");
  checkNeuralReceiptNames(manifest.neuralFiles, regions);
  const files = new Map<string, { sha256: string; bytes: number }>(), ordinals = new Set<number>();
  for (const [name, raw] of Object.entries(row(manifest.files))) {
    const role = ACTIVITY.exec(name), index = Number(role?.[2]);
    if (!role || !count(index) || ordinals.has(index) || role[3] !== (role[1] === "t" ? "safetensors" : "sqlite3"))
      return refuse("unknown historical activity file");
    ordinals.add(index);
    if (role[1] === "t") {
      const t = row(raw);
      if (t.device !== "cpu" || typeof t.dtype !== "string" || !/^torch\.[a-z0-9]+$/.test(t.dtype) ||
          !Array.isArray(t.shape) || !t.shape.every(axis => count(axis))) return refuse("malformed historical tensor extent");
      files.set(name, receipt(raw, 8, ["device", "shape", "dtype"]));
    } else files.set(name, receipt(raw, 100));
  }
  if (!files.size || [...ordinals].some(index => index >= files.size)) return refuse("incomplete historical activity census");
  return { bindingId: manifest.bindingId, diagnosticSha: journal.manifestSha256, diagnosticBytes: journal.bytes,
    diagnosticOwners: journal.ownerCount, files };
}

/** Selected portable bytes are stricter than inert history: the caller must
 * verify every actual role against these digest-bound receipts before copying. */
export function selectedMiniConnectedCapsuleFiles(text: string, brainId: string, capsuleId: string, regions: number) {
  return parseManifest(JSON.parse(text), closedText(Buffer.from(text, "utf8")), brainId, capsuleId, regions);
}

export function selectedMiniConnectedDiagnosticFiles(text: string, bindingId: string, owners: number) {
  const journal = row(JSON.parse(closedText(Buffer.from(text, "utf8")))), files = row(journal.files);
  if (!fields(journal, ["format", "bindingId", "includeState", "owners", "parallelTopology", "sparseContainers", "files"]) ||
      journal.format !== DIAGNOSTIC || journal.bindingId !== bindingId || journal.includeState !== false ||
      !Array.isArray(journal.owners) || journal.owners.length !== owners ||
      !Array.isArray(journal.parallelTopology) || journal.parallelTopology.length !== 0 ||
      !Array.isArray(journal.sparseContainers) || journal.sparseContainers.length !== 0 ||
      !fields(files, ["controls.safetensors", "changed.sqlite"])) return refuse("malformed historical diagnostic receipt");
  return Object.entries(files).map(([name, value]) => [name, receipt(value, name === "changed.sqlite" ? 100 : 8)] as const);
}

function closedOrdinaryMiniToolCursor(manifest: Row, turnId: string, reject: () => never, captureOwner?: string) {
  const list = (value: unknown) => {
    const data = row(value);
    if (!fields(data, ["kind", "items"]) || data.kind !== "list" || !Array.isArray(data.items)) return reject();
    return data.items as unknown[];
  };
  const payload = closedActivityMap(manifest.payload), cursor = row(payload.get("cursor"));
  if (manifest.phase !== "single-pass" || cursor.kind !== "generation") return reject();
  const cursorFields = closedActivityMap(cursor.fields);
  if (["exact_context_tokens", "exact_context_proof", "pending_activity"]
    .some(field => cursorFields.get(field) != null)) return reject();
  const conditioned = cursorFields.get("resumed_conditioning");
  if (conditioned != null) {
    // Unused read-only declarations are not effects. For that case alone,
    // retain one already learned cue, not an active capture session or grant.
    if (!captureOwner || cursorFields.get("cache") !== null) return reject();
    const cue = closedActivityMap(conditioned), tensor = row(cue.get("memoryBias")), bindings = list(cue.get("observationBindings"));
    if (cue.size !== 2 || !fields(tensor, ["kind", "file"]) || tensor.kind !== "tensor" ||
        typeof tensor.file !== "string" || !/^t-(?:0|[1-9][0-9]*)\.safetensors$/.test(tensor.file) || bindings.length !== 1)
      return reject();
    const files = row(manifest.files);
    if (!Object.hasOwn(files, tensor.file)) return reject();
    const saved = row(files[tensor.file]), shape = saved.shape;
    if (saved.device !== "cpu" || saved.dtype !== "torch.float32" || !sha(saved.sha256) || !count(saved.bytes, 8) ||
        !Array.isArray(shape) || shape.length < 1 || shape.length > 2 || shape.length === 2 && shape[0] !== 1 || !count(shape.at(-1), 1))
      return reject();
    const evidence = closedActivityMap(bindings[0]);
    const session = evidence.get("sessionId"), sequence = evidence.get("sequence"), revision = evidence.get("captureRevision");
    const packet = evidence.get("packetSha256"), episode = evidence.get("episodeAssemblyId"), step = evidence.get("generationStep");
    if (evidence.size !== 8 || evidence.get("observationKind") !== "live-sensory" || typeof session !== "string" || !TURN.test(session) ||
        !count(sequence) || !count(revision) || !sha(packet) || typeof episode !== "string" || !/^mini-region-0\/[a-f0-9]{24}$/.test(episode) ||
        !count(step) || step !== row(manifest.frontier).sampledTokens ||
        evidence.get("observationId") !== digest(["omni-live-sensory-v1", captureOwner, turnId, session, sequence, revision, packet].join("\0")))
      return reject();
  }
  const metadata = closedActivityMap(cursorFields.get("metadata"));
  for (const field of ["last_generation_sensory_observations", "last_generation_exact_memory_context"]) {
    if (metadata.has(field) && list(metadata.get(field)).length !== 0) return reject();
  }
  const continuation = closedActivityMap(payload.get("continuation"));
  const ledger = closedActivityMap(continuation.get("ledger")), activity = closedActivityMap(continuation.get("activity"));
  if (continuation.get("phase") !== "single-pass" || ledger.get("turnId") !== turnId ||
      activity.size !== 2 || !activity.has("cue") || !count(activity.get("decisionIndex"))) return reject();
  return { metadata, actions: closedActivityMap(ledger.get("actions")), initialActions: list(continuation.get("initialActions")), list };
}

/** Local snapshots may retain already consumed built-in utility results, but
 * never a pending action, a mutable grant, or an unpaired result pointer. */
export function classifyLocalMiniConnectedPause(value: unknown, brainId: string, turnId: string): "unused" | "settled-readonly" {
  const manifest = row(value), worker = row(manifest.worker), inbox = row(worker.inbox);
  const expected = row(inbox.expected), receipts = row(inbox.receipts);
  const reject = (): never => { throw new Error("This paused turn still has tool activity that a Connected Mini Recovery Point cannot restore."); };
  const empty = (part: unknown) => Array.isArray(part) && part.length === 0;
  if (!Array.isArray(worker.actions) || inbox.format !== "omni-chat-observation-frontier" || inbox.version !== 2 ||
      inbox.brainId !== brainId || inbox.turnId !== turnId || !empty(inbox.awaiting) || !empty(inbox.pending) || !Array.isArray(inbox.seen))
    return reject();
  if (!worker.actions.length && inbox.seen.length === 0 && !Object.keys(expected).length && !Object.keys(receipts).length)
    return "unused";
  if (manifest.phase !== "single-pass" || Object.hasOwn(row(manifest.binding), "trustedBackendExtensionsSha256") || !worker.actions.length ||
      inbox.seen.length !== worker.actions.length || Object.keys(expected).length !== worker.actions.length ||
      Object.keys(receipts).length !== worker.actions.length || new Set(inbox.seen).size !== inbox.seen.length)
    return reject();
  const routes = new Map<string, readonly [string, string]>();
  const workerActions = new Map<string, Row>();
  for (const value of worker.actions) {
    const action = row(value), { actionId, toolId } = action, name = action.action;
    if (action.kind !== "tool" || typeof actionId !== "string" || !CAPSULE.test(actionId) || routes.has(actionId) ||
        typeof toolId !== "string" || typeof name !== "string" ||
        !RECOVERY_UTILITIES.get(toolId)?.includes(name) ||
        action.parentPonderActionId !== undefined ||
        [action.bestWorkInlineResult, action.bestWorkDeferredResult].some(flag => flag !== undefined && flag !== false))
      return reject();
    const accepted = expected[actionId];
    if (!Array.isArray(accepted) || accepted.length !== 2 || accepted[0] !== toolId || accepted[1] !== name) return reject();
    routes.set(actionId, [toolId, name]);
    workerActions.set(actionId, action);
  }
  const observed = new Set<string>();
  for (const key of inbox.seen) {
    if (!sha(key)) return reject();
    const receipt = row(receipts[key]);
    const { neuralActionId, actionEventId, executionId, toolId, completedAt, observationId, payloadSha256 } = receipt;
    if (!fields(receipt, ["format", "brainId", "turnId", "neuralActionId", "actionEventId", "executionId",
        "toolId", "action", "completedAt", "payloadSha256", "observationId"]) ||
        receipt.format !== "omni-chat-tool-observation-v1" || receipt.brainId !== brainId || receipt.turnId !== turnId || observationId !== key ||
        !sha(payloadSha256) || typeof completedAt !== "string" || !Number.isFinite(Date.parse(completedAt)) ||
        ![neuralActionId, actionEventId, executionId].every(value => typeof value === "string" && TURN.test(value)) ||
        typeof neuralActionId !== "string" || observed.has(neuralActionId))
      return reject();
    const route = routes.get(neuralActionId);
    if (!route || route[0] !== toolId || route[1] !== receipt.action ||
        digest([receipt.format, brainId, turnId, neuralActionId, actionEventId, executionId, toolId, receipt.action,
          completedAt, payloadSha256].join("\0")) !== key)
      return reject();
    observed.add(neuralActionId);
  }
  if (observed.size !== routes.size) return reject();
  const { metadata, actions, initialActions, list } = closedOrdinaryMiniToolCursor(manifest, turnId, reject);
  const usedKeys = ["observationId", "payloadSha256", "neuralActionId", "actionEventId", "executionId", "toolId", "action", "completedAt"];
  for (const field of ["last_generation_tool_observations", "last_generation_observations"]) {
    const used = list(metadata.get(field));
    const consumed = new Set<string>();
    if (used.length !== inbox.seen.length) return reject();
    for (const item of used) {
      const binding = closedActivityMap(item), key = binding.get("observationId");
      if (!sha(key) || consumed.has(key) || !Object.hasOwn(receipts, key) ||
          binding.get("nativeDecodingUsed") !== true || !count(binding.get("generationStep")) ||
          binding.get("tokenOffset") !== binding.get("generationStep")) return reject();
      const receipt = row(receipts[key]);
      if (usedKeys.some(name => binding.get(name) !== receipt[name])) return reject();
      consumed.add(key);
    }
  }
  if (actions.size !== workerActions.size) return reject();
  const decodeActionData = (item: unknown): unknown => {
    if (item === null || typeof item === "string" || typeof item === "boolean" ||
        typeof item === "number" && Number.isFinite(item)) return item;
    const value = row(item);
    if (value.kind === "list") return list(value).map(decodeActionData);
    if (value.kind !== "map") return reject();
    return Object.fromEntries([...closedActivityMap(value)].map(([key, part]) => [key, decodeActionData(part)]));
  };
  const confirmed = new Set<string>();
  for (const item of actions.values()) {
    const action = row(decodeActionData(item)), actionId = action.actionId;
    if (typeof actionId !== "string" || confirmed.has(actionId) || !workerActions.has(actionId) ||
        !isDeepStrictEqual(action, workerActions.get(actionId))) return reject();
    confirmed.add(actionId);
  }
  for (const item of initialActions) {
    const action = row(decodeActionData(item)), actionId = action.actionId;
    if (typeof actionId !== "string" || !workerActions.has(actionId) ||
        !isDeepStrictEqual(action, workerActions.get(actionId))) return reject();
  }
  return "settled-readonly";
}

/** Keep the original decoder inputs and settled evidence byte-for-byte. They
 * cannot authorize dispatch: Resume reads current local tool grants and seeds
 * the host and native action ledgers with the already-issued action IDs. */
export function requirePortableMiniConnectedPause(value: unknown): ReturnType<typeof classifyLocalMiniConnectedPause> {
  const manifest = row(value), worker = row(manifest.worker), binding = row(manifest.binding), inbox = row(worker.inbox);
  const { brainId, turnId } = worker, { waitSeconds } = inbox;
  if (worker.imaginationGrant !== "off" || Object.hasOwn(binding, "trustedBackendExtensionsSha256") ||
      typeof brainId !== "string" || typeof turnId !== "string" ||
      !fields(inbox, ["format", "version", "brainId", "turnId", "expected", "seen", "awaiting", "pending", "receipts", "waitSeconds"]) ||
      typeof waitSeconds !== "number" || !Number.isFinite(waitSeconds) || waitSeconds < 0 || waitSeconds > 3600)
    throw new Error("A paused Connected Mini .omni cannot carry live tool grants, an invalid inbox, or trusted backend extensions.");
  const mode = classifyLocalMiniConnectedPause(manifest, brainId, turnId);
  const context = closedActivityMap(closedActivityMap(manifest.payload).get("context"));
  const tools = row(context.get("normalized_tools"));
  const unsafe = (): never => { throw new Error("A paused Connected Mini .omni requires tools off or a closed calculator/offline-conversion tool frontier."); };
  if (!fields(tools, ["kind", "items"]) || tools.kind !== "list" || !Array.isArray(tools.items))
    return unsafe();
  // These two built-in UI destinations are always present even when all
  // permission-bearing tools are off. Neither grants a host effect.
  const localActions = new Map<string, readonly string[]>([["studio.question", ["ask", "status"]],
    ["studio.settings", ["inspect-access", "open-permissions"]]]);
  const seen = new Map<string, readonly string[]>();
  let utilitySchema = false;
  for (const item of tools.items) {
    const schema = closedActivityMap(item), id = schema.get("id"), actions = row(schema.get("actions"));
    const actionList = actions.items, grant = schema.get("grant");
    if (typeof id !== "string" || seen.has(id) ||
        [...schema.keys()].some(key => !["id", "actions", "grant", "actionInputSchemas"].includes(key)) ||
        !fields(actions, ["kind", "items"]) || actions.kind !== "list" || !Array.isArray(actionList)) return unsafe();
    const local = localActions.get(id);
    if (local) {
      if (grant !== "auto" || actionList.length !== local.length || !local.every((action, index) => action === actionList[index])) return unsafe();
    } else {
      const utility = RECOVERY_UTILITIES.get(id);
      if (!utility || (grant !== "ask" && grant !== "auto" && grant !== "full") || !actionList.length ||
          new Set(actionList).size !== actionList.length || !actionList.every(action => typeof action === "string" && utility.includes(action))) return unsafe();
      utilitySchema = true;
    }
    seen.set(id, actionList);
  }
  if (mode === "settled-readonly" && !(worker.actions as Row[]).every(({ toolId, action }) =>
    seen.get(String(toolId))?.includes(String(action)))) return unsafe();
  if (mode === "unused" && utilitySchema) {
    const reject = (): never => { throw new Error("A paused Connected Mini .omni cannot carry unfinished tool activity or cursor conditioning."); };
    const { actions, initialActions, metadata, list } = closedOrdinaryMiniToolCursor(manifest, turnId, reject, brainId);
    if (actions.size || initialActions.length || ["last_generation_tool_observations", "last_generation_observations"]
      .some(field => metadata.has(field) && list(metadata.get(field)).length > 0)) return reject();
  }
  return mode;
}

const optionalStat = async (path: string): Promise<BigIntStats | undefined> => lstat(path, { bigint: true }).catch((error: NodeJS.ErrnoException) => {
  if (error.code !== "ENOENT") throw error;
  return undefined;
});

export async function requireQuiescentMiniConnectedHistory(engine: string, brainId: string, architectureSha256: string,
  regions: number, options: WholeBrainCatalogReadOptions = {}): Promise<void> {
  if (!sha(architectureSha256) || !count(regions, 2)) refuse("invalid connected source identity");
  const paths = new Map<string, BigIntStats>(), engineStat = await lstat(engine, { bigint: true });
  const watch = async (path: string, directory: boolean, extent?: number) => {
    options.signal?.throwIfAborted();
    const info = await lstat(path, { bigint: true }), original = paths.get(path);
    if (info.isSymbolicLink() || info.dev !== engineStat.dev || await realpath(path) !== path ||
        (directory ? !info.isDirectory() : !info.isFile() || info.nlink !== 1n) ||
        extent !== undefined && info.size !== BigInt(extent) || original && !sameStamp(original, info))
      return refuse("historical execution is linked, unowned or changed");
    if (!original) {
      if (!(paths.size % 64)) await admitWholeBrainCatalogMemory(options, 65_536 + (paths.size + 64) * 1024, "Mini execution path witnesses");
      paths.set(path, info);
    }
    return info;
  };
  if (!sameStamp(await watch(engine, true), engineStat)) refuse("engine ownership changed before execution review");
  const rootPath = join(engine, "brain.json"), directory = join(engine, ".execution");
  await watch(rootPath, false);
  const initial = await readWholeBrainCatalogMetadata(rootPath, options), root = row(initial.value);
  closedText(initial.raw);
  if (root.format !== ROOT || root.formatVersion !== 1 || root.brain_id !== brainId || root.architectureSha256 !== architectureSha256 ||
      ["connectedExecution", "native_execution", "ultra_execution", "connected_executions"].some(field => Object.hasOwn(root, field)))
    refuse("the actual Root selects retained or unknown execution");
  const history = await optionalStat(directory);
  if (history) {
    if (!sameStamp(await watch(directory, true), history) || await optionalStat(join(directory, "active.json")))
      refuse("legacy active execution or changed history directory");
    for await (const entry of await opendir(directory)) {
      options.signal?.throwIfAborted();
      const path = join(directory, entry.name);
      if (entry.name === "unloaded.json") {
        await watch(path, false);
        const loaded = await readWholeBrainCatalogMetadata(path, options), marker = row(loaded.value);
        closedText(loaded.raw);
        if (!fields(marker, ["brainId", "explicitLoadRequired"]) || marker.brainId !== brainId || marker.explicitLoadRequired !== true)
          refuse("malformed unloaded marker");
        continue;
      }
      // A legacy active pointer or even a hidden/temp entry is never ignored.
      if (!CAPSULE.test(entry.name) || !entry.isDirectory() || entry.isSymbolicLink()) refuse("unknown or active execution scope");
      await watch(path, true);
      const found = new Set<string>(), manifests = new Set<string>();
      for await (const component of await opendir(path)) {
        options.signal?.throwIfAborted();
        const match = MANIFEST.exec(component.name);
        if (match) manifests.add(component.name);
        else if (component.name === "diagnostic" && component.isDirectory() && !component.isSymbolicLink() || ACTIVITY.test(component.name))
          found.add(component.name);
        else refuse("unknown historical capsule member");
      }
      if (!manifests.size || !found.has("diagnostic")) refuse("incomplete historical capsule");
      let immutable: string | undefined;
      for (const name of manifests) {
        const manifestPath = join(path, name), info = await watch(manifestPath, false);
        if (info.size < 1n || info.size > BigInt(Number.MAX_SAFE_INTEGER)) refuse("invalid historical manifest extent");
        const saved = await readWholeBrainCatalogMetadata(manifestPath, options,
          { bytes: Number(info.size), sha256: MANIFEST.exec(name)![1]! });
        const text = closedText(saved.raw), data = parseManifest(saved.value, text, brainId, entry.name, regions);
        // The inbox writer may advance only worker metadata. Keep Python's
        // exact number tokens while comparing every original source field.
        const identity = digest(omitNativeJsonObjectMember(text, "worker"));
        if (immutable !== undefined && immutable !== identity || found.size !== data.files.size + 1 ||
            [...data.files.keys()].some(member => !found.has(member))) refuse("historical capsule changed its original file census");
        if (immutable !== undefined) continue;
        immutable = identity;
        for (const [name, role] of data.files) await watch(join(path, name), false, role.bytes);
        const diagnostic = join(path, "diagnostic"), manifest = join(diagnostic, "manifest.json");
        await watch(diagnostic, true);
        const diagnosticNames = new Set<string>();
        for await (const member of await opendir(diagnostic)) {
          if (!["manifest.json", "controls.safetensors", "changed.sqlite"].includes(member.name) || !member.isFile() || member.isSymbolicLink())
            refuse("unknown historical diagnostic member");
          diagnosticNames.add(member.name);
        }
        if (diagnosticNames.size !== 3) refuse("incomplete historical diagnostic census");
        const diagnosticInfo = await watch(manifest, false);
        if (diagnosticInfo.size < 1n || diagnosticInfo.size > BigInt(Number.MAX_SAFE_INTEGER)) refuse("invalid diagnostic extent");
        const selected = await readWholeBrainCatalogMetadata(manifest, options,
          { bytes: Number(diagnosticInfo.size), sha256: data.diagnosticSha });
        let bytes = BigInt(selected.raw.length);
        for (const [name, role] of selectedMiniConnectedDiagnosticFiles(closedText(selected.raw), data.bindingId, data.diagnosticOwners)) {
          await watch(join(diagnostic, name), false, role.bytes); bytes += BigInt(role.bytes);
        }
        if (bytes !== BigInt(data.diagnosticBytes)) refuse("historical journal physical extent changed");
      }
    }
  }
  await readWholeBrainCatalogMetadata(rootPath, options, { bytes: initial.raw.length, sha256: digest(initial.raw) });
  for (const [path, initial] of paths) {
    options.signal?.throwIfAborted();
    if (!sameStamp(await lstat(path, { bigint: true }), initial)) refuse("execution source changed during its bounded read");
  }
  if (!history && await optionalStat(directory)) refuse("execution appeared during the quiescence check");
  options.signal?.throwIfAborted();
}
