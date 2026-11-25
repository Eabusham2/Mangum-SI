import { createHash } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { cp, mkdtemp, mkdir, readFile, realpath, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { nativeExecutionFiles, snapshotNativeExecution } from "../src/main/executionCheckpointPortability";
import { rewriteNativeJsonValues, omitNativeJsonObjectMember } from "../src/main/nativeJsonValues";
import { collectConnectedExecutionInputs, connectedExecutionEntries, connectedMetadataWithoutAgentTurn,
  requireInheritedAgentSpawnFrontier, rewriteConnectedAgentChildQueue, validateConnectedExecutionArchive } from "../src/main/connectedExecutionPortability";
import { collectUltraStateFiles, safeUltraStatePath, stageUltraStateFiles } from "../src/main/ultraStatePortability";
import { componentEnginePath } from "../src/main/ultraConnectedCompleteHeader";
import { wholeBrainCatalogCanonical } from "../src/main/wholeBrainCatalogPortability";
import { BrainRepository } from "../src/main/brainRepository";
import { DEFAULT_CONFIG, type DiskSpaceTelemetry } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const hash = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
const canonical = (value: any): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]` : value && typeof value === "object"
  ? `{${Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, child]) => `${JSON.stringify(key)}:${canonical(child)}`).join(",")}}` : JSON.stringify(value);
const map = (value: Record<string, any>): any => ({ kind: "map", entries: Object.entries(value).map(([key, item]) => [key, item && typeof item === "object" ? map(item) : item]) });
const byteTensorFile = (name: string, data: Uint8Array): Buffer => {
  const json = JSON.stringify({ [name]: { dtype: "U8", shape: [data.length], data_offsets: [0, data.length] } });
  const header = Buffer.from(json.padEnd(Math.ceil(json.length / 8) * 8, " ")), prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(header.length)); return Buffer.concat([prefix, header, data]);
};

async function fixture(currentSeal = false, agentParent?: { brainId: string; name: string; actionId: string; operation?: "spawn" | "start" }) {
  const folder = await mkdtemp(join(tmpdir(), "omni-execution-portable-")); roots.push(folder);
  const engine = join(folder, "source"), target = join(folder, "target"), checkpointId = "c".repeat(32);
  await mkdir(join(engine, ".execution", checkpointId, "diagnostic"), { recursive: true }); await mkdir(target);
  const activityClock = { format: "omni-native-activity-clock", version: 1, elapsed: 12.25, paused: true };
  const sourceId = agentParent?.brainId ?? "source";
  const mutableState = { activeGeneration: "d".repeat(64) }, substratePersistence = { activeGeneration: "e".repeat(64) };
  const metadata = { brain_id: sourceId, ...(agentParent ? { schema_version: 1, format: "omni-cortex-engine", release_format: "stable-1.0",
    name: agentParent.name, config: {}, expert_count: 0 } : { mutable_state: mutableState,
    substrate: { persistence: substratePersistence } }), fresh_attention_boundary: null,
    ...(currentSeal ? { activity_clock: activityClock } : {}) };
  await writeFile(join(engine, "brain.json"), canonical(metadata));
  await writeFile(join(target, "brain.json"), canonical({ ...metadata, brain_id: "target" }));
  const neuralFiles: Record<string, unknown> = {};
  for (const name of ["core.safetensors", "plasticity.safetensors"]) {
    const bytes = byteTensorFile("fixture", Buffer.from(name));
    await writeFile(join(engine, name), bytes); await writeFile(join(target, name), bytes);
    neuralFiles[name] = { sha256: hash(bytes), bytes: bytes.length };
  }
  const binding = { brainId: sourceId, turnId: "turn", ...(agentParent ? {} : { mutable: mutableState,
    substrate: substratePersistence }), coreSha256: "f".repeat(64), attentionEpoch: 0 };
  const bindingId = hash(canonical(binding)), directory = join(engine, ".execution", checkpointId);
  const database = new DatabaseSync(join(directory, "diagnostic/changed.sqlite"));
  database.exec("CREATE TABLE original (owner TEXT, block INTEGER, positions BLOB, codes BLOB, PRIMARY KEY(owner,block)) WITHOUT ROWID"); database.close();
  await writeFile(join(directory, "diagnostic/controls.safetensors"), byteTensorFile("fixture", Buffer.from("controls")));
  const diagnosticFiles: Record<string, unknown> = {};
  for (const name of ["changed.sqlite", "controls.safetensors"]) {
    const data = await readFile(join(directory, "diagnostic", name)); diagnosticFiles[name] = { sha256: hash(data), bytes: data.length };
  }
  const journal = canonical({ format: "omni-core-delta-resume-1", bindingId, includeState: false,
    owners: [], parallelTopology: [], sparseContainers: [], files: diagnosticFiles });
  await writeFile(join(directory, "diagnostic/manifest.json"), journal);
  const receipt: Record<string, string> = { format: "omni-chat-tool-observation-v1", brainId: sourceId, turnId: "turn", neuralActionId: "a".repeat(32),
    actionEventId: "event", executionId: "execution", toolId: "web.search", action: "search", completedAt: "2026-10-11T00:00:00Z", payloadSha256: hash('{"outputPresent":true,"output":"source is private content"}') };
  const names = ["format", "brainId", "turnId", "neuralActionId", "actionEventId", "executionId", "toolId", "action", "completedAt", "payloadSha256"];
  const observationId = hash(names.map(key => receipt[key]).join("\0")); receipt.observationId = observationId;
  const operation = agentParent?.operation ?? "spawn";
  const actions = agentParent ? [{ actionId: agentParent.actionId, kind: "agent", toolId: "agent.fork", action: operation,
    bestWorkDeferredResult: true, arguments: { objective: "Inspect this fixture", ...(operation === "start" ? { workers: 2, bestWorkEnabled: false } : {}) } }] : [];
  const inbox = { format: "omni-chat-observation-frontier", version: 2, brainId: sourceId, turnId: "turn", expected: {
    [receipt.neuralActionId!]: ["web.search", "search"], ...(agentParent ? { [agentParent.actionId]: ["agent.fork", operation] } : {}) },
    seen: [observationId], awaiting: agentParent ? [agentParent.actionId] : [], pending: [], receipts: { [observationId]: receipt }, waitSeconds: 30 };
  const frontier = { checkpointId, turnId: "turn", inputSha256: hash("source is a user word"), lastStreamSequence: 2,
    sampledTokens: 2, publishedTokens: 2, phase: "native-text-token-boundary", exactSupportedResume: true };
  const worker = { brainId: sourceId, turnId: "turn", lastStreamSequence: 2, publishedText: "Hi", actions, inbox };
  const rngBytes = byteTensorFile("activity", Buffer.from([1, 2, 3, 4]));
  await writeFile(join(directory, "t-0.safetensors"), rngBytes);
  const payload = { kind: "map", entries: [["context", map({ clean: "source is a user word", observed: { observationId }, noise: .5 })],
    ["cursor", { kind: "generation", fields: map({}) }], ["continuation", map({})], ["globalRng", { kind: "map", entries: [
      ["cpu", { kind: "tensor", file: "t-0.safetensors" }], ["device", "cpu"], ["accelerator", null]] }]] };
  const value = { format: "omni-native-execution-checkpoint", version: 2, brainId: sourceId, checkpointId, status: "suspended", binding, bindingId,
    frontier, phase: "single-pass", minimumContextTokens: 8, worker, presentation: { input: "source is a user word", publishedText: "Hi", actions },
    files: { "t-0.safetensors": { sha256: hash(rngBytes), bytes: rngBytes.length, device: "cpu", dtype: "torch.uint8", shape: [4] } }, payload,
    journal: { bindingId, manifestSha256: hash(journal) }, neuralFiles, backend: "cpu" };
  if (currentSeal) {
    // Structural file fixture only: the native runner will independently
    // require the actual machine/build declaration, never this dummy body.
    const declaration = { format: "omni-exact-runtime-compatibility", version: 1, backend: "cpu", fixtureOnly: true };
    Object.assign(value, { runtimeCompatibility: { declaration, sha256: hash(canonical(declaration)) } });
    payload.entries.push(["activityClock", map(activityClock)]);
  }
  const text = canonical(value).replace('"noise",0.5', '"noise",0.50');
  // Canonical native Python spelling, including 30.0; these small format
  // fixtures are not a trained model or a claim of native RNG validity.
  const native = text.replace('"waitSeconds":30', '"waitSeconds":30.0').replace('"noise",0.50', '"noise",0.5');
  const manifestSha256 = hash(native);
  await writeFile(join(directory, `m-${manifestSha256}.json`), native);
  await writeFile(join(engine, ".execution/active.json"), canonical({ brainId: sourceId, checkpointId, manifestSha256 }));
  await writeFile(join(engine, ".execution/unloaded.json"), canonical({ brainId: sourceId, explicitLoadRequired: true }));
  return { folder, engine, target, checkpointId, manifestSha256, observationId, receipt, names };
}

// Structural closed-file fixture only, never a runnable/trained brain. Python
// independently validates the typed neural/activity payload before execution.
async function ultraFixture(diagnosticScopeOverrides: Record<string, unknown> = {}) {
  const f = await fixture(true), directory = join(f.engine, ".execution", f.checkpointId);
  const active = JSON.parse(await readFile(join(f.engine, ".execution/active.json"), "utf8"));
  const prior = `m-${active.manifestSha256}.json`;
  const value = JSON.parse(await readFile(join(directory, prior), "utf8"));
  const tree = (item: any): any => item === null ? ["n"] : Array.isArray(item) ? ["l", item.map(tree)] :
    typeof item === "object" ? ["d", Object.entries(item).map(([key, nested]) => [key, tree(nested)])] :
      typeof item === "string" ? ["s", item] : typeof item === "boolean" ? ["b", item] :
        Number.isInteger(item) ? ["i", String(item)] : ["f", item];
  async function store(role: string, owner: string, state: any) {
    const generation = `gen-${role === "neural" ? "1" : role === "memory" ? "2" : "3"}`.padEnd(36, role === "neural" ? "1" : role === "memory" ? "2" : "3");
    const root = join(f.engine, "ultra-state", role), folder = join(root, generation);
    await mkdir(join(folder, "blobs"), { recursive: true });
    await writeFile(join(root, "OWNER.json"), canonical({ format: "omni-ultra-state-owner", version: 1, owner }));
    await writeFile(join(folder, "generation.json"), canonical({ format: "omni-ultra-state-generation", version: 1, owner, generation, revision: 7 }));
    const stateTree = tree(state);
    const nodes = (node: any): number => 1 + (node[0] === "d" ? node[1].reduce((count: number, pair: any[]) => count + nodes(pair[1]), 0) :
      ["l", "t"].includes(node[0]) ? node[1].reduce((count: number, child: any) => count + nodes(child), 0) : 0);
    const manifest = canonical({ format: "omni-ultra-state", version: 1, owner, generation, revision: 7,
      payloadBytes: 0, nodeCount: nodes(stateTree), blobs: [], tree: stateTree });
    await writeFile(join(folder, "manifest.json"), manifest);
    return { format: "omni-ultra-state-pointer", version: 1, owner, generation, revision: 7, manifestSha256: hash(manifest) };
  }
  const neural = { format: "omni-ultra-native-neural-component", version: 1, pointer: await store("neural", "native", { fixtureOnly: true }) };
  const memory = { format: "omni-ultra-native-memory-component", version: 1, pointer: await store("memory", "memory", { fixtureOnly: true }),
    counts: { neurons: 1, assemblies: 0, synapses: 0 } };
  value.version = 3; value.ultraNative = true;
  delete value.neuralFiles; delete value.runtimeCompatibility;
  value.binding.mutable = neural; value.binding.substrate = memory;
  value.bindingId = hash(canonical(value.binding));
  value.neuralState = { format: "omni-ultra-execution-neural-binding", version: 1,
    neural, memory, parameterChecksum: value.binding.coreSha256 };
  const declaration = { format: "omni-ultra-exact-activity-runtime", version: 1, fixtureOnly: true };
  value.ultraRuntimeCompatibility = { declaration, sha256: hash(canonical(declaration)) };
  value.payload.entries = value.payload.entries.filter((pair: any[]) => !["globalRng", "cursor"].includes(pair[0]));
  value.payload.entries.push(["privateRngOwner", map({ format: "omni-ultra-private-execution-rng", version: 1,
    brainId: "source", sampler: "typed-native-cursor", host: "complete-native-parent" })]);
  value.payload.entries.push(["cursor", { kind: "ultra-generation-v1", fields: { kind: "map", entries: [["rng_state", { kind: "tensor", file: "t-0.safetensors" }]] },
    activity: { kind: "ultra-activity-v1", fields: map({ fixtureOnly: true }) } }]);
  const diagnosticPointer = await store("diagnostic", "native-delta", { fixtureOnly: true });
  const diagnosticSource = join(f.engine, "ultra-state/diagnostic"), diagnosticRoot = join(directory, "diagnostic");
  await rm(diagnosticRoot, { recursive: true });
  await cp(diagnosticSource, join(diagnosticRoot, "state"), { recursive: true });
  await rm(diagnosticSource, { recursive: true });
  await writeFile(join(diagnosticRoot, "state/CURRENT"), canonical(diagnosticPointer));
  await writeFile(join(diagnosticRoot, "state/LOCK"), Buffer.from([0]));
  const diagnosticFiles: Record<string, { sha256: string; bytes: number }> = {};
  for (const name of ["state/OWNER.json", "state/CURRENT", "state/LOCK",
    `state/${diagnosticPointer.generation}/generation.json`, `state/${diagnosticPointer.generation}/manifest.json`]) {
    const raw = await readFile(join(diagnosticRoot, name)); diagnosticFiles[name] = { sha256: hash(raw), bytes: raw.length };
  }
  const diagnostic = { format: "omni-ultra-core-delta-resume", version: 1, bindingId: value.bindingId,
    pointer: diagnosticPointer, scope: { format: "ultra-module-net-delta-v1", modules: ["decoder", "memory_bridge", "idea_adapter", "liquid"],
      packedUnit: "independent-contact-sign-and-26-strength-code", neuronControlUnit: "signed26-learned-control-code",
      substrateDeltaMeasured: false, wholeBrainDelta: false, includeResistance: false, ...diagnosticScopeOverrides }, files: diagnosticFiles };
  const diagnosticText = canonical(diagnostic); await writeFile(join(diagnosticRoot, "manifest.json"), diagnosticText);
  value.journal = { format: diagnostic.format, version: 1, bindingId: value.bindingId, manifestSha256: hash(diagnosticText) };
  const oldMetadata = JSON.parse(await readFile(join(f.engine, "brain.json"), "utf8"));
  const body = { ...oldMetadata, config: { hardware_tier: "ultra-workstation" }, mutable_state: neural,
    substrate: { persistence: memory }, ultra_execution: value };
  const pointer = await store("host", "host", { metadata: body, neural: neural.pointer, memory: memory.pointer });
  await writeFile(join(f.engine, "brain.json"), canonical({ ...body, ultra_state: {
    format: "omni-ultra-complete-brain-state", version: 1, pointer, metadataSha256: hash(canonical(body)) } }));
  await rm(join(f.engine, "core.safetensors")); await rm(join(f.engine, "plasticity.safetensors"));
  const text = canonical(value), sha = hash(text);
  await rm(join(directory, prior)); await writeFile(join(directory, `m-${sha}.json`), text);
  await writeFile(join(f.engine, ".execution/active.json"), canonical({ ...active, manifestSha256: sha }));
  return { ...f, memory, store };
}

/** Closed file shape only: not native ownership, numerical or execution proof. */
type StructuralCompleteTree = Awaited<ReturnType<typeof ultraFixture>> & { metadata: Record<string, any> };
async function structuralCompleteTree(children: StructuralCompleteTree[] = []): Promise<StructuralCompleteTree> {
  const raw = await ultraFixture();
  const f = { ...raw, folder: await realpath(raw.folder), engine: await realpath(raw.engine) };
  const original = JSON.parse(await readFile(join(f.engine, "brain.json"), "utf8"));
  delete original.ultra_state;
  if (children.length) {
    // The parent has no in-flight turn; its frozen source/current children
    // retain their own real closed diagnostic file fixtures independently.
    delete original.ultra_execution; await rm(join(f.engine, ".execution"), { recursive: true });
    const identity = { format: "omni-ultra-native-construction-identity", version: 1, constructionOwner: "structural-connected" };
    const neural = { format: "omni-ultra-native-neural-component", version: 1,
      pointer: await f.store("neural", "brain-ultra:" + hash(identity.constructionOwner), { fixtureOnly: true }) };
    const parents = [], components = [];
    for (const [index, child] of children.entries()) {
      const raw = await readFile(join(child.engine, "brain.json")), state = JSON.parse(raw.toString("utf8")), regionId = `r${index}`;
      const parent = { regionId, parentIds: [state.brain_id], sourceBrainId: state.brain_id,
        sourceEnginePath: componentEnginePath(regionId, "source"), sourceOriginalParent: state.ultra_state,
        sourceMetadataSha256: hash(raw), currentBrainId: state.brain_id,
        currentEnginePath: componentEnginePath(regionId, "current", state.ultra_state.pointer.generation),
        currentParent: state.ultra_state, currentMetadataSha256: hash(raw) };
      parents.push(parent); components.push({ regionId, parentIds: parent.parentIds, completeSha256: hash(raw), runtimeSha256: "b".repeat(64),
        nativeOwnerIds: [], qualifiedOwnerAddresses: [] });
      for (const path of [parent.sourceEnginePath, parent.currentEnginePath]) {
        await mkdir(join(f.engine, path, ".."), { recursive: true }); await cp(child.engine, join(f.engine, path), { recursive: true });
      }
    }
    components.push({ regionId: "bridge", parentIds: [], completeSha256: "c".repeat(64), runtimeSha256: "d".repeat(64), nativeOwnerIds: [], qualifiedOwnerAddresses: [] });
    const ownershipBody = { format: "omni-ultra-connected-ownership", version: 2, bridgeRegionId: "bridge", components };
    const ownership = { ...ownershipBody, sha256: hash(wholeBrainCatalogCanonical(ownershipBody)) };
    original.mutable_state = neural; original.nativeIdentity = identity;
    original.ultra_connected = { format: "omni-ultra-connected-complete-components", version: 1, ownership, neural,
      bridge: { nativeIdentity: identity, memory: original.substrate.persistence }, parents };
  }
  const host = await f.store("host", "brain-ultra-complete:" + hash(original.brain_id), { metadata: original,
    neural: original.mutable_state.pointer, memory: original.substrate.persistence.pointer });
  const metadata = { ...original, ultra_state: { format: "omni-ultra-complete-brain-state", version: 1, pointer: host,
    metadataSha256: hash(wholeBrainCatalogCanonical(original)) } };
  await writeFile(join(f.engine, "brain.json"), wholeBrainCatalogCanonical(metadata));
  return { ...f, metadata };
}

async function publishStructuralQueue(f: StructuralCompleteTree, entry: Record<string, any>): Promise<void> {
  const { ultra_state: _, ...body } = f.metadata;
  body.connected_executions = { format: "omni-connected-execution-queue", formatVersion: 1, entries: [entry] };
  const pointer = await f.store("host", "brain-ultra-complete:" + hash("source"), { metadata: body,
    neural: body.mutable_state.pointer, memory: body.substrate.persistence.pointer });
  f.metadata = { ...body, ultra_state: { format: "omni-ultra-complete-brain-state", version: 1, pointer,
    metadataSha256: hash(wholeBrainCatalogCanonical(body)) } };
  await writeFile(join(f.engine, "brain.json"), wholeBrainCatalogCanonical(f.metadata));
}

async function nativeQueuedCompleteTree(status: "complete" | "stopped" = "complete") {
    const child = await structuralCompleteTree(), f = await structuralCompleteTree([child]);
    const parent = f.metadata.ultra_connected.parents[0];
    const source = await nativeExecutionFiles(join(f.engine, parent.sourceEnginePath), "source");
    const currentEngine = join(f.engine, parent.currentEnginePath);
    const current = await nativeExecutionFiles(currentEngine, "source");
    const original = source.manifests.find(item => item.value.bindingId)?.value;
    const resumed = current.manifests.find(item => item.value.bindingId)?.value;
    if (!original || !resumed) throw new Error("Native file fixture is missing its selected original/current capsule.");
    const currentBytes = await readFile(join(currentEngine, "brain.json"));
    const currentMetadata = JSON.parse(currentBytes.toString("utf8"));
    const id = "9".repeat(64), rootTurnId = "connected-turn";
    const resultPath = `connected-executions/${id}/result.json`, result = canonical({ turnId: rootTurnId, text: "Complete" });
    await mkdir(join(f.engine, "connected-executions", id), { recursive: true });
    await writeFile(join(f.engine, resultPath), result);
    const entry = { id, rootTurnId, parentId: "source", regionPath: [parent.regionId],
      sourceEnginePath: "engine/" + parent.sourceEnginePath, sourceCheckpointId: source.active!.checkpointId,
      sourceManifestSha256: source.active!.manifestSha256, sourceBindingId: original.bindingId,
      originalTurnId: original.frontier.turnId, historyParentId: "source", historyHumanMessageId: "original-human",
      rootHumanMessageId: "connected-human", status, backend: "cpu", lineage: [],
      resumeEnginePath: "engine/" + parent.currentEnginePath, resumeCheckpointId: current.active!.checkpointId,
      resumeManifestSha256: current.active!.manifestSha256,
      ultraNativeResume: { format: "omni-ultra-connected-resume-source", version: 1,
        currentParent: currentMetadata.ultra_state, currentMetadataSha256: hash(currentBytes), bindingId: resumed.bindingId },
      completion: { resultPath: "engine/" + resultPath, sha256: hash(result), turnId: rootTurnId } };
    const publish = () => publishStructuralQueue(f, entry);
    await publish();
    return { f, parent, entry, resultPath, result, publish };
}

describe("authenticated native execution portability", () => {
  it.each(["spawn", "start"] as const)("copies the committed parent for its exact selected %s without adopting its saved reply", async selected => {
    const root = await mkdtemp(join(tmpdir(), "omni-agent-fork-snapshot-")); roots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    // Host document plus inert native file structure only: no model constructor.
    const parent = await repository.create({ ...DEFAULT_CONFIG, name: "Native agent snapshot fixture" });
    const actionId = "b".repeat(32), source = await fixture(false, { brainId: parent.id, name: parent.name, actionId, operation: selected });
    const parentEngine = join(repository.brainDirectory(parent.id), "engine");
    await cp(source.engine, parentEngine, { recursive: true });
    const operation = { signal: new AbortController().signal,
      checkpoint: async () => undefined, checkDisk: async () => ({} as DiskSpaceTelemetry) };
    const boundary = { checkpointId: source.checkpointId, turnId: "turn", actionId };
    await expect(repository.forkCommittedForAgent(parent.id, "Wrong action", { ...boundary, actionId: "d".repeat(32) }, operation)).rejects.toThrow(/selected pending Spawn/);
    expect((await repository.list()).map(brain => brain.id)).toEqual([parent.id]);
    const active = join(parentEngine, ".execution", "active.json"), pointer = await readFile(active, "utf8");
    const racedCheckpoint = join(parentEngine, ".execution", source.checkpointId);
    const originalManifest = await readFile(join(racedCheckpoint, `m-${source.manifestSha256}.json`), "utf8");
    const changed = originalManifest.replace('"phase":"single-pass"', '"phase":"selected-replay"');
    const changedPath = join(racedCheckpoint, `m-${hash(changed)}.json`);
    await writeFile(changedPath, changed);
    try {
      const racing = { ...operation, async checkpoint(progress?: { phase?: string }) {
        if (progress?.phase === "promoting") await writeFile(active, canonical({ ...JSON.parse(pointer), manifestSha256: hash(changed) }));
      } };
      await expect(repository.forkCommittedForAgent(parent.id, "Stale snapshot", boundary, racing)).rejects.toThrow(/source changed/);
      expect((await repository.list()).map(brain => brain.id)).toEqual([parent.id]);
    } finally {
      await writeFile(active, pointer);
      await rm(changedPath);
    }
    const child = await repository.forkCommittedForAgent(parent.id, "Child", boundary, operation);
    const childEngine = join(repository.brainDirectory(child.id), "engine");
    const original = await nativeExecutionFiles(parentEngine, parent.id);
    expect(original.active?.manifestSha256).toBe(source.manifestSha256);
    expect((await nativeExecutionFiles(childEngine, child.id)).active).toBeUndefined();
    expect((await nativeExecutionFiles(join(childEngine, "origin"), parent.id)).active).toBeUndefined();
    expect(child.lineage.parentId).toBe(parent.id);
    expect(await readFile(join(childEngine, "core.safetensors"))).toEqual(await readFile(join(parentEngine, "core.safetensors")));
    const ordinary = await repository.fork(parent.id, "Ordinary");
    expect((await nativeExecutionFiles(join(repository.brainDirectory(ordinary.id), "engine"), ordinary.id)).active?.checkpointId)
      .toBe(source.checkpointId);
  });
  it("retains only the exact selected prompt-free native idle speech files through staging", async () => {
    const f = await structuralCompleteTree(), { ultra_state: _, ultra_execution: _chat, ...body } = f.metadata;
    await rm(join(f.engine, ".execution"), { recursive: true });
    const jobId = "4".repeat(32), checkpointId = "5".repeat(32), prefix = `idle-speech/${jobId}/${checkpointId}`;
    const tensor = byteTensorFile("activity", Buffer.from([1, 2, 3, 4]));
    const files = { "t-0.safetensors": { sha256: hash(tensor), bytes: tensor.length, device: "cpu", shape: [4], dtype: "torch.uint8" } };
    const binding = { neural: body.mutable_state, memory: body.substrate.persistence,
      parameterChecksum: "6".repeat(64), attentionEpoch: 0, trustedBackendExtensionsSha256: "7".repeat(64) };
    const declaration = { format: "omni-ultra-exact-activity-runtime", version: 1, fixtureOnly: true };
    const idle = { format: "omni-native-idle-speech-checkpoint", version: 1, kind: "ultra", brainId: "source", jobId, checkpointId,
      status: "suspended", phase: "idle-speech", promptFree: true, promptTokenCount: 0, backend: "cpu", minimumContextTokens: 16,
      source: { idleCycleIndex: 0, attentionEpoch: 0, traceId: "8".repeat(32), parameterChecksumBefore: "9".repeat(64), parameterChecksumAfter: "6".repeat(64) },
      binding, bindingId: hash(canonical({ brainId: "source", jobId, kind: "ultra", binding })), files,
      payload: { kind: "map", entries: [
        ["cursor", { kind: "ultra-generation-v1", fields: { kind: "map", entries: [["rng_state", { kind: "tensor", file: "t-0.safetensors" }], ["token_budget", null]] },
          activity: { kind: "ultra-activity-v1", fields: map({ fixtureOnly: true }) } }],
        ["continuation", map({ fixtureOnly: true })], ["activityClock", map({ elapsed: 1.25, paused: true })],
        ["privateRngOwner", map({ format: "omni-ultra-private-execution-rng", version: 1, brainId: "source", sampler: "typed-native-cursor", host: "complete-native-parent" })]
      ] }, ultraRuntimeCompatibility: { declaration, sha256: hash(canonical(declaration)) } };
    body.ultra_idle_speech = idle;
    const pointer = await f.store("host", "brain-ultra-complete:" + hash("source"), { metadata: body,
      neural: body.mutable_state.pointer, memory: body.substrate.persistence.pointer });
    const encoded = canonical(idle), selected = `${prefix}/m-${hash(encoded)}.json`;
    await mkdir(join(f.engine, prefix), { recursive: true });
    await writeFile(join(f.engine, selected), encoded); await writeFile(join(f.engine, prefix, "t-0.safetensors"), tensor);
    await writeFile(join(f.engine, prefix, "unselected-old-attempt.txt"), "not selected");
    await writeFile(join(f.engine, "brain.json"), canonical({ ...body, ultra_state: { format: "omni-ultra-complete-brain-state", version: 1,
      pointer, metadataSha256: hash(canonical(body)) } }));
    const source = await collectUltraStateFiles(f.engine, "source");
    expect([...source.files.keys()].filter(name => name.startsWith("idle-speech/"))).toEqual([selected, `${prefix}/t-0.safetensors`]);
    const target = join(f.folder, "idle-selected-staged"); await mkdir(target);
    await stageUltraStateFiles(source, target, { checkDisk: async () => undefined });
    expect(await readFile(join(target, selected), "utf8")).toBe(encoded);
    await expect(readFile(join(target, prefix, "unselected-old-attempt.txt"))).rejects.toMatchObject({ code: "ENOENT" });
    await writeFile(join(f.engine, prefix, "t-0.safetensors"), Buffer.from("changed source"));
    await expect(collectUltraStateFiles(f.engine, "source")).rejects.toThrow(/checksum\/size/);
  });
  it("stages native inherited SOURCE/CURRENT capsules and canonical completion without legacy aliases", async () => {
    const { f, parent, entry, resultPath, result, publish } = await nativeQueuedCompleteTree();
    const archive = await collectUltraStateFiles(f.engine, "source");
    expect(archive.files.has(resultPath)).toBe(true);
    expect([...archive.files.keys()].some(name => name.includes("connected-execution-inputs") || /core\.safetensors$/.test(name))).toBe(false);
    const target = join(f.folder, "native-queue-staged"); await mkdir(target);
    const staged = await stageUltraStateFiles(archive, target, { checkDisk: async () => undefined });
    expect(staged.metadataSha256).toBe(archive.metadataSha256);
    expect(await readFile(join(target, resultPath), "utf8")).toBe(result);
    entry.resumeEnginePath = "engine/unregistered"; await publish();
    await expect(collectUltraStateFiles(f.engine, "source")).rejects.toThrow(/selected SOURCE\/CURRENT/);
    entry.resumeEnginePath = "engine/" + parent.currentEnginePath;
    entry.completion.resultPath = "engine/unowned/result.json"; await publish();
    await expect(collectUltraStateFiles(f.engine, "source")).rejects.toThrow(/canonical engine-owned/);
  });
  it.each(["complete", "stopped"] as const)("retains nested historical %s authors only through the exact ORIGINAL queue lineage", async (status) => {
    const inner = await nativeQueuedCompleteTree(status), outer = await structuralCompleteTree([inner.f]);
    const parent = outer.metadata.ultra_connected.parents[0], prefix = "engine/" + parent.sourceEnginePath.slice(0, -7) + "/";
    const prior = inner.entry, entry = { ...prior, id: "8".repeat(64), rootTurnId: "outer-turn",
      regionPath: [parent.regionId, ...prior.regionPath],
      sourceEnginePath: prefix + prior.sourceEnginePath, resumeEnginePath: prefix + prior.resumeEnginePath,
      lineage: [{ parentId: parent.sourceBrainId, executionId: prior.id, generationSha256: parent.sourceMetadataSha256 }],
      completion: { ...prior.completion, resultPath: prefix + prior.completion.resultPath } };
    await publishStructuralQueue(outer, entry);
    const source = await collectUltraStateFiles(outer.engine, "source");
    const preserved = parent.sourceEnginePath + "/" + inner.resultPath;
    expect(source.files.has(preserved)).toBe(true);
    expect(source.files.has(`connected-executions/${entry.id}/result.json`)).toBe(false);
    const target = join(outer.folder, "historical-queue-staged"); await mkdir(target);
    await stageUltraStateFiles(source, target, { checkDisk: async () => undefined });
    expect(JSON.parse(await readFile(join(target, preserved), "utf8")).turnId).toBe(prior.rootTurnId);
    entry.lineage[0]!.executionId = "7".repeat(64); await publishStructuralQueue(outer, entry);
    await expect(collectUltraStateFiles(outer.engine, "source")).rejects.toThrow(/exact preserved ORIGINAL/);
  });
  it("retains exact recursive SOURCE/CURRENT complete file closures and frozen child diagnostics", async () => {
    const a = await structuralCompleteTree(), b = await structuralCompleteTree(), inner = await structuralCompleteTree([a, b]);
    const outer = await structuralCompleteTree([inner, a]);
    const source = await collectUltraStateFiles(outer.engine, "source"), paths = [...source.files.keys()];
    const header = outer.metadata.ultra_connected;
    for (const parent of header.parents) for (const path of [parent.sourceEnginePath, parent.currentEnginePath]) {
      expect(paths).toContain(path + "/brain.json"); expect(paths).toContain(path + "/ultra-state/neural/OWNER.json");
    }
    const nested = header.parents[0].currentEnginePath + "/" + inner.metadata.ultra_connected.parents[0].currentEnginePath;
    expect(paths).toContain(nested + "/brain.json");
    expect(paths.some(path => path.startsWith(nested + "/.execution/") && path.endsWith("/diagnostic/manifest.json"))).toBe(true);
    expect(paths.every(safeUltraStatePath)).toBe(true);
    const destination = join(outer.folder, "recursive-staged"); await mkdir(destination);
    const staged = await stageUltraStateFiles(source, destination, { checkDisk: async () => undefined });
    expect([...staged.files.keys()]).toEqual(paths);
    const selected = nested + "/brain.json", before = await readFile(source.files.get(selected)!);
    await writeFile(join(destination, selected), "isolated destination changed");
    expect(await readFile(source.files.get(selected)!)).toEqual(before);
  });
  it("refuses changed recursive metadata and symlinked current child engines before staging", async () => {
    const a = await structuralCompleteTree(), b = await structuralCompleteTree(), joined = await structuralCompleteTree([a, b]);
    const source = await collectUltraStateFiles(joined.engine, "source"), first = joined.metadata.ultra_connected.parents[0];
    const metadata = join(joined.engine, first.sourceEnginePath, "brain.json"), before = await readFile(metadata);
    await writeFile(metadata, Buffer.concat([before, Buffer.from(" ")]));
    const destination = join(joined.folder, "never-staged"); await mkdir(destination);
    await expect(stageUltraStateFiles(source, destination, { checkDisk: async () => undefined })).rejects.toThrow(/changed/);
    await expect(readFile(join(destination, "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });
    await writeFile(metadata, before);
    const selected = join(joined.engine, first.currentEnginePath), outside = join(joined.folder, "outside-current");
    await rename(selected, outside); await symlink(outside, selected, "dir");
    await expect(collectUltraStateFiles(joined.engine, "source")).rejects.toThrow(/unowned/);
  });
  it("collects only the exact Ultra global parent and children, not newer convenience pointers", async () => {
    const f = await ultraFixture();
    await writeFile(join(f.engine, "ultra-state/memory/CURRENT"), "uncommitted newer child is not the parent authority");
    const archive = await collectUltraStateFiles(f.engine, "source");
    expect(archive.files.size).toBe(9);
    expect([...archive.files.keys()].every(safeUltraStatePath)).toBe(true);
    expect([...archive.files.keys()].some(name => name.endsWith("CURRENT") || name.includes("core.safetensors"))).toBe(false);
    expect(archive.parent.format).toBe("omni-ultra-complete-brain-state");
    await expect(collectUltraStateFiles(f.engine, "foreign")).rejects.toThrow("different brain");
    await writeFile(join(f.engine, "ultra-state/memory", f.memory.pointer.generation, "manifest.json"), "corrupt child");
    await expect(collectUltraStateFiles(f.engine, "source")).rejects.toThrow();
  });
  it("stages exact same-identity Ultra files independently without legacy tensors or overwrites", async () => {
    const f = await ultraFixture(), source = await collectUltraStateFiles(f.engine, "source");
    const destination = join(f.folder, "native-staging"); await mkdir(destination);
    const checks: number[] = [];
    const staged = await stageUltraStateFiles(source, destination, { checkDisk: async bytes => { checks.push(bytes); } });
    expect(checks).toHaveLength(1); expect(checks[0]).toBeGreaterThan(0);
    expect(staged.metadataSha256).toBe(source.metadataSha256);
    expect([...staged.files.keys()]).toEqual([...source.files.keys()]);
    await expect(readFile(join(destination, "core.safetensors"))).rejects.toMatchObject({ code: "ENOENT" });
    await expect(stageUltraStateFiles(source, destination, { checkDisk: async () => undefined })).rejects.toThrow("cannot overwrite");
    const name = [...source.files.keys()].find(name => name.endsWith("manifest.json"))!;
    const original = await readFile(source.files.get(name)!);
    await writeFile(staged.files.get(name)!, "changed isolated destination");
    expect(await readFile(source.files.get(name)!)).toEqual(original);
  });
  it("refuses forged or changed Ultra source inventories before copying any file", async () => {
    const f = await ultraFixture(), source = await collectUltraStateFiles(f.engine, "source");
    const options = { checkDisk: async () => { throw new Error("must not start staging"); } };
    await expect(stageUltraStateFiles({ ...source }, join(f.folder, "not-created"), options)).rejects.toThrow("unchanged main-verified");
    const files = source.files as Map<string, string>, name = [...files.keys()][0]!;
    files.set(name, join(f.folder, "foreign-private-file"));
    await expect(stageUltraStateFiles(source, join(f.folder, "not-created"), options)).rejects.toThrow("unchanged main-verified");
  });
  it("validates Ultra's explicit native parent closure/private RNG without old tensor aliases", async () => {
    const f = await ultraFixture();
    const result = await nativeExecutionFiles(f.engine, "source");
    expect(result.manifests[0]!.value.version).toBe(3);
    expect(result.manifests[0]!.value.neuralFiles).toBeUndefined();
    await expect(snapshotNativeExecution(f.engine, f.target, { sourceBrainId: "source", targetBrainId: "target" }))
      .rejects.toThrow(/complete native parent\/owner rebind/);
    await writeFile(join(f.engine, "ultra-state/memory", f.memory.pointer.generation, "manifest.json"), "corrupt");
    await expect(nativeExecutionFiles(f.engine, "source")).rejects.toThrow();
  });
  it("rejects a hash-valid native diagnostic that overstates its module-only evidence", async () => {
    const f = await ultraFixture({ wholeBrainDelta: true });
    await expect(nativeExecutionFiles(f.engine, "source")).rejects.toThrow("overstates");
  });
  it("refuses a native diagnostic directory symlink even when its recorded bytes agree", async () => {
    const f = await ultraFixture(), source = join(f.engine, ".execution", f.checkpointId, "diagnostic/state");
    const outside = join(f.folder, "outside-diagnostic");
    await rename(source, outside); await symlink(outside, source, "dir");
    await expect(nativeExecutionFiles(f.engine, "source")).rejects.toThrow("unsafe directory");
  });
  it("retains the new runtime seal and exact paused clock and refuses a mismatched selected clock", async () => {
    const f = await fixture(true), before = (await nativeExecutionFiles(f.engine, "source")).manifests[0]!.value;
    await snapshotNativeExecution(f.engine, f.target, { sourceBrainId: "source", targetBrainId: "target" });
    const after = (await nativeExecutionFiles(f.target, "target")).manifests[0]!.value;
    expect(after.runtimeCompatibility).toEqual(before.runtimeCompatibility);
    expect(after.payload.entries.find((entry: any) => entry[0] === "activityClock")).toEqual(before.payload.entries.find((entry: any) => entry[0] === "activityClock"));
    const metadata = JSON.parse(await readFile(join(f.target, "brain.json"), "utf8")); metadata.activity_clock.elapsed += 1;
    await writeFile(join(f.target, "brain.json"), canonical(metadata));
    await expect(nativeExecutionFiles(f.target, "target")).rejects.toThrow(/paused activity clock/);
  });
  it("preserves numeric lexemes and user words when replacing one typed identity", () => {
    const text = '{"brainId":"source","control":1.0,"nested":{"name":"source"}}';
    expect(rewriteNativeJsonValues(text, new Map([[JSON.stringify(["brainId"]), '"target"']]))).toBe('{"brainId":"target","control":1.0,"nested":{"name":"source"}}');
    expect(() => rewriteNativeJsonValues('{"x":1,"x":2}', new Map())).toThrow(/duplicate/);
    expect(omitNativeJsonObjectMember('{"nested":{"a":1.0,"b":[2e-07,"ultra_state"]},"ultra_state":{"pointer":1}}', "ultra_state"))
      .toBe('{"nested":{"a":1.0,"b":[2e-07,"ultra_state"]}}');
  });
  it("validates and rebinds a sealed cursor/evidence baseline without copying source authority", async () => {
    const f = await fixture();
    const before = await readFile(join(f.engine, ".execution/active.json"), "utf8");
    expect((await nativeExecutionFiles(f.engine, "source")).manifests).toHaveLength(1);
    await snapshotNativeExecution(f.engine, f.target, { sourceBrainId: "source", targetBrainId: "target" });
    const copied = await nativeExecutionFiles(f.target, "target");
    const manifest = copied.manifests[0]!;
    expect(manifest.value.binding.brainId).toBe("target");
    expect(manifest.value.worker.inbox.seen).not.toContain(f.observationId);
    expect(manifest.value.payload.entries.find((pair: any) => pair[0] === "context")[1].entries.find((pair: any) => pair[0] === "clean")[1]).toBe("source is a user word");
    expect(await readFile(join(f.engine, ".execution/active.json"), "utf8")).toBe(before);
    expect(manifest.value.worker.inbox.receipts[manifest.value.worker.inbox.seen[0]].executionId).toBe("execution");
    expect(manifest.text).toContain('"noise",0.5');
  });
  it("validates an opaque archive inventory without creating a filesystem model owner", async () => {
    const f = await fixture(), source = await nativeExecutionFiles(f.engine, "source");
    const archive = await nativeExecutionFiles(join(f.folder, "never-created"), "source", { executionFiles: source.files,
      metadataPath: join(f.engine, "brain.json"), neuralPaths: { "core.safetensors": join(f.engine, "core.safetensors"),
        "plasticity.safetensors": join(f.engine, "plasticity.safetensors") } });
    expect(archive.active).toEqual(source.active); expect(archive.files.size).toBe(source.files.size);
  });
  it.each(["spawn", "start"] as const)("authenticates the inherited %s alias and leaves each original pending reply with the root", async operation => {
    const sourceId = "source", sourceActionId = "b".repeat(32), id = "d".repeat(64);
    const current = await fixture(false, { brainId: sourceId, name: "Sealed Source", actionId: sourceActionId, operation });
    const f = await fixture(false, { brainId: sourceId, name: "Sealed Source", actionId: sourceActionId, operation });
    const initialName = join(f.engine, ".execution", f.checkpointId, `m-${f.manifestSha256}.json`);
    const original = JSON.parse(await readFile(initialName, "utf8"));
    original.worker.actions = []; original.presentation.actions = [];
    original.worker.inbox.awaiting = []; delete original.worker.inbox.expected[sourceActionId];
    const raw = canonical(original), sourceManifestSha256 = hash(raw);
    await rename(initialName, join(f.engine, ".execution", f.checkpointId, `m-${sourceManifestSha256}.json`));
    await writeFile(join(f.engine, ".execution", f.checkpointId, `m-${sourceManifestSha256}.json`), raw);
    await writeFile(join(f.engine, ".execution/active.json"), canonical({ brainId: sourceId, checkpointId: f.checkpointId, manifestSha256: sourceManifestSha256 }));
    const runtime = join(f.folder, "current"), engine = join(f.folder, "engine");
    await cp(current.engine, runtime, { recursive: true }); await mkdir(engine);
    for (const name of ["conversation.sqlite3", "state/replay.sqlite3", "state/working-memory.sqlite3"]) {
      await mkdir(join(runtime, name, ".."), { recursive: true });
      const db = new DatabaseSync(join(runtime, name)); db.exec("CREATE TABLE fixture(value TEXT)"); db.close();
    }
    const runtimeFiles = Object.fromEntries(await Promise.all(["brain.json", "core.safetensors", "plasticity.safetensors",
      "conversation.sqlite3", "state/replay.sqlite3", "state/working-memory.sqlite3"].map(async name => {
        const bytes = await readFile(join(runtime, name)); return [name, { bytes: bytes.length, sha256: hash(bytes) }];
      })));
    const entry = { id, rootTurnId: "root-turn", parentId: sourceId, originalTurnId: "turn", regionPath: ["region"],
      sourceEnginePath: "source", sourceCheckpointId: f.checkpointId, sourceManifestSha256, sourceBindingId: original.bindingId,
      resumeEnginePath: "current", resumeCheckpointId: current.checkpointId, resumeManifestSha256: current.manifestSha256,
      status: "suspended", lineage: [], runtimeFiles, historyParentId: sourceId,
      historyHumanMessageId: "human", rootHumanMessageId: "root-human", backend: "cpu" };
    const sibling = { ...entry, id: "f".repeat(64), rootTurnId: "other-turn", regionPath: ["other"], status: "queued" };
    const history = { ...entry, id: "c".repeat(64), rootTurnId: "old-turn", status: "stopped" };
    const topology = { format: "immutable-learned-owners", pointer: "keep" };
    const metadata = { brain_id: "root", connected_regions: topology,
      connected_executions: { format: "omni-connected-execution-queue", formatVersion: 1, entries: [entry, sibling, history] } };
    const boundary = { inheritedExecutionId: id, turnId: entry.rootTurnId, checkpointId: current.checkpointId,
      actionId: hash(JSON.stringify(["inherited-new-effect-1", "root", id, sourceActionId])).slice(0, 32) };
    await expect(requireInheritedAgentSpawnFrontier(engine, metadata, "root", boundary)).resolves.toBeUndefined();
    await expect(requireInheritedAgentSpawnFrontier(engine, metadata, "root", { ...boundary, actionId: sourceActionId })).rejects.toThrow(/root\/action/);
    const child = connectedMetadataWithoutAgentTurn(metadata, id);
    expect(connectedExecutionEntries(metadata)).toEqual([entry, sibling, history]);
    expect(connectedExecutionEntries(child)).toEqual([history]);
    expect(child.connected_regions).toBe(topology);
    expect(connectedExecutionEntries(JSON.parse(rewriteConnectedAgentChildQueue(canonical(metadata), id)))).toEqual([history]);
  });

  it("preserves and authenticates original plus re-suspended regional runtime closure", async () => {
    const f = await fixture();
    for (const name of ["conversation.sqlite3", "state/replay.sqlite3", "state/working-memory.sqlite3"]) {
      await mkdir(join(f.engine, name, ".."), { recursive: true });
      const database = new DatabaseSync(join(f.engine, name)); database.exec("CREATE TABLE fixture(value TEXT)"); database.close();
    }
    const runtime = join(f.folder, "regional-runtime"), engine = join(f.folder, "engine");
    await cp(f.engine, runtime, { recursive: true }); await mkdir(engine);
    const original = (await nativeExecutionFiles(f.engine, "source")).manifests[0]!.value;
    const entry = { id: "a".repeat(64), rootTurnId: "ancestral-turn", parentId: "source", originalTurnId: "turn", regionPath: ["region"],
      sourceEnginePath: "source", sourceCheckpointId: f.checkpointId, sourceManifestSha256: f.manifestSha256,
      sourceBindingId: original.bindingId, resumeEnginePath: "regional-runtime", resumeCheckpointId: f.checkpointId,
      resumeManifestSha256: f.manifestSha256, status: "suspended", lineage: [], historyParentId: "source",
      historyHumanMessageId: "human", rootHumanMessageId: "merged-human", backend: "cpu" };
    const metadata = { brain_id: "merged", connected_executions: { format: "omni-connected-execution-queue", formatVersion: 1, entries: [entry] } };
    const closure = await collectConnectedExecutionInputs(engine, metadata);
    expect([...closure.keys()].some(name => name.startsWith("connected-execution-inputs/source/.execution/"))).toBe(true);
    expect([...closure.keys()].some(name => name.startsWith("connected-execution-inputs/regional-runtime/.execution/"))).toBe(true);
    const lookup = (name: string) => { const sourcePath = closure.get(name.slice("engine/".length)); return sourcePath ? { name, sourcePath } : undefined; };
    await expect(validateConnectedExecutionArchive(metadata, "engine", lookup)).resolves.toBeUndefined();
    closure.delete(`connected-execution-inputs/regional-runtime/.execution/${f.checkpointId}/t-0.safetensors`);
    await expect(validateConnectedExecutionArchive(metadata, "engine", lookup)).rejects.toThrow(/missing/);
  });
  it("rejects payload corruption, undeclared activity and wrong neural generation before publication", async () => {
    const f = await fixture();
    await writeFile(join(f.engine, ".execution", f.checkpointId, "t-999.safetensors"), "unexpected");
    await expect(nativeExecutionFiles(f.engine, "source")).rejects.toThrow(/unmanifested/);
    await rm(join(f.engine, ".execution", f.checkpointId, "t-999.safetensors"));
    await writeFile(join(f.engine, "core.safetensors"), "corrupt");
    await expect(snapshotNativeExecution(f.engine, f.target, { sourceBrainId: "source", targetBrainId: "target" })).rejects.toThrow(/checksum/);
  });
  it("rejects a hash-valid safetensor whose activity geometry disagrees with its descriptor", async () => {
    const f = await fixture(), directory = join(f.engine, ".execution", f.checkpointId);
    const pointer = JSON.parse(await readFile(join(f.engine, ".execution/active.json"), "utf8"));
    const priorName = `m-${pointer.manifestSha256}.json`, value = JSON.parse(await readFile(join(directory, priorName), "utf8"));
    value.files["t-0.safetensors"].shape = [5];
    const text = canonical(value), digest = hash(text);
    await rm(join(directory, priorName)); await writeFile(join(directory, `m-${digest}.json`), text);
    await writeFile(join(f.engine, ".execution/active.json"), canonical({ ...pointer, manifestSha256: digest }));
    await expect(nativeExecutionFiles(f.engine, "source")).rejects.toThrow(/geometry/);
    await expect(snapshotNativeExecution(f.engine, f.target, { sourceBrainId: "source", targetBrainId: "target" })).rejects.toThrow(/geometry/);
    await expect(readFile(join(f.target, ".execution/active.json"))).rejects.toMatchObject({ code: "ENOENT" });
  });
});
