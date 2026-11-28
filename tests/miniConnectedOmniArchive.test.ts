import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, expect, it } from "vitest";
import { canonicalBasicData } from "../src/main/basicNativeArchitecture";
import { validateMiniConnectedOmniArchive, writeMiniConnectedOmniArchive, type MiniConnectedOmniManifest } from "../src/main/miniConnectedOmniArchive";
import { extractStreamingZip, writeStreamingZip, type ExtractedZipArchive } from "../src/main/streamingZip";
import { assertOmniBundleFeatures, NATIVE_CONNECTED_MINI_GRAPH_REQUIRED_FEATURE } from "../src/main/wholeBrainCatalogArchive";

const feature = "native-connected-mini-graph-v1";
const id = "joined-mini", architectureSha256 = "a".repeat(64);
const brain = { id, name: "Joined Mini", lineage: { rootId: id, parentIds: ["left-mini", "right-mini"], generation: 0 } };
const digest = (bytes: Buffer | string) => createHash("sha256").update(bytes).digest("hex");
const stagedRoots: string[] = [];
afterEach(async () => { for (const root of stagedRoots.splice(0)) await rm(root, { recursive: true, force: true }); });

async function stage() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-omni-envelope-")));
  stagedRoots.push(root);
  const file = async (name: string, raw: string | Buffer) => {
    const path = join(root, ...name.split("/"));
    await mkdir(dirname(path), { recursive: true }); await writeFile(path, raw, { flag: "wx" }); return path;
  };
  const sqlite = async (name: string, marker: string) => {
    const path = join(root, ...name.split("/")); await mkdir(dirname(path), { recursive: true });
    const db = new DatabaseSync(path);
    try { db.exec("PRAGMA journal_mode=DELETE; CREATE TABLE rows(contents TEXT)"); db.prepare("INSERT INTO rows VALUES (?)").run(marker); }
    finally { db.close(); }
    return path;
  };
  const currentRoot = `{ "brain_id": ${JSON.stringify(id)}, "format":"omni-mini-connected-engine", "formatVersion":1, "architectureSha256":"${architectureSha256}", "selectedLinkBank": { "count": 1.0 } }\n`;
  const originRoot = currentRoot.replace("1.0", "0.0");
  const currentDoc = JSON.stringify({ ...brain, releaseFormat: "stable-1.0", schemaVersion: 1, config: { coordinate: -0.25 } }) + "\n";
  const originDoc = currentDoc.replace("Joined Mini", "Original Mini");
  await file(`sources/current/${id}/engine/brain.json`, currentRoot);
  await file(`sources/origin/${id}/engine/brain.json`, originRoot);
  await file(`sources/current/${id}/engine/artifacts/record.txt`, "original trusted artifact bytes");
  await file(`sources/current/${id}/engine/mcp-tasks/receipts/bound.json`, '{"retained":true}');
  await mkdir(join(root, "sources", "origin", id, "engine", "artifacts")); // Empty folders have no archive payload.
  const conversationLedgerPath = await sqlite("host/conversation.sqlite3", "retained conversation");
  const activityLedgerPath = await sqlite("host/activity.sqlite3", "retained activity");
  const originalLedgers = { originConversationLedgerPath: await sqlite("host/origin-conversation.sqlite3", "original conversation"),
    originActivityLedgerPath: await sqlite("host/origin-activity.sqlite3", "original activity") };
  const learningWorkspaceDirectory = join(root, "host", "learning");
  await sqlite("host/learning/inventory.sqlite3", "retained learning");
  const learned = "exact retained source", learnedSha = digest(learned);
  await file(`host/learning/blobs/${learnedSha}.data`, learned);
  const source = { brain, connectedMini: { version: 1 as const, architectureSha256,
    currentRootSha256: digest(currentRoot), originRootSha256: digest(originRoot) },
    current: { storageDirectory: join(root, "sources", "current", id), documentPath: await file("host/current.json", currentDoc) },
    origin: { storageDirectory: join(root, "sources", "origin", id), documentPath: await file("host/origin.json", originDoc) },
    conversationLedgerPath, activityLedgerPath, learningWorkspaceDirectory };
  const destination = join(root, "bundle.omni");
  return { root, source, destination, currentRoot, originRoot, currentDoc, originDoc, learnedSha, originalLedgers };
}

function birthOnly(f: Awaited<ReturnType<typeof stage>>) {
  return { ...f.source, ...f.originalLedgers, mode: "origin-portable" as const, brain: { ...brain, name: "Original Mini" },
    current: f.source.origin, connectedMini: { ...f.source.connectedMini, currentRootSha256: f.source.connectedMini.originRootSha256 },
    conversationLedgerPath: f.originalLedgers.originConversationLedgerPath, activityLedgerPath: f.originalLedgers.originActivityLedgerPath,
    learningWorkspaceDirectory: undefined };
}

async function repack(root: string, original: ExtractedZipArchive, edit: (files: Map<string, Buffer>, manifest: Record<string, unknown>) => void) {
  const files = new Map<string, Buffer>();
  for (const [name, entry] of original.entries) if (!["manifest.json", "checksums.sha256"].includes(name)) files.set(name, await readFile(entry.path));
  const manifest = JSON.parse((await readFile(original.entries.get("manifest.json")!.path)).toString("utf8"));
  edit(files, manifest);
  manifest.files = Object.fromEntries([...files].map(([name, raw]) => [name, { sha256: digest(raw), bytes: raw.length }]));
  files.set("manifest.json", Buffer.from(JSON.stringify(manifest)));
  files.set("checksums.sha256", Buffer.from([...files].map(([name, raw]) => `${digest(raw)}  ${name}`).sort().join("\n") + "\n"));
  const rewritten = join(root, "rewritten.omni");
  await writeStreamingZip(rewritten, [...files].map(([name, contents]) => ({ name, contents })));
  return extractStreamingZip(rewritten, root);
}

it("streams exact current, origin and host bytes in the distinct connected Mini format2 envelope", async () => {
  const f = await stage();
  await writeMiniConnectedOmniArchive(f.destination, f.source);
  const archive = await extractStreamingZip(f.destination, f.root);
  const payload = await validateMiniConnectedOmniArchive(archive);
  expect(NATIVE_CONNECTED_MINI_GRAPH_REQUIRED_FEATURE).toBe(feature);
  expect(assertOmniBundleFeatures(payload.manifest)).toBe(2);
  expect(payload.manifest).toMatchObject({ requiredFeatures: ["whole-brain-catalog-closure-v1", feature], format: "omni-brain",
    formatVersion: 2, mode: "current-portable", brain, savedInstance: { version: 1, content: "unsanitized" }, connectedMini: f.source.connectedMini });
  expect([...archive.entries.keys()].sort()).toEqual([
    "manifest.json", "checksums.sha256", "model-card.md", "state/brain.json", "origin/state/brain.json", "conversation/ledger.sqlite3", "activity/ledger.sqlite3",
    `connected-mini/current/${id}/engine/brain.json`, `connected-mini/current/${id}/engine/artifacts/record.txt`,
    `connected-mini/current/${id}/engine/mcp-tasks/receipts/bound.json`, `connected-mini/origin/${id}/engine/brain.json`,
    "learning-workspace/inventory.sqlite3", `learning-workspace/blobs/${f.learnedSha}.data`
  ].sort());
  expect(await readFile(join(payload.current.storageDirectory, "engine", "brain.json"), "utf8")).toBe(f.currentRoot);
  expect(await readFile(join(payload.origin.storageDirectory, "engine", "brain.json"), "utf8")).toBe(f.originRoot);
  expect(await readFile(payload.current.documentPath, "utf8")).toBe(f.currentDoc);
  expect(await readFile(payload.origin.documentPath, "utf8")).toBe(f.originDoc);
  expect(await readFile(payload.conversationLedgerPath)).toEqual(await readFile(f.source.conversationLedgerPath));
  expect(await readFile(payload.activityLedgerPath)).toEqual(await readFile(f.source.activityLedgerPath));
  expect(await readFile(join(payload.learningWorkspaceDirectory!, "blobs", `${f.learnedSha}.data`), "utf8")).toBe("exact retained source");
  expect(payload.originConversationLedgerPath).toBeUndefined();
  expect(payload.originActivityLedgerPath).toBeUndefined();
});

it.each(["different native Root", "foreign payload", "missing origin", "unbound origin mode", "unknown mode", "missing feature", "local inline custody"])("rejects %s even when all checksums are recomputed", async variant => {
  const f = await stage();
  await writeMiniConnectedOmniArchive(f.destination, f.source);
  const template = await extractStreamingZip(f.destination, f.root);
  const changed = await repack(f.root, template, (files, manifest) => {
    if (variant === "different native Root") files.set(`connected-mini/current/${id}/engine/brain.json`, Buffer.from(f.originRoot));
    if (variant === "foreign payload") files.set("tensors/core.safetensors", Buffer.from("not this variant"));
    if (variant === "missing origin") files.delete(`connected-mini/origin/${id}/engine/brain.json`);
    if (variant === "unbound origin mode") manifest.mode = "origin-portable";
    if (variant === "unknown mode") manifest.mode = "private-referenced";
    if (variant === "missing feature") manifest.requiredFeatures = ["whole-brain-catalog-closure-v1"];
    if (variant === "local inline custody") files.set(`connected-mini/current/${id}/engine/.mini-connected-inline-receipts/original.json`, Buffer.from("{}"));
  });
  await expect(validateMiniConnectedOmniArchive(changed)).rejects.toThrow(/Root|namespace|missing|portable|local tool authority/i);
});

const recoveryId = "recovery-one";
const snapshotRoot = (point: string, owner = id) => `${point}/mini-connected/${owner}/engine/brain.json`;
async function recoverySource(f: Awaited<ReturnType<typeof stage>>, pointRoot = Buffer.from(f.currentRoot),
  engineFiles: ReadonlyMap<string, Buffer> = new Map()) {
  const directory = join(f.root, "host", "recovery-points");
  const document = Buffer.from(JSON.stringify({ ...brain, releaseFormat: "stable-1.0", schemaVersion: 1,
    config: { architectureChoice: "mini", nativeArchitecture: { formatVersion: 9, sha256: architectureSha256 } } }) + "\n");
  const conversation = await readFile(f.source.conversationLedgerPath), activity = await readFile(f.source.activityLedgerPath);
  const components = [digest(pointRoot), digest(conversation), digest(activity)];
  const meta = Buffer.from(JSON.stringify({ id: recoveryId, brainId: id, checksum: digest(document),
    engineChecksum: digest(components.join(":")), checkpointComponentSha256: components,
    connectedMini: { version: 1, architectureSha256, metadataSha256: digest(pointRoot) } }));
  const receipts = new Map<string, Buffer>([[`${recoveryId}.json`, document], [`${recoveryId}.meta.json`, meta], [snapshotRoot(recoveryId), pointRoot],
    [`${recoveryId}/conversation/ledger.sqlite3`, conversation], [`${recoveryId}/activity/ledger.sqlite3`, activity],
    [`${recoveryId}/learning-workspace/inventory.sqlite3`, await readFile(join(f.source.learningWorkspaceDirectory, "inventory.sqlite3"))],
    [`${recoveryId}/learning-workspace/blobs/${f.learnedSha}.data`, await readFile(join(f.source.learningWorkspaceDirectory, "blobs", `${f.learnedSha}.data`))]]);
  for (const [name, bytes] of engineFiles) receipts.set(`${dirname(snapshotRoot(recoveryId))}/${name}`, bytes);
  for (const [name, bytes] of receipts) {
    const path = join(directory, ...name.split("/")); await mkdir(dirname(path), { recursive: true }); await writeFile(path, bytes, { flag: "wx" });
  }
  return { directory, receipts, source: { ...f.source, mode: "private-archive" as const, recoveryPointsDirectory: directory } };
}

function savedPause(state: "closed" | "pending" | "unconsumed" | "unused" | "unselected" = "closed",
  capture?: "saved" | "foreign-owner" | "missing-cue") {
  const checkpointId = "1".repeat(32), turnId = "original-turn", actionId = "2".repeat(32);
  const map = (record: Record<string, unknown>) => ({ kind: "map", entries: Object.entries(record) });
  const list = (...items: unknown[]) => ({ kind: "list", items });
  const encode = (value: unknown) => Buffer.from(canonicalBasicData(value));
  const role = (bytes: Buffer) => ({ sha256: digest(bytes), bytes: bytes.length });
  const tensor = Buffer.alloc(8), sqlite = Buffer.alloc(100);
  const routes = { toolId: "utility.calculate", action: "evaluate" };
  const proposal = { ...routes, kind: "tool", source: "brain", actionId, arguments: { expression: "1 + 1" } };
  const format = "omni-chat-tool-observation-v1", actionEventId = "original-event", executionId = "original-execution";
  const completedAt = "2026-01-01T00:00:00Z", payloadSha256 = digest('{"value":2}');
  const observationId = digest([format, id, turnId, actionId, actionEventId, executionId, routes.toolId, routes.action, completedAt, payloadSha256].join("\0"));
  const receipt = { format, brainId: id, turnId, neuralActionId: actionId, actionEventId, executionId,
    ...routes, completedAt, payloadSha256, observationId };
  const unused = state === "unused" || state === "unselected", actions = unused ? [] : [proposal];
  const consumed = unused ? list() : list(map({ ...receipt, generationStep: 2, tokenOffset: 2, nativeDecodingUsed: state !== "unconsumed" }));
  const sessionId = "original-capture", sequence = 1, captureRevision = 2, packetSha256 = digest("learned private packet");
  const captureId = digest(["omni-live-sensory-v1", capture === "foreign-owner" ? "another-mini" : id, turnId, sessionId,
    sequence, captureRevision, packetSha256].join("\0"));
  const captureCue = capture && map({ memoryBias: { kind: "tensor", file: capture === "missing-cue" ? "t-1.safetensors" : "t-0.safetensors" },
    observationBindings: list(map({ observationId: captureId, observationKind: "live-sensory", sessionId, sequence, captureRevision,
      packetSha256, episodeAssemblyId: `mini-region-0/${"a".repeat(24)}`, generationStep: 3 })) });
  const base = { format: "omni-mini-connected-engine", formatVersion: 1, brain_id: id, architectureSha256, selectedRegions: [{}, {}] };
  const sourceRootSha256 = digest(encode(base));
  const binding = { brainId: id, turnId, attentionEpoch: 0, connectedMiniSourceSha256: sourceRootSha256, connectedMiniRuntimeSha256: digest("runtime") };
  const bindingId = digest(encode(binding));
  const diagnostic = encode({ format: "omni-core-delta-resume-1", bindingId, includeState: false, owners: [{}], parallelTopology: [], sparseContainers: [],
    files: { "controls.safetensors": role(tensor), "changed.sqlite": role(sqlite) } });
  const neuralPaths = [`mini-connected-banks/${checkpointId}.safetensors`, ...["conversation", "replay", "working"].map(name => `mini-connected-state/${checkpointId}/${name}.sqlite3`),
    ...[0, 1].flatMap(index => ["core", "activity"].map(name => `mini-connected-live/${checkpointId}/${index}-${name}.safetensors`))];
  const manifest = encode({ format: "omni-native-execution-checkpoint", version: 2, status: "suspended", backend: "cpu", brainId: id, checkpointId,
    phase: "single-pass", minimumContextTokens: 1, binding, bindingId,
    frontier: { checkpointId, turnId, phase: "native-text-token-boundary", exactSupportedResume: true,
      inputSha256: digest("exact input"), lastStreamSequence: 8, sampledTokens: 3, publishedTokens: 2 },
    presentation: { input: "exact input", publishedText: "prefix", actions },
    worker: { brainId: id, turnId, publishedText: "prefix", lastStreamSequence: 8, imaginationGrant: "off", actions, inbox: {
      format: "omni-chat-observation-frontier", version: 2, brainId: id, turnId, waitSeconds: 30,
      awaiting: state === "pending" ? [actionId] : [], pending: [], seen: unused ? [] : [observationId],
      expected: unused ? {} : { [actionId]: [routes.toolId, routes.action] }, receipts: unused ? {} : { [observationId]: receipt } } },
    journal: { format: "omni-core-delta-resume-1", bindingId, manifestSha256: digest(diagnostic), ownerCount: 1, bytes: diagnostic.length + tensor.length + sqlite.length },
    runtimeCompatibility: { declaration: {}, sha256: digest("{}") },
    neuralFiles: Object.fromEntries(neuralPaths.map(path => [path, role(tensor)])),
    files: { "t-0.safetensors": { ...role(tensor), device: "cpu", shape: capture ? [1, 32] : [], dtype: "torch.float32" } },
    payload: map({ globalRng: null, activityClock: map({ format: "omni-native-activity-clock", version: 1, elapsed: 2, paused: true }),
      context: map({ normalized_tools: list(map({ id: routes.toolId, actions: list(routes.action), grant: "auto" })) }),
      cursor: { kind: "generation", fields: map({ metadata: map({ last_generation_tool_observations: consumed, last_generation_observations: consumed }),
        ...(captureCue ? { cache: null, resumed_conditioning: captureCue } : {}) }) },
      continuation: map({ phase: "single-pass", ledger: map({ turnId, actions: map(state === "unused" ? {} : { original: map({ ...proposal, arguments: map(proposal.arguments) }) }) }),
        activity: map({ cue: null, decisionIndex: 3 }), initialActions: list() }) }) });
  const manifestSha256 = digest(manifest), prefix = `.execution/${checkpointId}`;
  const root = encode({ ...base, connectedExecution: { format: "omni-mini-connected-execution-selection", version: 1, checkpointId, turnId,
    sourceRootSha256, manifestSha256, bytes: manifest.length } });
  return { root, files: new Map([[`${prefix}/m-${manifestSha256}.json`, manifest], [`${prefix}/t-0.safetensors`, tensor],
    [`${prefix}/diagnostic/manifest.json`, diagnostic], [`${prefix}/diagnostic/controls.safetensors`, tensor], [`${prefix}/diagnostic/changed.sqlite`, sqlite]]) };
}

it.each([["current", "closed", undefined], ["recovery point", "closed", undefined], ["current", "unused", undefined],
  ["current", "unused", "saved"], ["recovery point", "unused", "saved"]] as const)("round-trips tools-on paused %s with %s activity and %s capture", async (scope, state, capture) => {
  const f = await stage(), selected = savedPause(state, capture);
  let source: Parameters<typeof writeMiniConnectedOmniArchive>[1] = f.source;
  if (scope === "recovery point") source = (await recoverySource(f, selected.root, selected.files)).source;
  else {
    const engine = join(source.current.storageDirectory, "engine");
    for (const [name, bytes] of selected.files) {
      const path = join(engine, name); await mkdir(dirname(path), { recursive: true }); await writeFile(path, bytes);
    }
    await writeFile(join(engine, "brain.json"), selected.root);
    source = { ...source, connectedMini: { ...source.connectedMini, currentRootSha256: digest(selected.root) } };
  }
  await writeMiniConnectedOmniArchive(f.destination, source);
  const payload = await validateMiniConnectedOmniArchive(await extractStreamingZip(f.destination, f.root));
  expect(payload.hasPausedRecoveryPoints).toBe(scope === "recovery point" ? true : undefined);
  const engine = scope === "recovery point" ? join(payload.recoveryPointsDirectory!, dirname(snapshotRoot(recoveryId))) : join(payload.current.storageDirectory, "engine");
  expect(await readFile(join(engine, "brain.json"))).toEqual(selected.root);
  for (const [name, bytes] of selected.files) expect(await readFile(join(engine, name))).toEqual(bytes);
});

it.each(["pending", "unconsumed", "unselected"] as const)("does not export a private Recovery Point with %s tool activity", async state => {
  const f = await stage(), selected = savedPause(state), recovery = await recoverySource(f, selected.root, selected.files);
  await expect(writeMiniConnectedOmniArchive(f.destination, recovery.source)).rejects.toThrow(/tool activity/i);
});

it.each([["unused", "foreign-owner"], ["unused", "missing-cue"], ["closed", "saved"]] as const)("does not export a private Recovery Point with %s tool activity and %s capture", async (state, capture) => {
  const f = await stage(), selected = savedPause(state, capture), recovery = await recoverySource(f, selected.root, selected.files);
  await expect(writeMiniConnectedOmniArchive(f.destination, recovery.source)).rejects.toThrow(/tool activity|conditioning/i);
});

it("streams only complete declared Recovery Points in a private archive", async () => {
  const f = await stage(), recovery = await recoverySource(f);
  await writeMiniConnectedOmniArchive(f.destination, recovery.source);
  const archive = await extractStreamingZip(f.destination, f.root), result = await validateMiniConnectedOmniArchive(archive);
  expect(result.manifest.mode).toBe("private-archive");
  expect(result.manifest.recoveryPoints).toEqual([{ id: recoveryId, brainId: id }]);
  expect(result.recoveryPointsDirectory).toBe(join(await realpath(archive.root), "snapshots"));
  for (const [name, bytes] of recovery.receipts) expect(await readFile(join(result.recoveryPointsDirectory!, ...name.split("/")))).toEqual(bytes);
  expect(await readFile(result.current.documentPath, "utf8")).toBe(f.currentDoc);
  expect(await readFile(result.origin.documentPath, "utf8")).toBe(f.originDoc);
});

it("keeps private archives without Recovery Points valid and refuses snapshots in both portable modes", async () => {
  const f = await stage(), recovery = await recoverySource(f);
  for (const mode of ["current-portable", "origin-portable"] as const) {
    const source = mode === "origin-portable" ? birthOnly(f) : f.source;
    await expect(writeMiniConnectedOmniArchive(f.destination, { ...source, mode, recoveryPointsDirectory: recovery.directory })).rejects.toThrow(/recovery|snapshot/i);
  }
  await writeMiniConnectedOmniArchive(f.destination, { ...f.source, mode: "private-archive" });
  const payload = await validateMiniConnectedOmniArchive(await extractStreamingZip(f.destination, f.root));
  expect(payload.manifest.mode).toBe("private-archive");
  expect(payload.manifest.recoveryPoints).toBeUndefined();
  expect(payload.recoveryPointsDirectory).toBeUndefined();
});

it("leaves the previous private archive in place if a staged Recovery Point changes during streaming", async () => {
  const f = await stage(), recovery = await recoverySource(f);
  await writeFile(f.destination, "previous private archive");
  let mutated = false;
  await expect(writeMiniConnectedOmniArchive(f.destination, recovery.source, { checkpoint: async () => {
    if (mutated) return;
    mutated = true;
    const root = join(recovery.directory, ...snapshotRoot(recoveryId).split("/"));
    await writeFile(root, f.currentRoot + "\n");
  } })).rejects.toThrow(/changed/i);
  expect(mutated).toBe(true);
  expect(await readFile(f.destination, "utf8")).toBe("previous private archive");
});

async function referencedSource(f: Awaited<ReturnType<typeof stage>>) {
  const bank = (scope: string, suffix: string) => `connected-mini/${scope}/${id}/engine/mini-connected-banks/${suffix.repeat(32)}.safetensors`;
  const current = bank("current", "1"), origin = bank("origin", "2");
  const tensor = (value: number) => {
    const header = Buffer.from('{"fixture":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}');
    const prefix = Buffer.alloc(8); prefix.writeBigUInt64LE(BigInt(header.length));
    return Buffer.concat([prefix, header, Buffer.of(value)]);
  };
  const overlay = `connected-mini/current/${id}/engine/mini-connected-live/${"3".repeat(32)}/0-activity.safetensors`;
  const core = overlay.replace("0-activity.", "0-core.");
  const retained = `connected-mini/current/${id}/engine/mini-connected-sources/regions/0/engine/origin/state/blobs/${digest(tensor(5))}.safetensors`;
  const references = new Map([[current, tensor(1)], [origin, tensor(2)], [overlay, tensor(3)], [core, tensor(4)], [retained, tensor(5)]]);
  const attachment = `connected-mini/current/${id}/engine/artifacts/attachment.safetensors`;
  const attachmentBytes = Buffer.from("a regular attachment with a tensor suffix");
  for (const [name, bytes] of [...references, [attachment, attachmentBytes] as const]) {
    const path = join(f.root, "sources", ...name.split("/").slice(1));
    await mkdir(dirname(path), { recursive: true }); await writeFile(path, bytes, { flag: "wx" });
  }
  const role = (name: string) => ({ path: name.split("/").slice(4).join("/"),
    sha256: digest(references.get(name)!), bytes: references.get(name)!.length });
  const root = (name: string, selectedRegions: unknown[]) => JSON.stringify({ format: "omni-mini-connected-engine",
    formatVersion: 1, brain_id: id, architectureSha256,
    selectedLinkBank: { ...role(name), format: "omni-mini-connected-link-bank-1", descriptorSha256: architectureSha256 }, selectedRegions });
  const currentRoot = root(current, [{ index: 0, parentRootSha256: "b".repeat(64), core: role(core), activity: role(overlay) }]);
  const originRoot = root(origin, []);
  await writeFile(join(f.source.current.storageDirectory, "engine", "brain.json"), currentRoot);
  await writeFile(join(f.source.origin.storageDirectory, "engine", "brain.json"), originRoot);
  const store = join(f.root, "local-store"); await mkdir(store);
  const storeReference = async (path: string, receipt: {sha256: string; bytes: number}) => {
    const bytes = await readFile(path);
    expect(digest(bytes)).toBe(receipt.sha256); expect(bytes.length).toBe(receipt.bytes);
    await writeFile(join(store, receipt.sha256), bytes, { flag: "wx" });
  };
  const resolveReference = async ({ sha256 }: { sha256: string }) => join(store, sha256);
  const source = { ...f.source, mode: "referenced-local" as const, connectedMini: { version: 1 as const, architectureSha256,
    currentRootSha256: digest(currentRoot), originRootSha256: digest(originRoot) } };
  return { source, current, origin, attachment, attachmentBytes, references, store, storeReference, resolveReference };
}

it("round-trips referenced-local native tensors without embedding them or referencing app state", async () => {
  const f = await stage(), local = await referencedSource(f);
  await writeMiniConnectedOmniArchive(f.destination, local.source, { storeReference: local.storeReference });
  const archive = await extractStreamingZip(f.destination, f.root);
  const checksumList = await readFile(archive.entries.get("checksums.sha256")!.path, "utf8");
  const admissions: number[] = [];
  const payload = await validateMiniConnectedOmniArchive(archive, { resolveReference: local.resolveReference,
    checkDisk: async (directory, bytes) => { expect(directory).toBe(archive.root); admissions.push(bytes); } });
  expect(payload.manifest.mode).toBe("referenced-local");
  expect(payload.manifest.recoveryPoints).toBeUndefined();
  expect(payload.manifest.references).toEqual(Object.fromEntries([...local.references].map(([name, bytes]) => [name, digest(bytes)])));
  expect(admissions[0]).toBe([...local.references.values()].reduce((sum, bytes) => sum + bytes.length, 0));
  for (const [name, bytes] of local.references) {
    expect(archive.entries.has(name)).toBe(false);
    expect(payload.manifest.files[name]).toEqual({ sha256: digest(bytes), bytes: bytes.length });
    expect(checksumList).toContain(`${digest(bytes)}  ${name}\n`);
    const restored = join(archive.root, ...name.split("/"));
    expect(await readFile(restored)).toEqual(bytes);
    await writeFile(restored, "changed extraction only");
    expect(await readFile(join(local.store, digest(bytes)))).toEqual(bytes);
  }
  expect(await readFile(archive.entries.get(local.attachment)!.path)).toEqual(local.attachmentBytes);
  expect(await readFile(payload.conversationLedgerPath)).toEqual(await readFile(f.source.conversationLedgerPath));
  expect(await readFile(join(payload.learningWorkspaceDirectory!, "blobs", `${f.learnedSha}.data`), "utf8")).toBe("exact retained source");
});

it("requires local storage for referenced-local export and a resolver for import", async () => {
  const f = await stage(), local = await referencedSource(f);
  await expect(writeMiniConnectedOmniArchive(f.destination, local.source)).rejects.toThrow(/local.*store|store.*local/i);
  await writeMiniConnectedOmniArchive(f.destination, local.source, { storeReference: local.storeReference });
  await expect(validateMiniConnectedOmniArchive(await extractStreamingZip(f.destination, f.root))).rejects.toThrow(/local.*resolv|resolv.*local/i);
});

it.each(["wrong bytes", "wrong extent", "missing"])("rejects a %s referenced-local blob", async kind => {
  const f = await stage(), local = await referencedSource(f);
  await writeMiniConnectedOmniArchive(f.destination, local.source, { storeReference: local.storeReference });
  const bytes = local.references.get(local.current)!, blob = join(local.store, digest(bytes));
  if (kind === "wrong bytes") await writeFile(blob, Buffer.alloc(bytes.length));
  if (kind === "wrong extent") await writeFile(blob, Buffer.concat([bytes, Buffer.of(0)]));
  if (kind === "missing") await rm(blob);
  await expect(validateMiniConnectedOmniArchive(await extractStreamingZip(f.destination, f.root),
    { resolveReference: local.resolveReference })).rejects.toThrow(/reference|ENOENT/i);
});

it.skipIf(process.platform === "win32")("rejects a linked referenced-local blob even when target bytes match", async () => {
  const f = await stage(), local = await referencedSource(f);
  await writeMiniConnectedOmniArchive(f.destination, local.source, { storeReference: local.storeReference });
  const blob = await local.resolveReference({ sha256: digest(local.references.get(local.current)!) }), alternate = join(local.store, "alternate");
  await writeFile(alternate, await readFile(blob), { flag: "wx" });
  await rm(blob); await symlink(alternate, blob);
  await expect(validateMiniConnectedOmniArchive(await extractStreamingZip(f.destination, f.root),
    { resolveReference: local.resolveReference })).rejects.toThrow(/unlinked/i);
});

it("preserves the previous archive if the referenced-local store callback changes its staged source", async () => {
  const f = await stage(), local = await referencedSource(f);
  await writeFile(f.destination, "previous archive");
  await expect(writeMiniConnectedOmniArchive(f.destination, local.source, { storeReference: async (path, receipt) => {
    await local.storeReference(path, receipt); await writeFile(path, Buffer.alloc(receipt.bytes));
  } })).rejects.toThrow(/changed/i);
  expect(await readFile(f.destination, "utf8")).toBe("previous archive");
});

async function repackReferenced(root: string, archive: ExtractedZipArchive,
  edit: (physical: Map<string, Buffer>, manifest: MiniConnectedOmniManifest) => void) {
  const physical = new Map<string, Buffer>();
  for (const [name, entry] of archive.entries) if (!["manifest.json", "checksums.sha256"].includes(name)) physical.set(name, await readFile(entry.path));
  const manifest: MiniConnectedOmniManifest = JSON.parse(await readFile(archive.entries.get("manifest.json")!.path, "utf8"));
  edit(physical, manifest);
  const raw = Buffer.from(JSON.stringify(manifest));
  const sums = [...Object.entries(manifest.files).map(([name, receipt]) => `${receipt.sha256}  ${name}`), `${digest(raw)}  manifest.json`];
  physical.set("manifest.json", raw); physical.set("checksums.sha256", Buffer.from(sums.sort().join("\n") + "\n"));
  const revised = join(root, "revised-referenced.omni");
  await writeStreamingZip(revised, [...physical].map(([name, contents]) => ({ name, contents })));
  return extractStreamingZip(revised, root);
}

it.each(["attachment", "unselected bank", "retained false content address", "mismatched digest", "redundantly embedded reference", "removed embedded ledger", "portable profile", "Recovery Point roster"])(
  "rejects referenced-local %s before resolving anything, even with recomputed wire checksums", async kind => {
    const f = await stage(), local = await referencedSource(f);
    await writeMiniConnectedOmniArchive(f.destination, local.source, { storeReference: local.storeReference });
    const changed = await repackReferenced(f.root, await extractStreamingZip(f.destination, f.root), (physical, manifest) => {
      if (kind === "attachment") {
        manifest.references![local.attachment] = manifest.files[local.attachment]!.sha256;
        physical.delete(local.attachment);
      }
      if (kind === "unselected bank") {
        const staged = local.current.replace("1".repeat(32), "9".repeat(32));
        manifest.files[staged] = manifest.files[local.current]!;
        manifest.references![staged] = manifest.files[staged]!.sha256;
      }
      if (kind === "retained false content address") {
        const wrong = local.current.replace(/mini-connected-banks\/[^/]+$/, `mini-connected-sources/regions/1/engine/state/blobs/${"9".repeat(64)}.safetensors`);
        manifest.files[wrong] = manifest.files[local.current]!;
        manifest.references![wrong] = manifest.files[wrong]!.sha256;
      }
      if (kind === "mismatched digest") manifest.references![local.current] = "0".repeat(64);
      if (kind === "redundantly embedded reference") physical.set(local.current, local.references.get(local.current)!);
      if (kind === "removed embedded ledger") physical.delete("activity/ledger.sqlite3");
      if (kind === "portable profile") manifest.mode = "current-portable";
      if (kind === "Recovery Point roster") manifest.recoveryPoints = [];
    });
    let resolved = 0;
    await expect(validateMiniConnectedOmniArchive(changed, { resolveReference: async receipt => {
      resolved += 1; return local.resolveReference(receipt);
    } })).rejects.toThrow(/reference|exact extracted file inventory|Recovery Point/i);
    expect(resolved).toBe(0);
  });

it("rejects referenced-local import if an already copied source blob changes while resolving later files", async () => {
  const f = await stage(), local = await referencedSource(f);
  await writeMiniConnectedOmniArchive(f.destination, local.source, { storeReference: local.storeReference });
  let first: string | undefined;
  await expect(validateMiniConnectedOmniArchive(await extractStreamingZip(f.destination, f.root), { resolveReference: async receipt => {
    const path = await local.resolveReference(receipt);
    if (first === undefined) first = path;
    else await writeFile(first, Buffer.alloc((await readFile(first)).length));
    return path;
  } })).rejects.toThrow(/changed/i);
});

it.skipIf(process.platform === "win32")("does not materialize a referenced-local file through a linked destination parent", async () => {
  const f = await stage(), local = await referencedSource(f);
  await writeMiniConnectedOmniArchive(f.destination, local.source, { storeReference: local.storeReference });
  const archive = await extractStreamingZip(f.destination, f.root), outside = join(f.root, "outside-extract");
  const destination = join(archive.root, ...local.current.split("/"));
  await mkdir(outside);
  let planted = false;
  await expect(validateMiniConnectedOmniArchive(archive, { resolveReference: async receipt => {
    if (!planted) { await symlink(outside, dirname(destination), "dir"); planted = true; }
    return local.resolveReference(receipt);
  } })).rejects.toThrow(/unlinked/i);
  expect(planted).toBe(true);
  await expect(readFile(join(outside, local.current.split("/").at(-1)!))).rejects.toMatchObject({ code: "ENOENT" });
});

it.each(["missing metadata", "missing activity ledger", "foreign nested owner", "undeclared point", "foreign metadata brain", "wrong Root SHA", "portable mode", "misnamed workspace blob"])(
  "rejects private Recovery Point %s with recomputed wire receipts", async kind => {
    const f = await stage(), recovery = await recoverySource(f);
    await writeMiniConnectedOmniArchive(f.destination, recovery.source);
    const original = await extractStreamingZip(f.destination, f.root);
    const root = `snapshots/${snapshotRoot(recoveryId)}`, meta = `snapshots/${recoveryId}.meta.json`;
    const changed = await repack(f.root, original, (files, manifest) => {
      if (kind === "missing metadata") files.delete(meta);
      if (kind === "missing activity ledger") files.delete(`snapshots/${recoveryId}/activity/ledger.sqlite3`);
      if (kind === "foreign nested owner") { files.set(`snapshots/${snapshotRoot(recoveryId, "foreign")}`, files.get(root)!); files.delete(root); }
      if (kind === "undeclared point") files.set("snapshots/unknown/conversation/ledger.sqlite3", files.get(`snapshots/${recoveryId}/conversation/ledger.sqlite3`)!);
      if (kind === "foreign metadata brain" || kind === "wrong Root SHA") {
        const value = JSON.parse(files.get(meta)!.toString("utf8"));
        if (kind === "foreign metadata brain") value.brainId = "other";
        else value.connectedMini.metadataSha256 = "0".repeat(64);
        files.set(meta, Buffer.from(JSON.stringify(value)));
      }
      if (kind === "portable mode") manifest.mode = "current-portable";
      if (kind === "misnamed workspace blob") files.set(`snapshots/${recoveryId}/learning-workspace/blobs/${"0".repeat(64)}.data`, Buffer.from("wrong addressed bytes"));
    });
    await expect(validateMiniConnectedOmniArchive(changed)).rejects.toThrow(/Recovery Point|recovery|snapshot|workspace/i);
  });

it("rejects changed host bytes and unexpected files in a previously extracted archive", async () => {
  const f = await stage();
  await writeMiniConnectedOmniArchive(f.destination, f.source);
  const archive = await extractStreamingZip(f.destination, f.root);
  const ledger = archive.entries.get("conversation/ledger.sqlite3")!.path;
  const original = await readFile(ledger), changed = Buffer.from(original);
  changed[changed.length - 1] = changed[changed.length - 1]! ^ 1;
  await writeFile(ledger, changed);
  await expect(validateMiniConnectedOmniArchive(archive)).rejects.toThrow(/checksum.*conversation/i);
  await writeFile(ledger, original);
  await writeFile(join(archive.root, "foreign.txt"), "not an extracted entry", { flag: "wx" });
  await expect(validateMiniConnectedOmniArchive(archive)).rejects.toThrow(/extracted namespace/i);
});

it("does not publish over a previous archive when an already checked input changes during streaming", async () => {
  const f = await stage();
  await writeFile(f.destination, "previous selected artifact");
  const path = join(f.source.current.storageDirectory, "engine", "artifacts", "record.txt");
  let mutated = false;
  await expect(writeMiniConnectedOmniArchive(f.destination, f.source, { checkpoint: async () => {
    if (!mutated) { mutated = true; await writeFile(path, "ORIGINAL trusted artifact bytes"); }
  } })).rejects.toThrow(/changed/i);
  expect(await readFile(f.destination, "utf8")).toBe("previous selected artifact");
});

it("streams only the exact birth with duplicated wire scopes over one staged native directory", async () => {
  const f = await stage(), source = birthOnly(f);
  await writeMiniConnectedOmniArchive(f.destination, source);
  const archive = await extractStreamingZip(f.destination, f.root), result = await validateMiniConnectedOmniArchive(archive);
  expect(result.manifest).toMatchObject({ mode: "origin-portable", brain: { name: "Original Mini" }, connectedMini: {
    currentRootSha256: digest(f.originRoot), originRootSha256: digest(f.originRoot) } });
  expect(await readFile(result.current.documentPath, "utf8")).toBe(f.originDoc);
  expect(await readFile(result.origin.documentPath, "utf8")).toBe(f.originDoc);
  expect(await readFile(result.conversationLedgerPath)).toEqual(await readFile(result.originConversationLedgerPath!));
  expect(await readFile(result.activityLedgerPath)).toEqual(await readFile(result.originActivityLedgerPath!));
  expect(result.learningWorkspaceDirectory).toBeUndefined();
});

it("accepts both original ledgers separately from the current pair, but never a lone original ledger", async () => {
  const f = await stage();
  await expect(writeMiniConnectedOmniArchive(f.destination, { ...f.source,
    originConversationLedgerPath: f.originalLedgers.originConversationLedgerPath })).rejects.toThrow(/original.*pair/i);
  await writeMiniConnectedOmniArchive(f.destination, { ...f.source, ...f.originalLedgers });
  const archive = await extractStreamingZip(f.destination, f.root), result = await validateMiniConnectedOmniArchive(archive);
  expect(result.manifest.mode).toBe("current-portable");
  expect(await readFile(result.originConversationLedgerPath!)).toEqual(await readFile(f.originalLedgers.originConversationLedgerPath));
  expect(await readFile(result.originActivityLedgerPath!)).toEqual(await readFile(f.originalLedgers.originActivityLedgerPath));
  expect(await readFile(result.conversationLedgerPath)).not.toEqual(await readFile(result.originConversationLedgerPath!));
  const changed = await repack(f.root, archive, files => { files.delete("origin/activity/ledger.sqlite3"); });
  await expect(validateMiniConnectedOmniArchive(changed)).rejects.toThrow(/original.*pair/i);
});

it("refuses to write an origin-only archive if the current ledger is substituted for its original", async () => {
  const f = await stage(), source = birthOnly(f);
  await writeFile(f.destination, "previous archive");
  await expect(writeMiniConnectedOmniArchive(f.destination, { ...source, conversationLedgerPath: f.source.conversationLedgerPath }))
    .rejects.toThrow(/origin.only.*ledger/i);
  expect(await readFile(f.destination, "utf8")).toBe("previous archive");
});

it.each(["native Root", "raw document", "top-level ledger", "learning workspace", "missing ledger pair", "extra native file"])(
  "rejects origin-only %s drift with recomputed file receipts", async kind => {
    const f = await stage(), source = birthOnly(f);
    await writeMiniConnectedOmniArchive(f.destination, source);
    const archive = await extractStreamingZip(f.destination, f.root);
    const laterLedger = await readFile(f.source.conversationLedgerPath), learning = await readFile(join(f.source.learningWorkspaceDirectory, "inventory.sqlite3"));
    const changed = await repack(f.root, archive, (files, manifest) => {
      if (kind === "native Root") {
        files.set(`connected-mini/current/${id}/engine/brain.json`, Buffer.from(f.currentRoot));
        manifest.connectedMini = { ...source.connectedMini, currentRootSha256: digest(f.currentRoot) };
      }
      if (kind === "raw document") files.set("state/brain.json", Buffer.from(f.originDoc + "\n"));
      if (kind === "top-level ledger") files.set("conversation/ledger.sqlite3", laterLedger);
      if (kind === "learning workspace") files.set("learning-workspace/inventory.sqlite3", learning);
      if (kind === "missing ledger pair") { files.delete("origin/conversation/ledger.sqlite3"); files.delete("origin/activity/ledger.sqlite3"); }
      if (kind === "extra native file") files.set(`connected-mini/current/${id}/engine/artifacts/later.txt`, Buffer.from("later artifact"));
    });
    await expect(validateMiniConnectedOmniArchive(changed)).rejects.toThrow(/origin.only|original.*pair/i);
  });
