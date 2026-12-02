/** Read the coordinator's isolated native Mini parents. Fit is private Main
 * evidence, not a Worker grant or permission to create a new Merge job. */
import { createHash } from "node:crypto";
import { constants, type BigIntStats } from "node:fs";
import { lstat, open, opendir, realpath } from "node:fs/promises";
import { basename, join, relative, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { requireSameMergeArchitecture } from "../shared/brainArchitecture";
import type { BrainConfig, StandardHardwareTier, WorkingMemoryResourcePlan } from "../shared/types";
import { demandAllocationIncrease } from "./demandAllocation";
import { calculateDiskSpaceReport } from "./diskSpace";
import { fullMergeTargetDirectory, type FullMergeAssemblyInput, type FullMergeStoredFile } from "./fullBrainMerge";
import { miniConnectedImmediateMergeSources, readSavedMiniConnectedMergeGeometry, readSavedMiniConnectedSource,
  type MiniConnectedNativeArchitectureDescriptor, type MiniConnectedRamPreference, type SavedMiniConnectedSource } from "./miniConnectedRuntimePlan";
import { miniFactorLayout } from "./miniNativeArchitecture";
import { checkedMiniMergeDestinationResources } from "./miniMergeDestinationResources";
import { readSavedMiniArchiveJournal } from "./miniOmniArchive";
import { planWorkingMemory, ResourcePlanner, type PlanWorkingMemoryInput } from "./resourcePlanner";
import { sqliteFilename } from "./sqliteFilename";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical,
  type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

const ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/;
const TIERS = ["micro", "personal", "gpu", "workstation"] as const;
const WINDOW = 65_536, MIB = 1024 ** 2;
const SQLITE_ROLES = ["conversation.sqlite3", "state/replay.sqlite3", "state/working-memory.sqlite3"] as const;
const count = (value: unknown, min = 0): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= min;
const exact = (value: bigint): number => {
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Mini merge exceeds exact byte arithmetic.");
  return Number(value);
};
const sum = (...values: number[]) => exact(values.reduce((a, n) => a + BigInt(n), 0n));
const times = (...values: number[]) => exact(values.reduce((a, n) => a * BigInt(n), 1n));
const stamp = (info: BigIntStats) => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
const object = (value: unknown): Record<string, unknown> | undefined => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
const exists = (path: string) => lstat(path, { bigint: true }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
function freeze<T>(value: T): T {
  if (value && typeof value === "object" && !Object.isFrozen(value)) { Object.values(value).forEach(freeze); Object.freeze(value); }
  return value;
}

interface MiniMergeSource {
  brainId: string; generationSha256: string; enginePath: string; rootSha256: string;
}
interface MiniMergeRegion extends MiniMergeSource {
  width: number; workingMemoryItems: number; contextTokens: number; workspaceSlots: number; retainedBytes: number;
}
interface FrozenLeaf {
  source: MiniMergeSource;
  shape: { dModel: number; vsaDimensions: number; feedForward: number; layers: number; workingMemoryItems: number; workspaceLatents: number; vocabSize: number };
  currentContextTokens: number; minimumContextTokens: number; selectedRoleBytes: number;
  hostNonweightPayloadBytes: number; packedLearnedStateBytes: number; trainingMasterBytes: number; retainedBytes: number;
}
interface FrozenParent {
  source: MiniMergeSource;
  leaves: FrozenLeaf[];
  hardwareTier: StandardHardwareTier;
  connected?: MiniConnectedNativeArchitectureDescriptor;
  applicationInputBytes: number;
  soloOpaqueInputBytes: number;
  rootBytes: number;
  retainedBytes: number;
  largestFileBytes: number;
  conversationBytes: number;
  conversationRows: number;
  maximumConversationRowBytes: number;
}
export interface PreparedMiniFullMerge {
  readonly format: "omni-main-prepared-mini-full-merge";
  readonly version: 1;
  readonly storageDirectory: string;
  readonly filesystemDeviceId: string;
  readonly hardwareTier: StandardHardwareTier;
  readonly config: BrainConfig;
  readonly spillPoolSelectionId?: string;
  readonly plan: WorkingMemoryResourcePlan;
  readonly ramPreference?: MiniConnectedRamPreference;
  readonly parents: readonly Readonly<MiniMergeSource>[];
  readonly regions: readonly Readonly<MiniMergeRegion>[];
  readonly links: Readonly<{ count: number; packedLearnedStateBytes: number; trainingMasterBytes: number }>;
  readonly retainedParentBytes: number;
  readonly requiredRamBytes: number;
  /** Live family admission may not consume the reviewed operating margin. */
  readonly minimumRamGrantBytes: number;
  readonly requiredStorageBytes: number;
  readonly pager: Readonly<{ cpuHotBytes: number; residentBytes: number; tileBytes: number; pageTokens: number; scratchBytes: 0 }>;
  readonly selectedRootSha256: string | null;
  readonly workerAdmissionIssued: false;
}

function matchesImmediateRoots(descriptor: MiniConnectedNativeArchitectureDescriptor, parents: readonly Readonly<MiniMergeSource>[]): boolean {
  const order = miniConnectedImmediateMergeSources(descriptor);
  if (order.length !== parents.length) return false;
  return parents.every((parent, index) => parent.brainId === order[index]!.brainId &&
    parent.rootSha256 === order[index]!.rootSha256);
}

/** Accept the same ordered parents and each physical retained leaf in the new Root. */
export function requirePreparedMiniFullMergeSelection(prepared: Pick<PreparedMiniFullMerge, "parents" | "regions" | "config" | "hardwareTier">,
  selected: SavedMiniConnectedSource): void {
  const descriptor = selected.descriptor, nested = prepared.regions.length !== prepared.parents.length;
  if (selected.workingMemorySlots !== prepared.config.workingMemorySlots || selected.contextWindowTokens !== prepared.config.contextWindowTokens ||
      descriptor.hardwareTier !== prepared.hardwareTier || descriptor.regions.length !== prepared.regions.length ||
      descriptor.regions.some((region, index) => region.sourceId !== prepared.regions[index]?.brainId ||
        region.rootSha256 !== prepared.regions[index]?.rootSha256) ||
      !matchesImmediateRoots(descriptor, prepared.parents) || nested !== (descriptor.inheritedModalitySelectors !== undefined)) {
    throw new Error("Connected Mini Merge selected another frozen parent sequence or retained native graph.");
  }
}

const inputSignature = (input: FullMergeAssemblyInput) => wholeBrainCatalogCanonical([input.targetBrainId, input.targetDirectory, input.request, input.parents]);
const issued = new WeakMap<PreparedMiniFullMerge, { input: FullMergeAssemblyInput; signature: string; files: FrozenFiles; targetInode: bigint }>();

class FrozenFiles {
  private readonly identities = new Map<string, string>();
  constructor(readonly options: WholeBrainCatalogReadOptions, private readonly boundary: string) {}
  async watch(path: string, directory = false): Promise<BigIntStats> {
    this.options.signal?.throwIfAborted();
    const info = await lstat(path, { bigint: true });
    if (directory ? !info.isDirectory() : !info.isFile()) throw new Error("Mini merge parent contains a linked or non-regular source.");
    const before = this.identities.get(path), current = stamp(info);
    if (before !== undefined && before !== current) throw new Error("An original Mini merge parent file or directory changed.");
    this.identities.set(path, current); return info;
  }
  async requireCurrent(): Promise<void> {
    for (const [path, before] of this.identities) {
      this.options.signal?.throwIfAborted();
      const info = await exists(path);
      if (!info || stamp(info) !== before) throw new Error("An original Mini merge parent file or directory changed.", { cause: {
        path: relative(this.boundary, path), expected: before, observed: info ? stamp(info) : null, directory: info?.isDirectory()
      } });
    }
  }
  async hash(path: string, row: FullMergeStoredFile, buffer: Buffer): Promise<void> {
    const before = await this.watch(path);
    if (before.size !== BigInt(row.bytes)) throw new Error("A frozen Mini merge parent file lost its indexed extent.");
    const file = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
    try {
      if (stamp(await file.stat({ bigint: true })) !== stamp(before)) throw new Error("A frozen Mini merge parent file changed before reading.");
      const hash = createHash("sha256");
      for (let offset = 0; offset < row.bytes;) {
        this.options.signal?.throwIfAborted();
        const { bytesRead } = await file.read(buffer, 0, Math.min(buffer.length, row.bytes - offset), offset);
        if (!bytesRead) throw new Error("A frozen Mini merge parent file ended before its indexed extent.");
        hash.update(buffer.subarray(0, bytesRead)); offset += bytesRead;
      }
      if (hash.digest("hex") !== row.sha256 || stamp(await file.stat({ bigint: true })) !== stamp(before))
        throw new Error("A frozen Mini merge parent file changed from its indexed checksum.");
      await this.watch(path);
    } finally { await file.close(); }
  }
}

async function frozenParent(input: FullMergeAssemblyInput, parent: FullMergeAssemblyInput["parents"][number], canonicalTarget: string,
  files: FrozenFiles): Promise<FrozenParent> {
  const index = new Map<string, FullMergeStoredFile>();
  for (const row of input.files(parent.brainId)) {
    files.options.signal?.throwIfAborted();
    if (row.parentId !== parent.brainId || typeof row.path !== "string" || !SHA.test(row.sha256) || !count(row.bytes))
      throw new Error("Mini merge needs the actual sealed parent file index.");
    if (!row.path.startsWith("engine/")) continue;
    if (/[\\\0:]/.test(row.path) || row.path.split("/").some(part => !part || part === "." || part === ".."))
      throw new Error("Mini merge parent index has an unsafe relative engine path.");
    if (index.has(row.path)) throw new Error("Mini merge parent repeats an exact indexed engine file.");
    await admitWholeBrainCatalogMemory(files.options, sum(WINDOW, times(index.size + 1, 1024)), "Mini merge frozen file index");
    index.set(row.path, { ...row });
  }
  const root = index.get("engine/brain.json");
  if (!root) throw new Error("Mini merge parent lost its indexed native Root.");
  const blob = join(input.targetDirectory, "merge", "blobs", root.sha256);
  if (resolve(input.blobPath(root.sha256)) !== resolve(blob) || await realpath(blob) !== join(canonicalTarget, "merge", "blobs", root.sha256))
    throw new Error("Mini merge must read the exact frozen parent Root blob.");
  await files.watch(blob);
  const metadata = object((await readWholeBrainCatalogMetadata(blob, files.options, root)).value);
  const config = object(metadata?.config), descriptor = object(config?.native_architecture);
  const nested = metadata?.format === "omni-mini-connected-engine" && metadata.formatVersion === 1;
  if (!metadata || metadata.brain_id !== parent.brainId || !nested && (metadata.release_format !== "stable-1.0" ||
      config?.origin_kind !== "ground-up" || descriptor?.formatVersion !== 8 || descriptor.architectureChoice !== "mini"))
    throw new Error("Mini full merge needs persisted format-8 or connected format-9 LittleBit parents.");
  const selectedRoot = await input.materializeParent(parent.brainId), expected = join(canonicalTarget, "merge", "parents", parent.brainId);
  if (await realpath(selectedRoot) !== expected || resolve(selectedRoot) !== join(resolve(input.targetDirectory), "merge", "parents", parent.brainId))
    throw new Error("Mini merge must use the coordinator's isolated parent materialization.");
  const engine = join(expected, "engine"), consumed = new Set<string>();
  let retainedBytes = 0, largestFileBytes = 0;
  const buffer = Buffer.allocUnsafe(WINDOW);
  const walk = async (relative: string): Promise<void> => {
    const directory = join(expected, ...relative.split("/")); await files.watch(directory, true);
    for await (const entry of await opendir(directory)) {
      files.options.signal?.throwIfAborted(); const name = `${relative}/${entry.name}`;
      if (entry.isDirectory()) { await walk(name); continue; }
      const row = index.get(name);
      if (!row || consumed.has(name)) throw new Error("A frozen Mini merge parent has a foreign or unindexed engine file.");
      await files.hash(join(directory, entry.name), row, buffer);
      consumed.add(name); retainedBytes = sum(retainedBytes, row.bytes); largestFileBytes = Math.max(largestFileBytes, row.bytes);
    }
    await files.watch(directory, true);
  };
  await walk("engine");
  if (consumed.size !== index.size) throw new Error("A frozen Mini merge parent lost an indexed engine file.");
  const journal = (scope: string) => readSavedMiniArchiveJournal({ boundaryDirectory: scope, metadataPath: join(scope, "brain.json"),
    stateDirectory: join(scope, "state") }, parent.brainId, files.options);
  const source = { brainId: parent.brainId, generationSha256: parent.generationSha256,
    enginePath: `merge/parents/${parent.brainId}/engine`, rootSha256: root.sha256 };
  const leaves: FrozenLeaf[] = [];
  let hardwareTier: StandardHardwareTier, connected: MiniConnectedNativeArchitectureDescriptor | undefined;
  let conversationPath: string = "conversation.sqlite3", applicationInputBytes = 0;
  if (nested) {
    const actual = await readSavedMiniConnectedMergeGeometry(expected, parent.brainId, files.options);
    connected = actual.descriptor; hardwareTier = connected.hardwareTier;
    if (actual.rootSha256 !== root.sha256 || actual.descriptor.sha256 !== metadata.architectureSha256)
      throw new Error("Connected Mini parent changed its exact frozen Root or native graph.");
    conversationPath = actual.applicationState.conversation.path;
    applicationInputBytes = sum(...Object.values(actual.applicationState).map(image => image.bytes));
    actual.regions.forEach((fact, index) => {
      const leaf = actual.descriptor.regions[index]!;
      leaves.push({ source: { ...source, brainId: leaf.sourceId, enginePath: `${source.enginePath}/mini-connected-sources/${leaf.path}`,
        rootSha256: leaf.rootSha256 }, shape: { dModel: fact.width, vsaDimensions: leaf.vsaDimensions, feedForward: fact.feedForward,
        layers: fact.layers, workingMemoryItems: fact.workingMemoryItems, workspaceLatents: fact.workspaceSlots, vocabSize: 261 },
        currentContextTokens: fact.contextTokens, minimumContextTokens: fact.minimumContextTokens, selectedRoleBytes: fact.selectedBytes,
        hostNonweightPayloadBytes: fact.controlsBytes, packedLearnedStateBytes: fact.packedLearnedStateBytes,
        trainingMasterBytes: fact.trainingMasterBytes, retainedBytes: fact.retainedBytes });
    });
  } else {
    const facts = await journal(engine);
    if (facts.metadataSha256 !== root.sha256) throw new Error("Mini merge parent changed from its original indexed Root.");
    const origin = await exists(join(engine, "origin"));
    if (origin && (!origin.isDirectory() || (await journal(join(engine, "origin"))).descriptor.sha256 !== facts.descriptor.sha256))
      throw new Error("Mini merge parent origin differs from its original native architecture.");
    hardwareTier = facts.descriptor.hardwareTier;
    leaves.push({ ...facts, source, shape: facts.descriptor.shape, retainedBytes });
  }
  let soloOpaqueInputBytes = 0;
  for (const name of nested ? [conversationPath] : SQLITE_ROLES) {
    const indexed = index.get(`engine/${name}`);
    if (!indexed || ["-wal", "-shm", "-journal"].some(suffix => index.has(`engine/${name}${suffix}`)))
      throw new Error("Mini merge needs all three standalone frozen parent SQLite roles.");
    const file = await open(join(engine, name), constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
    try {
      const header = Buffer.alloc(100), { bytesRead } = await file.read(header, 0, header.length, 0);
      if (bytesRead !== header.length || !header.subarray(0, 16).equals(Buffer.from("SQLite format 3\0")) ||
          header[18] !== 1 || header[19] !== 1)
        throw new Error("Mini merge parent SQLite role is not its standalone rollback-mode native image.");
    } finally { await file.close(); }
    if (!nested && name !== conversationPath) soloOpaqueInputBytes = sum(soloOpaqueInputBytes, indexed.bytes);
  }
  const conversation = new DatabaseSync(sqliteFilename(join(engine, conversationPath)), { readOnly: true });
  let rows: unknown, max: unknown;
  try {
    conversation.exec("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256;");
    const owner = conversation.prepare("SELECT 1 FROM meta WHERE key=? AND value=?");
    if (!owner.get("brain_id", parent.brainId) || !owner.get("format", "omni-neural-conversation-ledger"))
      throw new Error("Mini merge parent conversation belongs to another owner.");
    const sizes = conversation.prepare("SELECT COUNT(*) AS rows,COALESCE(MAX(octet_length(payload_json)),0) AS maximum FROM entries").get();
    rows = sizes?.rows; max = sizes?.maximum;
  } finally { conversation.close(); }
  if (!count(rows) || !count(max)) throw new Error("Mini merge parent conversation has unknown extents.");
  return { source, leaves, hardwareTier, connected, applicationInputBytes, soloOpaqueInputBytes, rootBytes: root.bytes,
    retainedBytes, largestFileBytes, conversationBytes: index.get(`engine/${conversationPath}`)!.bytes,
    conversationRows: rows, maximumConversationRowBytes: max };
}

function linkDemand(parents: readonly FrozenParent[], joinedWidth: number) {
  let packedLearnedStateBytes = 0, trainingMasterBytes = 0, count = 0;
  const add = (rows: number, columns: number, copies = 1, bias = false) => {
    const layout = miniFactorLayout(rows, columns);
    packedLearnedStateBytes = sum(packedLearnedStateBytes, times(copies, sum(layout.packedCodeBytes, layout.scaleBytes, bias ? times(2, rows) : 0)));
    trainingMasterBytes = sum(trainingMasterBytes, times(copies, sum(layout.trainingMasterBytes, bias ? times(4, rows) : 0)));
    count = sum(count, copies);
  };
  const leaves = parents.flatMap(parent => parent.leaves);
  for (const parent of leaves) {
    const { vsaDimensions, dModel } = parent.shape;
    add(vsaDimensions, dModel); // Original joint retrieval role.
    for (const source of leaves) if (source !== parent) add(dModel, source.shape.dModel, 3);
  }
  add(leaves.length, joinedWidth, 1, true); // Original modality selector, including bias and master.
  for (const parent of parents) if (parent.connected) for (const role of [parent.connected.modalitySelector,
    ...(parent.connected.inheritedModalitySelectors ?? []).map(group => group.selector)]) add(role.rows, role.columns, 1, true);
  return { count, packedLearnedStateBytes, trainingMasterBytes };
}

export async function prepareMiniFullMerge(input: FullMergeAssemblyInput, planner: ResourcePlanner): Promise<PreparedMiniFullMerge> {
  const { request } = input, config = structuredClone(request.config), order = input.parents.map(parent => parent.brainId), signature = inputSignature(input);
  if (!(planner instanceof ResourcePlanner) || !ID.test(input.targetBrainId) || !ID.test(request.operationId) || config.architectureChoice !== "mini" ||
      config.nativeArchitecture !== undefined || order.length < 2 || order.length !== request.parentIds.length ||
      new Set(order).size !== order.length || order.some((id, index) => id !== request.parentIds[index] || !ID.test(id) || id === input.targetBrainId ||
        !SHA.test(input.parents[index]!.generationSha256)) || Object.hasOwn(config, "native_architecture") || Object.hasOwn(config, "architecture_choice")) {
    throw new Error("Mini merge requires its ordered original frozen parents and reviewed native settings.");
  }
  if (resolve(input.targetDirectory) !== fullMergeTargetDirectory(planner.root, request, input.targetBrainId))
    throw new Error("Mini merge needs the coordinator's exact unpublished target directory.");
  const canonicalTarget = await realpath(input.targetDirectory), root = await realpath(planner.root);
  const target = await lstat(input.targetDirectory, { bigint: true });
  if (!target.isDirectory() || canonicalTarget !== fullMergeTargetDirectory(root, request, input.targetBrainId) || basename(canonicalTarget) !== input.targetBrainId)
    throw new Error("Mini merge target is linked or outside its original staging owner.");
  const settings = checkedMiniMergeDestinationResources(config, request.spillPoolSelectionId);
  const ram = settings?.allocations.find(row => row.deviceId === "ram:system");
  if (ram?.enabled === false || settings?.allocations.some(row => row.enabled && row.deviceId !== "ram:system") ||
      settings?.regionalExecution?.enabled ||
      settings?.regionalExecution?.routes.length || config.memoryOffloadBytes !== 0 || (config.contextOffloadBudgetBytes ?? 0) !== 0 ||
      config.extendedWorkingMemory || !["manual", "auto"].includes(config.workingMemoryMode)) throw new Error("Mini merge itself requires reviewed CPU-only RAM and primary storage.");
  const systemRamMode = ram?.mode ?? config.systemRamMode;
  const systemRamSharePercent = systemRamMode === "manual" ? ram?.percent ?? config.systemRamSharePercent : undefined;
  if (!["manual", "auto"].includes(systemRamMode) || !["manual", "auto"].includes(config.storagePoolMode) ||
      !count(config.storagePoolBytes, 1) || systemRamMode === "manual" && (systemRamSharePercent! < 30 || systemRamSharePercent! > 100 || !Number.isFinite(systemRamSharePercent)))
    throw new Error("Mini merge needs its exact reviewed RAM and primary storage pool.");
  const ramPreference: MiniConnectedRamPreference | undefined = ram?.autoIncrease === true
    ? { mode: systemRamMode, startPercent: systemRamSharePercent ?? 0, automaticIncrease: true } : undefined;

  const files = new FrozenFiles({ signal: input.signal, admit: input.admit }, canonicalTarget), parents: FrozenParent[] = [];
  for (const parent of input.parents) parents.push(await frozenParent(input, parent, canonicalTarget, files));
  const nested = parents.some(parent => parent.connected !== undefined);
  requireSameMergeArchitecture(parents.map(parent => parent.connected ?? { architectureChoice: "mini" }), config);
  const facts = parents.flatMap(parent => parent.leaves), shapes = facts.map(fact => fact.shape);
  const leafIds = facts.map(fact => fact.source.brainId.toUpperCase());
  if (new Set(leafIds).size !== leafIds.length ||
      parents.some(parent => parent.connected && leafIds.includes(parent.source.brainId.toUpperCase())))
    throw new Error("Connected Mini merge has overlapping retained regional or immediate parent owners.");
  const hardwareTier = TIERS[Math.max(...parents.map(source => TIERS.indexOf(source.hardwareTier)))]!;
  const contextTokens = Math.min(...facts.map(fact => fact.currentContextTokens));
  const workingMemoryItems = sum(...shapes.map(shape => shape.workingMemoryItems)), joinedWidth = sum(...shapes.map(shape => shape.dModel));
  if (hardwareTier !== request.hardwareTier || config.workingMemorySlots !== workingMemoryItems || config.contextWindowTokens !== contextTokens ||
      facts.some(fact => fact.minimumContextTokens > contextTokens)) {
    throw new Error("Review the original Mini parents' hardware tier, fixed working totals, and retained context. No parent geometry can be resized.");
  }
  const selectedPath = join(canonicalTarget, "engine", "brain.json");
  let selectedRootSha256: string | null = null;
  if (await exists(selectedPath)) {
    await files.watch(selectedPath);
    const selected = await readSavedMiniConnectedSource(canonicalTarget, input.targetBrainId, files.options);
    if (selected.descriptor.hardwareTier !== hardwareTier || selected.workingMemorySlots !== workingMemoryItems || selected.contextWindowTokens !== contextTokens ||
        !matchesImmediateRoots(selected.descriptor, parents.map(parent => parent.source)) ||
        nested !== (selected.descriptor.inheritedModalitySelectors !== undefined) ||
        wholeBrainCatalogCanonical(selected.descriptor.regions.map(region => [region.sourceId, region.rootSha256])) !==
        wholeBrainCatalogCanonical(facts.map(({ source }) => [source.brainId, source.rootSha256])))
      throw new Error("Resumed Mini merge selected another original parent set or retained graph.");
    selectedRootSha256 = selected.selectedRootSha256;
  }
  const links = linkDemand(parents, joinedWidth), linkPayloadBytes = sum(links.packedLearnedStateBytes, links.trainingMasterBytes);
  const linkHeaderEnvelope = sum(8, WINDOW, times(8192, links.count)); // Native link checkpoint's bounded index.
  const catalogBytes = sum(WINDOW, times(8192, facts.length), times(2048, links.count));
  const retainedParentBytes = sum(...parents.map(parent => parent.retainedBytes));
  const historyBytes = sum(...parents.map(parent => parent.conversationBytes)), historyRows = sum(...parents.map(parent => parent.conversationRows));
  // Already-materialized trees occupy the observed volume. This is an upper
  // envelope for later retained native copies, one concurrent parent-copy
  // window, the new links, and SQLite adoption/index + simultaneous backup.
  // The actual Worker still meters its exact per-operation writes.
  const stagedApplication = sum(512 * 1024, times(3, historyBytes), times(4096, historyRows), 2 * WINDOW);
  // Opaque solo vectors are padded to the same joint feature width as
  // connected vectors. Conversation has its own envelope above.
  const projectionEnvelope = sum(...parents.map(parent => {
    const width = parent.connected?.shape.dModel ?? parent.leaves[0]!.shape.dModel;
    const inputBytes = parent.connected ? parent.applicationInputBytes : parent.soloOpaqueInputBytes;
    return times(3, inputBytes, Math.ceil(joinedWidth / width));
  }));
  const frozenSoloStagingBytes = nested ? sum(...parents.filter(parent => !parent.connected).map(parent => parent.retainedBytes)) : 0;
  const requiredStorageBytes = selectedRootSha256 === null
    ? sum(retainedParentBytes, Math.max(...parents.map(parent => parent.retainedBytes)), catalogBytes,
      times(nested ? 2 : 1, sum(linkHeaderEnvelope, linkPayloadBytes)), times(2, stagedApplication),
      projectionEnvelope, frozenSoloStagingBytes, ...parents.map(parent => sum(parent.applicationInputBytes, nested ? parent.rootBytes : 0)))
    : sum(WINDOW, Math.max(...parents.map(parent => parent.largestFileBytes)), stagedApplication, projectionEnvelope);
  if (requiredStorageBytes > config.storagePoolBytes) throw new Error("The reviewed Mini storage pool cannot cover the frozen sources and remaining native writes.");

  const filesystemDeviceId = String(target.dev);
  const { resources, benchmark } = await planner.measureMiniPrimaryVolume(canonicalTarget, filesystemDeviceId);
  if (!count(resources.diskFreeBytes, 1) || !count(resources.diskTotalBytes, resources.diskFreeBytes) || !count(resources.availableMemoryBytes, 1) ||
      !count(resources.totalMemoryBytes, resources.availableMemoryBytes) || !Number.isFinite(benchmark.memoryBytesPerSecond) || benchmark.memoryBytesPerSecond <= 0 ||
      !Number.isFinite(benchmark.storageBytesPerSecond) || benchmark.storageBytesPerSecond <= 0) throw new Error("Mini merge requires valid current Main measurements.");
  const controls = sum(...facts.map(fact => fact.hostNonweightPayloadBytes));
  const masters = sum(links.trainingMasterBytes, ...facts.map(fact => fact.trainingMasterBytes));
  const selectedRoleBytes = sum(linkHeaderEnvelope, linkPayloadBytes, ...facts.map(fact => fact.selectedRoleBytes));
  // The forward/RAM budgets use native owners, not a fictitious full-width
  // solo layer. Same split pager/whole-forward laws as saved format-9 Load.
  const accounting: PlanWorkingMemoryInput = { request: { mode: "auto", systemRamMode, systemRamSharePercent, storagePoolMode: config.storagePoolMode,
      storagePoolBytes: config.storagePoolMode === "manual" ? String(config.storagePoolBytes) : undefined }, resources, benchmark, hardwareTier,
    modelBytes: sum(controls, links.packedLearnedStateBytes, ...facts.map(fact => fact.packedLearnedStateBytes)), nonpackedControlBytes: controls,
    runtimeMetadataReserveBytes: sum(catalogBytes, times(12, sum(...parents.map(parent => parent.rootBytes))), times(3, linkHeaderEnvelope)),
    savedMini: { selectedRoleBytes, trainingMasterBytes: masters, contextTokens, contextFloorTokens: contextTokens },
    modelContextGeometry: { leaves: shapes.map((shape, index) => ({ prefix: `mini-region-${index}`, width: shape.dModel, layers: shape.layers,
      workspaceSlots: shape.workspaceLatents })), attentionLayers: sum(...shapes.map(shape => shape.layers)),
      kvBytesPerToken: sum(...shapes.map(shape => times(8, shape.dModel, shape.layers))),
      workspaceStateBytes: sum(...shapes.map(shape => times(4, shape.workspaceLatents, sum(times(2, shape.dModel), 1)))),
      connectedActivityBytes: times(4, sum(times(2, joinedWidth), sum(...shapes.map(shape => shape.vsaDimensions)), times(shapes.length, 261))) },
    modelContextLimitTokens: contextTokens, modelHiddenSize: joinedWidth, modelWorkspaceSlots: sum(...shapes.map(shape => shape.workspaceLatents)),
    fixedWorkingMemoryItems: workingMemoryItems, minimumStoragePoolBytes: config.storagePoolBytes,
    acceleratorAvailable: false, allowStorageSpill: false, admissionScope: "existing-runtime" };
  const cpuHotBytes = Math.max(linkPayloadBytes, times(shapes.length, Math.max(...facts.map(fact => sum(fact.packedLearnedStateBytes, fact.trainingMasterBytes)))));
  const fullOutputBytesPerToken = sum(times(48, joinedWidth), ...shapes.map(shape => times(4, sum(times(32, shape.dModel), times(8, shape.feedForward),
    times(2, shape.vocabSize), times(8, Math.min(256, shape.workspaceLatents), shape.dModel)))));
  const stageRam = sum(catalogBytes, times(2 * MIB, 1 + parents.length), times(20, Math.max(...parents.map(source => source.maximumConversationRowBytes))),
    nested ? sum(times(64, joinedWidth), times(1024, contextTokens), times(4096, Math.max(...facts.map(fact => fact.currentContextTokens)))) : 0,
    4 * WINDOW);
  const evaluate = (ceiling?: number) => {
    const stock = planWorkingMemory({ ...accounting, effectiveSystemRamBudgetBytes: ceiling });
    const evidence = stock.context.evidence, pageTokens = evidence.pageTokens;
    if (!count(pageTokens, 1) || pageTokens > 256) throw new Error("Mini merge needs the existing measured page geometry.");
    const residentBytes = Math.max(evidence.selectedContextResidentBytes, times(shapes.length, Math.max(...shapes.map(shape => sum(
      times(contextTokens, sum(times(8, shape.dModel, shape.layers), 96, Math.ceil(times(4096, shape.layers) / pageTokens))),
      times(4, shape.workspaceLatents, sum(times(2, shape.dModel), 1)))))));
    const tileBytes = Math.max(WINDOW, times(16, pageTokens, Math.max(...shapes.map(shape => shape.dModel))), times(contextTokens, fullOutputBytesPerToken));
    const requiredRamBytes = Math.max(sum(stock.resources.residentFoundationBytes, evidence.selectedContextResidentBytes,
      times(workingMemoryItems, evidence.estimatedResidentMemoryItemBytes), evidence.reservedTrainingTransferBytes),
      sum(stock.resources.runtimeOverheadBytes, Math.max(stageRam, sum(times(2, sum(cpuHotBytes, residentBytes)), tileBytes))));
    return { stock, requiredRamBytes, pager: { cpuHotBytes, residentBytes, tileBytes, pageTokens, scratchBytes: 0 as const } };
  };
  let measuredFit = evaluate();
  const fits = ({ stock, requiredRamBytes }: ReturnType<typeof evaluate>) => stock.allowed && requiredRamBytes <= stock.resources.currentOmniAvailableBytes;
  const hasMargin = ({ stock, requiredRamBytes }: ReturnType<typeof evaluate>) =>
    BigInt(requiredRamBytes) * 10n < BigInt(stock.resources.systemRamBudgetBytes) * 9n;
  const { systemRamBudgetBytes: startingBudget, safeRamPoolBytes: safeBudget, availableSafeRamBytes } = measuredFit.stock.resources;
  const currentMaximum = Math.min(safeBudget, availableSafeRamBytes);
  // Include the actual merge staging/verification cost, not just ordinary
  // saved Load. Never use the larger grant to select a different graph.
  if (ramPreference && (!fits(measuredFit) || !hasMargin(measuredFit)) && currentMaximum > startingBudget && fits(evaluate(currentMaximum))) {
    let lower = startingBudget, upper = currentMaximum;
    for (let step = 0; step < 32 && upper - lower > MIB; step++) {
      const middle = lower + Math.floor((upper - lower) / 2);
      if (fits(evaluate(middle))) upper = middle; else lower = middle;
    }
    let demand = Math.max(upper, measuredFit.requiredRamBytes);
    // A bigger budget can change the planner's CPU working buffers. Reprice
    // the same fixed geometry at each whole-percent increase before using it.
    for (let step = 0; step < 100; step++) {
      const increase = demandAllocationIncrease({ currentCeilingBytes: startingBudget, capacityBytes: safeBudget,
        authorizedMaximumBytes: currentMaximum, requiredBytes: demand, enabled: true, autoIncrease: true });
      if (!increase.raised || !increase.fitsSelectedMargin) break;
      const candidate = evaluate(increase.ceilingBytes);
      if (fits(candidate) && hasMargin(candidate)) {
        measuredFit = candidate;
        candidate.stock.resources = { ...candidate.stock.resources, systemRamBaselineBudgetBytes: startingBudget,
          systemRamEffectivePercent: increase.effectivePercent ?? undefined, systemRamPlannedDemandBytes: Math.max(demand, candidate.requiredRamBytes) };
        candidate.stock.warnings = [...candidate.stock.warnings,
          "RAM auto-increase raised the effective allocation for this reviewed Mini merge without changing the saved percentage or retained geometry."];
        break;
      }
      if (candidate.requiredRamBytes <= demand) break;
      demand = candidate.requiredRamBytes;
    }
  }
  const { stock, requiredRamBytes, pager } = measuredFit;
  const minimumRamGrantBytes = ramPreference ? exact(BigInt(requiredRamBytes) * 10n / 9n + 1n) : requiredRamBytes;
  const diskSpace = calculateDiskSpaceReport({ measuredAt: stock.diskSpace.measuredAt, diskTotalBytes: resources.diskTotalBytes,
    diskFreeBytes: resources.diskFreeBytes, mandatoryReserveBytes: stock.diskSpace.mandatoryReserveBytes, components: { operationWriteBytes: requiredStorageBytes } });
  if (diskSpace.paused || config.storagePoolMode === "manual" && config.storagePoolBytes > stock.resources.maximumStoragePoolBytes)
    throw new Error("The reviewed Mini storage pool and actual primary volume must cover the remaining native merge writes.");
  if (!fits(measuredFit) || (ramPreference && (!hasMargin(measuredFit) || minimumRamGrantBytes > availableSafeRamBytes)))
    throw new Error(`The preserved Mini regions cannot fit the reviewed current CPU allocation. ${stock.blockers.join(" ")}`);
  const plan: WorkingMemoryResourcePlan = { ...stock, diskSpace,
    resources: { ...stock.resources, sharedStoragePoolBytes: config.storagePoolBytes },
    context: { ...stock.context, autoTokens: contextTokens, extendedTokens: contextTokens,
      suitableMinimumTokens: contextTokens, suitableMaximumTokens: contextTokens },
    suitableRange: { minimumItems: workingMemoryItems, autoItems: workingMemoryItems, maximumItems: workingMemoryItems, extendedItems: workingMemoryItems } };
  await files.requireCurrent();
  const currentTarget = await lstat(input.targetDirectory, { bigint: true });
  if (!currentTarget.isDirectory() || currentTarget.dev !== target.dev || currentTarget.ino !== target.ino || inputSignature(input) !== signature)
    throw new Error("Mini merge target, settings, or parent order changed during review.");
  const prepared = freeze({ format: "omni-main-prepared-mini-full-merge", version: 1,
    storageDirectory: canonicalTarget, filesystemDeviceId, hardwareTier, config, plan,
    ...(request.spillPoolSelectionId ? { spillPoolSelectionId: request.spillPoolSelectionId } : {}),
    ...(ramPreference ? { ramPreference } : {}), parents: parents.map(parent => parent.source),
    regions: facts.map(({ source, shape, currentContextTokens, retainedBytes }) => ({ ...source, width: shape.dModel,
      workingMemoryItems: shape.workingMemoryItems, workspaceSlots: shape.workspaceLatents, contextTokens: currentContextTokens, retainedBytes })),
    links, retainedParentBytes, requiredRamBytes, minimumRamGrantBytes, requiredStorageBytes,
    pager, selectedRootSha256, workerAdmissionIssued: false } satisfies PreparedMiniFullMerge);
  issued.set(prepared, { input, signature, files, targetInode: target.ino });
  return prepared;
}

/** Rejoin the original preparation after registry/resource awaits. The
 * actual coordinator and launch publisher still own the Worker permission. */
export async function requirePreparedMiniFullMerge(input: FullMergeAssemblyInput, prepared: PreparedMiniFullMerge): Promise<void> {
  const witness = issued.get(prepared);
  if (!witness || witness.input !== input || witness.signature !== inputSignature(input))
    throw new Error("Mini merge requires its original Main-issued frozen review.");
  await witness.files.requireCurrent();
  const target = await lstat(input.targetDirectory, { bigint: true });
  if (await realpath(input.targetDirectory) !== prepared.storageDirectory ||
      !target.isDirectory() || String(target.dev) !== prepared.filesystemDeviceId || target.ino !== witness.targetInode ||
      witness.signature !== inputSignature(input))
    throw new Error("Mini merge changed its original primary target or reviewed parents.");
}
