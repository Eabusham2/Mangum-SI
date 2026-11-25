/** Main-owned actual native26 merge selection. The coordinator still owns
 * parent freeze, destination access, source files, cancellation and publish.
 */
import { createHash } from "node:crypto";
import { lstat } from "node:fs/promises";
import { join, relative, resolve, sep } from "node:path";
import type { BrainConfig } from "../shared/types";
import type { FullMergeAssemblyInput } from "./fullBrainMerge";
import { ResourcePlanner, type UltraConnectedWorkingMemoryResourcePlan } from "./resourcePlanner";
import { readUltraPersistedForestCensus, assertUltraForestCensusCurrent, ultraPersistedCensusSource, type UltraPersistedResourceCensus } from "./ultraPersistedResourceCensus";
import { ultraConnectedArchitectureParents, validateUltraConnectedNativeArchitectureDescriptor } from "./ultraConnectedArchitecture";
import type { NativeArchitectureShape } from "./nativeCoreInventory";
import type { UltraConnectedSizingParent } from "./ultraConnectedArchitectureProfile";
import { wholeBrainCatalogCanonical } from "./wholeBrainCatalogPortability";

const SHA = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/;
const sum = (a: number, b: number) => { const n = a + b; if (!Number.isSafeInteger(n)) throw new Error("Native merge source dimensions exceed exact safe arithmetic."); return n; };
const digest = (value: unknown) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
function freeze<T>(value: T): T { if (value && typeof value === "object" && !Object.isFrozen(value)) { Object.values(value).forEach(freeze); Object.freeze(value); } return value; }
function gcd(a: number, b: number): number { while (b) [a, b] = [b, a % b]; return a; }

export interface PreparedUltraFullMerge {
  readonly config: BrainConfig;
  readonly plan: UltraConnectedWorkingMemoryResourcePlan;
  readonly parents: readonly Readonly<{ brainId: string; generationSha256: string; enginePath: string }>[];
  readonly resumedNativeBoundary: boolean;
}
const issued = new WeakMap<PreparedUltraFullMerge, { input: FullMergeAssemblyInput; signature: string; request: string; sources: readonly UltraPersistedResourceCensus[] }>();
const signature = (value: PreparedUltraFullMerge) => digest([value.config, value.plan, value.parents, value.resumedNativeBoundary]);

/** Selecting the bridge's scalar geometry never reconstructs parent decoders.
 * Actual grown layers/context are supplied separately by the issued census.
 */
function selectedShape(parents: readonly UltraConnectedSizingParent[], config: BrainConfig): NativeArchitectureShape {
  const shapes = ultraConnectedArchitectureParents(parents).map(parent => parent.architecture.shape);
  const total = (key: "dModel" | "feedForward" | "vsaDimensions" | "routerNeurons") => shapes.reduce((count, value) => sum(count, value[key]), 0);
  const items = config.workingMemorySlots;
  if (!Number.isSafeInteger(items) || items < 1) throw new Error("Review valid destination working capacity before native merge.");
  return { dModel: total("dModel"), feedForward: total("feedForward"), vsaDimensions: total("vsaDimensions"), routerNeurons: total("routerNeurons"),
    layers: Math.max(...shapes.map(value => value.layers)), nHeads: shapes.reduce((heads, value) => gcd(heads, value.nHeads), shapes[0]!.nHeads),
    modalityChannels: Math.max(...shapes.map(value => value.modalityChannels)), imageSize: Math.max(...shapes.map(value => value.imageSize)),
    audioSamples: Math.max(...shapes.map(value => value.audioSamples)), videoFrames: Math.max(...shapes.map(value => value.videoFrames)),
    workingMemoryItems: items, workspaceLatents: Math.max(8, Math.floor(items / 4)), vocabSize: 261, liquidMode: shapes[0]!.liquidMode };
}

/** Read the coordinator's isolated snapshots; no live-parent model is loaded. */
export async function prepareUltraFullMerge(input: FullMergeAssemblyInput, planner: ResourcePlanner): Promise<PreparedUltraFullMerge> {
  if (input.request.hardwareTier !== "ultra-workstation" || !ID.test(input.targetBrainId) || input.parents.length < 2 ||
      new Set(input.parents.map(parent => parent.brainId)).size !== input.parents.length || input.request.config.nativeArchitecture !== undefined) throw new Error("Native26 merge requires reviewed distinct original parents, not caller architecture/count overrides.");
  const readOptions = { signal: input.signal, admit: input.admit };
  const sourceParents: UltraConnectedSizingParent[] = [], declarations: Array<{ brainId: string; generationSha256: string; enginePath: string }> = [];
  for (const parent of input.parents) {
    input.signal?.throwIfAborted();
    if (!ID.test(parent.brainId) || !SHA.test(parent.generationSha256) || parent.brainId === input.targetBrainId) throw new Error("Native merge has an invalid sealed source identity.");
    const root = await input.materializeParent(parent.brainId);
    const expected = join(resolve(input.targetDirectory), "merge", "parents", parent.brainId);
    if (resolve(root) !== expected) throw new Error("Native source census must use the coordinator's isolated parent snapshot.");
    const engine = join(root, "engine"), census = await readUltraPersistedForestCensus(engine, parent.brainId, undefined, readOptions);
    const source = ultraPersistedCensusSource(census), config = source.metadata.config as Record<string, unknown>;
    if (config.hardware_tier !== "ultra-workstation") throw new Error("Native26 connected merge cannot reinterpret an ordinary16-level parent.");
    const regionId = "r-" + createHash("sha256").update(parent.brainId + "\0" + parent.generationSha256).digest("hex").slice(0, 32);
    sourceParents.push({ regionId, parentIds: [parent.brainId], census });
    declarations.push({ brainId: parent.brainId, generationSha256: parent.generationSha256,
      enginePath: relative(input.targetDirectory, engine).split(sep).join("/") });
  }
  const shape = selectedShape(sourceParents, input.request.config);
  let current: UltraPersistedResourceCensus | undefined;
  try {
    await lstat(join(input.targetDirectory, "engine", "brain.json"));
    current = await readUltraPersistedForestCensus(join(input.targetDirectory, "engine"), input.targetBrainId, undefined, readOptions);
  } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
  if (current) {
    const saved = validateUltraConnectedNativeArchitectureDescriptor((ultraPersistedCensusSource(current).metadata.config as Record<string, unknown>).native_architecture);
    if (wholeBrainCatalogCanonical(saved.connected.parents) !== wholeBrainCatalogCanonical(ultraConnectedArchitectureParents(sourceParents)) ||
        wholeBrainCatalogCanonical(saved.shape) !== wholeBrainCatalogCanonical(shape)) throw new Error("Resumed native merge differs from its original selected complete parents or geometry.");
  }
  const requested = input.request.config;
  const plan = await planner.planUltraConnected({ hardwareTier: "ultra-workstation", brainId: input.targetBrainId,
    mode: "manual", requestedItems: String(shape.workingMemoryItems), requestedContextTokens: String(requested.contextWindowTokens),
    deviceResources: requested.deviceResources, spillPoolSelectionId: input.request.spillPoolSelectionId,
    systemRamMode: requested.systemRamMode, systemRamSharePercent: requested.systemRamSharePercent,
    storagePoolMode: requested.storagePoolMode, storagePoolBytes: requested.storagePoolMode === "manual" ? String(requested.storagePoolBytes) : undefined
  }, { ...(current ? { currentCensus: current, admissionScope: "existing-runtime" as const } : { parents: sourceParents, shape }),
    sourceReadOptions: readOptions, enforceContextFloor: false });
  if (!plan.allowed) throw new Error(`The preserved native26 forest cannot be merged safely: ${plan.blockers.join(" ")}`);
  const descriptor = validateUltraConnectedNativeArchitectureDescriptor(plan.nativeArchitecture);
  const config: BrainConfig = freeze({ ...structuredClone(requested), nativeArchitecture: descriptor,
    workingMemorySlots: plan.selectedItems, contextWindowTokens: plan.context.selectedTokens,
    memoryOffloadBytes: plan.resources.configuredMemorySpillBytes, contextOffloadBudgetBytes: plan.context.evidence.contextOffloadBudgetBytes ?? 0,
    memoryResidentItems: plan.offload.residentMemoryItems, memoryOffloadSlowdownPercent: plan.offload.estimatedSlowdownPercent,
    systemRamMode: plan.resources.systemRamMode, systemRamSharePercent: plan.resources.systemRamMode === "manual" ? plan.resources.systemRamSharePercent : 0,
    storagePoolMode: plan.resources.storagePoolMode, storagePoolBytes: plan.resources.sharedStoragePoolBytes,
    storageBytesPerSecond: plan.offload.benchmark.storageBytesPerSecond });
  const prepared: PreparedUltraFullMerge = Object.freeze({ config, plan, parents: Object.freeze(declarations.map(parent => Object.freeze(parent))), resumedNativeBoundary: current !== undefined });
  issued.set(prepared, { input, request: digest(input.request), signature: signature(prepared), sources: Object.freeze([...sourceParents.map(parent => parent.census), ...(current ? [current] : [])]) });
  return prepared;
}

/** After shared admission callbacks, immediately before the actual native RPC. */
export async function requirePreparedUltraFullMerge(input: FullMergeAssemblyInput, value: PreparedUltraFullMerge): Promise<void> {
  const custody = issued.get(value);
  if (!custody || custody.input !== input || custody.request !== digest(input.request) || custody.signature !== signature(value)) throw new Error("Native merge requires its unchanged main-issued selected source/plan custody.");
  for (const source of custody.sources) await assertUltraForestCensusCurrent(source, { signal: input.signal, admit: input.admit });
}
