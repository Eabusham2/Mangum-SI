/** Descriptor4 mirrors the source's closed preserved-forest contract.
 * A descriptor is a value, NOT resource/file authority. Main issued census
 * custody is checked separately at the construction/planner consumer.
 */
import { createHash } from "node:crypto";
import { ultraConnectedBridgeInventory, type UltraConnectedShape, type UltraConnectedSizingParent } from "./ultraConnectedArchitectureProfile";
import { validateUltraNativeArchitectureDescriptor, validateUltraNativeShape, type UltraNativeArchitectureDescriptor,
  type UltraNativeSizing } from "./ultraNativeArchitecture";
import { ULTRA_ACTUAL_INVENTORY_KEYS, ultraActualInventory, ultraPersistedCensusSource, type UltraActualInventory } from "./ultraPersistedResourceCensus";
import type { NativeArchitectureShape } from "./nativeCoreInventory";
import type { UltraCompleteParentHeader } from "./ultraConnectedCompleteHeader";

type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/;
const BASE = ["format", "formatVersion", "architecture", "externalPretrainedWeights", "hardwareTier", "shape", "inventory", "sizing", "qualityEvidence", "runtimeProfile", "connected", "sha256"];
const PARENT = ["regionId", "parentIds", "sourceBrainId", "architecture", "sourceMetadataSha256", "sourceComplete", "sourceCatalogSha256", "actualInventory"];
const CURRENT = ["format", "version", "scope", "geometry", "geometryTimelineSha256"];
const AXES = ["d_model", "d_ff", "n_heads", "idea_dim"] as const;
const FLOORS = new Set(["maximumPackedOwnerBytes", "minimumPackedTileBytes", "minimumPackedTileScratchBytes"]);
const safe = (value: unknown): number => { if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) throw new Error("Connected native census requires nonnegative exact safe integers."); return value; };
const sum = (a: number, b: number): number => safe(a + b);
function object(value: unknown, names?: readonly string[]): Row {
  if (!value || typeof value !== "object" || Array.isArray(value) || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new Error("Connected native descriptor requires a closed plain object.");
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(descriptors).some(key => typeof key !== "string" || !descriptors[key]?.enumerable || !("value" in descriptors[key]!)) ||
      names && (Reflect.ownKeys(descriptors).length !== names.length || names.some(key => !Object.hasOwn(descriptors, key)))) throw new Error("Connected native descriptor field closure differs.");
  return value as Row;
}
function text(value: unknown): string {
  if (typeof value !== "string" || !value || value.includes("\0") || Buffer.byteLength(value) > 4096 ||
      /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(value)) throw new Error("Connected native descriptor source identity differs.");
  return value;
}
function sha(value: unknown): string { if (typeof value !== "string" || !SHA.test(value)) throw new Error("Connected native descriptor source digest differs."); return value; }
function unicode(value: string): string {
  if (/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(value)) throw new Error("Connected native descriptor strings must be valid Unicode.");
  return value;
}
function order(a: string, b: string): number {
  const left = Array.from(a), right = Array.from(b);
  for (let index = 0; index < Math.min(left.length, right.length); index++) {
    const delta = left[index]!.codePointAt(0)! - right[index]!.codePointAt(0)!; if (delta) return delta;
  }
  return left.length - right.length;
}
function canonical(value: unknown): string {
  if (value === null || typeof value === "boolean") return JSON.stringify(value);
  if (typeof value === "number" && Number.isSafeInteger(value)) return JSON.stringify(value);
  if (typeof value === "string") return JSON.stringify(unicode(value));
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  const row = object(value);
  return "{" + Object.keys(row).sort(order).map(key => JSON.stringify(unicode(key)) + ":" + canonical(row[key])).join(",") + "}";
}
function digest(value: unknown): string { return createHash("sha256").update(canonical(value)).digest("hex"); }
function freeze<T>(value: T): T { if (value && typeof value === "object" && !Object.isFrozen(value)) { Object.values(value).forEach(freeze); Object.freeze(value); } return value; }

export interface UltraConnectedArchitectureParent {
  regionId: string;
  parentIds: string[];
  sourceBrainId: string;
  architecture: UltraNativeArchitectureDescriptor | UltraConnectedNativeArchitectureDescriptor;
  sourceMetadataSha256: string;
  sourceComplete: UltraCompleteParentHeader;
  sourceCatalogSha256: string;
  actualInventory: UltraActualInventory;
  currentGeometry?: UltraCurrentParentGeometry;
}
export interface UltraCurrentParentGeometry {
  format: "omni-ultra-current-parent-geometry"; version: 1; scope: "single" | "bridge";
  geometry: { d_model: number; d_ff: number; n_heads: number; idea_dim: number };
  geometryTimelineSha256: string;
}
function birthGeometry(parent: Pick<UltraConnectedArchitectureParent, "architecture">) {
  const shape = parent.architecture.shape;
  return { d_model: shape.dModel, d_ff: shape.feedForward, n_heads: shape.nHeads, idea_dim: shape.dModel };
}
/** Pure binding only. Actual source custody still verifies the selected journal. */
export function ultraConnectedParentGeometry(parent: UltraConnectedArchitectureParent) {
  const birth = birthGeometry(parent);
  if (parent.currentGeometry === undefined) return birth;
  const record = object(parent.currentGeometry, CURRENT), geometry = object(record.geometry, AXES);
  const scope = parent.architecture.formatVersion === 4 ? "bridge" : "single";
  if (record.format !== "omni-ultra-current-parent-geometry" || record.version !== 1 || record.scope !== scope) {
    throw new Error("Connected current parent geometry has another closed native scope.");
  }
  for (const name of AXES) if (safe(geometry[name]) < 1) throw new Error("Connected current parent dimensions must be positive.");
  if (geometry.idea_dim !== geometry.d_model || Number(geometry.d_model) < birth.d_model || Number(geometry.d_ff) < birth.d_ff
      || scope === "single" && (Number(geometry.d_model) % Number(geometry.n_heads) !== 0
        || (Number(geometry.d_model) / Number(geometry.n_heads)) % 2 !== 0)) {
    throw new Error("Connected current parent geometry must preserve its original shared growing axes.");
  }
  sha(record.geometryTimelineSha256);
  return geometry as unknown as UltraCurrentParentGeometry["geometry"];
}
function currentShape(parent: UltraConnectedArchitectureParent): NativeArchitectureShape {
  const geometry = ultraConnectedParentGeometry(parent);
  return { ...parent.architecture.shape, dModel: geometry.d_model, feedForward: geometry.d_ff, nHeads: geometry.n_heads };
}
export function ultraConnectedArchitectureInventory(parents: readonly UltraConnectedArchitectureParent[], bridge: ReturnType<typeof ultraConnectedBridgeInventory>) {
  if (!parents.length) throw new Error("Connected inventory omitted its preserved parents.");
  const actual = Object.fromEntries(ULTRA_ACTUAL_INVENTORY_KEYS.map(key => [key,
    parents.reduce((total, parent) => FLOORS.has(key) ? Math.max(total, safe(parent.actualInventory[key])) : sum(total, safe(parent.actualInventory[key])), 0)])) as unknown as UltraActualInventory;
  return { parentActualInventory: actual, bridgeInventory: bridge,
    projectionOwners: sum(actual.projectionOwners, bridge.projectionOwners),
    logicalProjectionParameters: sum(actual.logicalProjectionParameters, bridge.logicalParameters),
    corticalOwners: actual.corticalOwners, maximumPackedOwnerBytes: Math.max(actual.maximumPackedOwnerBytes, bridge.maximumPackedOwnerBytes),
    minimumPackedTileBytes: Math.max(actual.minimumPackedTileBytes, bridge.minimumPackedTileBytes),
    minimumPackedTileScratchBytes: Math.max(actual.minimumPackedTileScratchBytes, bridge.minimumPackedTileScratchBytes),
    corticalReadoutBytesPerToken: actual.corticalReadoutBytesPerToken, newRootPersistedPhysicalPayloadBytes: null };
}
export interface UltraConnectedNativeArchitectureDescriptor {
  format: "omni-main-selected-native-architecture"; formatVersion: 4; architecture: "OmniCortex";
  externalPretrainedWeights: false; hardwareTier: "ultra-workstation"; shape: NativeArchitectureShape;
  inventory: ReturnType<typeof ultraConnectedArchitectureInventory>; sizing: UltraNativeSizing;
  qualityEvidence: "unmeasured-native-quality-deferred"; runtimeProfile: "native-ultra26-connected-v1";
  connected: { format: "omni-ultra-connected-architecture"; version: 1; parents: UltraConnectedArchitectureParent[];
    bridgeShape: UltraConnectedShape; bridgeInventory: ReturnType<typeof ultraConnectedBridgeInventory> };
  sha256: string;
}

function validate(value: unknown, depth: number, budget: { used: number }): UltraConnectedNativeArchitectureDescriptor {
  if (depth > 16 || ++budget.used > 100000) throw new Error("Connected descriptor exceeds its bounded metadata validation envelope.");
  const row = object(value, BASE);
  if (row.format !== "omni-main-selected-native-architecture" || row.formatVersion !== 4 || row.architecture !== "OmniCortex" ||
      row.externalPretrainedWeights !== false || row.hardwareTier !== "ultra-workstation" || row.runtimeProfile !== "native-ultra26-connected-v1" ||
      row.qualityEvidence !== "unmeasured-native-quality-deferred") throw new Error("Connected descriptor4 cannot name another runtime/quality profile.");
  const shape = validateUltraNativeShape(row.shape), connected = object(row.connected, ["format", "version", "parents", "bridgeShape", "bridgeInventory"]);
  if (connected.format !== "omni-ultra-connected-architecture" || connected.version !== 1 || !Array.isArray(connected.parents) || connected.parents.length < 1 || connected.parents.length > 1024) throw new Error("Connected descriptor4 needs its closed ordered native parent closure.");
  const regions = new Set<string>(), aliases = new Set<string>();
  const parents: UltraConnectedArchitectureParent[] = connected.parents.map(item => {
    const fields = object(item);
    const parent = object(fields, Object.hasOwn(fields, "currentGeometry") ? [...PARENT, "currentGeometry"] : PARENT), region = text(parent.regionId);
    if (regions.has(region)) throw new Error("Connected descriptor repeats a deduplicated region."); regions.add(region);
    if (!Array.isArray(parent.parentIds) || !parent.parentIds.length || new Set(parent.parentIds).size !== parent.parentIds.length) throw new Error("Connected descriptor aliases are not exact distinct source identities.");
    for (const id of parent.parentIds) { text(id); if (aliases.has(id)) throw new Error("Connected descriptor repeats a historical source alias."); aliases.add(id); }
    if (!parent.parentIds.includes(text(parent.sourceBrainId))) throw new Error("Connected representative is not a source parent alias.");
    sha(parent.sourceMetadataSha256); sha(parent.sourceCatalogSha256);
    const complete = object(parent.sourceComplete, ["format", "version", "pointer", "metadataSha256"]), pointer = object(complete.pointer, ["format", "version", "owner", "generation", "revision", "manifestSha256"]);
    if (complete.format !== "omni-ultra-complete-brain-state" || complete.version !== 1 || pointer.format !== "omni-ultra-state-pointer" || pointer.version !== 1 ||
        pointer.owner !== "brain-ultra-complete:" + createHash("sha256").update(String(parent.sourceBrainId)).digest("hex") ||
        typeof pointer.generation !== "string" || !/^gen-[a-f0-9]{32}$/.test(pointer.generation)) throw new Error("Connected source complete pointer has another actual brain identity.");
    safe(pointer.revision); sha(pointer.manifestSha256); sha(complete.metadataSha256);
    const architecture = object(parent.architecture).formatVersion === 4 ? validate(parent.architecture, depth + 1, budget) : validateUltraNativeArchitectureDescriptor(parent.architecture);
    const actual = object(parent.actualInventory, ULTRA_ACTUAL_INVENTORY_KEYS);
    for (const number of Object.values(actual)) safe(number);
    if (Number(actual.activeParallelContacts) > Number(actual.parallelContactSlots) || !actual.projectionOwners || !actual.corticalOwners) throw new Error("Connected actual census has invalid native owner/contact closure.");
    const normalized = { ...parent, architecture } as unknown as UltraConnectedArchitectureParent;
    ultraConnectedParentGeometry(normalized);
    return normalized;
  });
  const shapes = parents.map(currentShape);
  const total = (key: "dModel" | "vsaDimensions" | "routerNeurons" | "feedForward") => shapes.reduce((count, value) => sum(count, value[key]), 0);
  if (shape.dModel !== total("dModel") || shape.vsaDimensions !== total("vsaDimensions") || shape.routerNeurons !== total("routerNeurons") || shape.feedForward !== total("feedForward") ||
      shape.layers !== Math.max(...shapes.map(value => value.layers)) || shapes.some(value => value.vocabSize !== shape.vocabSize)) throw new Error("Connected selected shape omits or reinterprets preserved native geometry.");
  const bridgeShape: UltraConnectedShape = { ideaDimensions: shape.dModel, vsaDimensions: shape.vsaDimensions, routerNeurons: shape.routerNeurons,
    modalityChannels: shape.modalityChannels, liquidMode: shape.liquidMode };
  const bridge = ultraConnectedBridgeInventory(shapes.map(value => ({ dModel: value.dModel, vsaDimensions: value.vsaDimensions })), bridgeShape);
  if (canonical(connected.bridgeShape) !== canonical(bridgeShape) || canonical(connected.bridgeInventory) !== canonical(bridge) ||
      canonical(row.inventory) !== canonical(ultraConnectedArchitectureInventory(parents, bridge))) throw new Error("Connected native descriptor exact new bridge/actual census aggregate differs.");
  const selectedSizing = object(row.sizing);
  for (const [key, item] of Object.entries(selectedSizing)) {
    unicode(key);
    if (!(item === null || typeof item === "boolean" || typeof item === "string" || typeof item === "number" && Number.isSafeInteger(item))) throw new Error("Connected sizing must contain flat safe canonical primitives.");
  }
  const { sha256: checksum, ...body } = row;
  if (sha(checksum) !== digest(body)) throw new Error("Connected native descriptor hash mismatch.");
  return freeze(structuredClone({ ...row, shape, connected: { ...connected, parents } })) as unknown as UltraConnectedNativeArchitectureDescriptor;
}
export function validateUltraConnectedNativeArchitectureDescriptor(value: unknown): UltraConnectedNativeArchitectureDescriptor {
  return validate(value, 0, { used: 0 });
}
export function makeUltraConnectedNativeArchitecture(shape: NativeArchitectureShape, parents: UltraConnectedArchitectureParent[], sizing: UltraNativeSizing): UltraConnectedNativeArchitectureDescriptor {
  const selected = validateUltraNativeShape(shape);
  const bridgeShape: UltraConnectedShape = { ideaDimensions: selected.dModel, vsaDimensions: selected.vsaDimensions, routerNeurons: selected.routerNeurons,
    modalityChannels: selected.modalityChannels, liquidMode: selected.liquidMode };
  const bridgeInventory = ultraConnectedBridgeInventory(parents.map(parent => ({ dModel: ultraConnectedParentGeometry(parent).d_model, vsaDimensions: parent.architecture.shape.vsaDimensions })), bridgeShape);
  const body = { format: "omni-main-selected-native-architecture", formatVersion: 4, architecture: "OmniCortex", externalPretrainedWeights: false,
    hardwareTier: "ultra-workstation", shape: selected, inventory: ultraConnectedArchitectureInventory(parents, bridgeInventory), sizing,
    qualityEvidence: "unmeasured-native-quality-deferred", runtimeProfile: "native-ultra26-connected-v1",
    connected: { format: "omni-ultra-connected-architecture", version: 1, parents, bridgeShape, bridgeInventory } };
  return validateUltraConnectedNativeArchitectureDescriptor({ ...body, sha256: digest(body) });
}
/** Only issued current source snapshots may manufacture parent evidence. */
export function ultraConnectedArchitectureParents(parents: readonly UltraConnectedSizingParent[]): UltraConnectedArchitectureParent[] {
  return parents.map(parent => {
    const census = parent.census, proof = ultraPersistedCensusSource(census), config = object(proof.metadata.config);
    const architecture = object(config.native_architecture).formatVersion === 4 ? validateUltraConnectedNativeArchitectureDescriptor(config.native_architecture) : validateUltraNativeArchitectureDescriptor(config.native_architecture);
    const result: UltraConnectedArchitectureParent = { regionId: parent.regionId, parentIds: [...parent.parentIds], sourceBrainId: census.source.brainId, architecture,
      sourceMetadataSha256: proof.metadataSha256, sourceComplete: structuredClone(proof.metadata.ultra_state) as UltraCompleteParentHeader,
      sourceCatalogSha256: sha(object(proof.metadata.whole_brain_catalog).bindingSha256), actualInventory: ultraActualInventory(census) };
    const birth = birthGeometry(result), actual = Object.fromEntries(AXES.map(key => [key, safe(config[key])])) as unknown as UltraCurrentParentGeometry["geometry"];
    if (AXES.some(key => actual[key] !== birth[key])) {
      const timeline = object(proof.metadata.ultra_geometry_timeline), scope = architecture.formatVersion === 4 ? "bridge" : "single";
      const { sha256: checksum, ...body } = timeline;
      if (timeline.format !== "omni-ultra-native-geometry-timeline" || timeline.version !== 1 || timeline.scope !== scope
          || timeline.domainOwner !== object(object(proof.metadata.mutable_state).pointer).owner
          || canonical(timeline.birthGeometry) !== canonical(birth) || canonical(timeline.currentGeometry) !== canonical(actual)
          || sha(checksum) !== digest(body) || census.dModel !== actual.d_model || census.feedForward !== actual.d_ff
          || census.vsaDimensions !== architecture.shape.vsaDimensions) {
        throw new Error("Current native parent dimensions lack their exact selected-source geometry journal/census.");
      }
      result.currentGeometry = { format: "omni-ultra-current-parent-geometry", version: 1, scope,
        geometry: actual, geometryTimelineSha256: checksum as string };
      ultraConnectedParentGeometry(result);
    }
    return result;
  });
}
