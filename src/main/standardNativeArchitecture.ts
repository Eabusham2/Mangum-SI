/** Explicit new-Standard native16 birth layout. Old descriptor1/2 are unchanged.
 * A sealed layout is not a runtime/readiness or trained-quality certificate.
 */
import { createHash } from "node:crypto";
import type { StandardHardwareTier } from "../shared/types";
import { nativeCoreInventory, type NativeArchitectureShape } from "./nativeCoreInventory";
import { standardRegionalGeometry, standardRegionalInventory } from "./standardRegionalInventory";
import { standardSensoryInventory } from "./standardSensoryInventory";

export const STANDARD_NATIVE_ARCHITECTURE_VERSION = 5;
export const STANDARD_NATIVE_RUNTIME_PROFILE = "native-standard16-overlapping-regional-v2";
const shapeKeys = ["dModel", "layers", "feedForward", "nHeads", "vsaDimensions", "routerNeurons", "modalityChannels",
  "imageSize", "audioSamples", "videoFrames", "workingMemoryItems", "workspaceLatents", "vocabSize", "liquidMode"] as const;

function record(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return (prototype === null || prototype === Object.prototype) && Reflect.ownKeys(value).every(key => {
    const field = Object.getOwnPropertyDescriptor(value, key);
    return typeof key === "string" && field?.enumerable === true && "value" in field;
  });
}

function exact(value: Record<string, unknown>, keys: readonly string[]): boolean {
  return Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key));
}

function closedArray(value: unknown): value is unknown[] {
  return Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype
    && Reflect.ownKeys(value).length === value.length + 1
    && Array.from({ length: value.length }, (_, index) => Object.getOwnPropertyDescriptor(value, String(index)))
      .every(field => field?.enumerable === true && "value" in field);
}

function unicode(value: string): string {
  for (let index = 0; index < value.length; index++) {
    const code = value.charCodeAt(index);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = value.charCodeAt(++index);
      if (!(next >= 0xdc00 && next <= 0xdfff)) throw new Error("Standard descriptor requires valid Unicode.");
    } else if (code >= 0xdc00 && code <= 0xdfff) throw new Error("Standard descriptor requires valid Unicode.");
  }
  return value;
}

function unicodeOrder(first: string, second: string): number {
  const left = Array.from(first, value => value.codePointAt(0)!);
  const right = Array.from(second, value => value.codePointAt(0)!);
  for (let index = 0; index < Math.min(left.length, right.length); index++) {
    if (left[index] !== right[index]) return left[index]! - right[index]!;
  }
  return left.length - right.length;
}

function canonical(value: unknown): string {
  if (value === null || typeof value === "boolean") return JSON.stringify(value);
  if (typeof value === "string") return JSON.stringify(unicode(value));
  if (typeof value === "number" && Number.isSafeInteger(value)) return JSON.stringify(value);
  if (closedArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (!record(value)) throw new Error("Standard descriptor requires closed canonical JSON objects and safe primitive values.");
  const keys = Object.keys(value);
  for (const key of keys) unicode(key);
  return `{${keys.sort(unicodeOrder).map(key => `${JSON.stringify(key)}:${canonical(value[key])}`).join(",")}}`;
}

function shapeValue(value: unknown): NativeArchitectureShape {
  if (!record(value) || !exact(value, shapeKeys) || shapeKeys.some(key => key !== "liquidMode"
      && (typeof value[key] !== "number" || !Number.isSafeInteger(value[key]) || Number(value[key]) < 1))) {
    throw new Error("Standard native shape requires its exact positive safe integer dimensions.");
  }
  const shape = value as unknown as NativeArchitectureShape;
  if (shape.dModel % shape.nHeads !== 0 || (shape.dModel / shape.nHeads) % 2 !== 0
      || shape.vocabSize !== 261 || shape.vsaDimensions <= 8 || shape.routerNeurons < 2
      || shape.imageSize < 8 || shape.imageSize % 4 !== 0 || shape.audioSamples < 4 || shape.audioSamples % 4 !== 0
      || shape.videoFrames < 2 || !["cfc", "ltc"].includes(shape.liquidMode)
      || shape.workspaceLatents !== Math.max(8, Math.floor(shape.workingMemoryItems / 4))) {
    throw new Error("Standard native shape violates the actual native16 constructor geometry.");
  }
  return { ...shape };
}

export function standardFreshInventory(value: unknown, regions = 2, revisits = 2) {
  const shape = shapeValue(value);
  const base = nativeCoreInventory(shape, "block-sparse-v1", 2);
  const regional = standardRegionalInventory(shape.dModel, regions, revisits);
  const sensory = standardSensoryInventory(shape.dModel, shape.modalityChannels);
  const result = { ...base,
    logicalParameters: base.logicalParameters + regional.logicalContacts + sensory.logicalContacts,
    projectionParameters: base.projectionParameters + regional.logicalContacts + sensory.logicalContacts,
    packedWeightBytes: base.packedWeightBytes + regional.packedSignBytes + sensory.packedSignBytes,
    resistanceBytes: base.resistanceBytes + regional.rowResistanceBytes + sensory.rowResistanceBytes,
    packedOwners: base.packedOwners + regional.owners + sensory.owners,
    maximumProjectionBytes: Math.max(base.maximumProjectionBytes, regional.maximumProjectionBytes, sensory.maximumProjectionBytes),
    gainAndRateBytes: base.gainAndRateBytes + regional.gainAndRateBytes + sensory.gainAndRateBytes,
    staticNonweightTensorBytes: base.staticNonweightTensorBytes + regional.rowResistanceBytes
      + regional.gainAndRateBytes + regional.parallelTopologyControlBytes + sensory.rowResistanceBytes
      + sensory.gainAndRateBytes + sensory.parallelTopologyControlBytes,
    maximumUpdateScratchBytes: Math.max(base.maximumUpdateScratchBytes!, regional.maximumUpdateScratchBytes, sensory.maximumUpdateScratchBytes),
    connectionStateBytes: base.connectionStateBytes! + regional.connectionStateBytes + sensory.connectionStateBytes,
    packedLearnedStateBytes: base.packedLearnedStateBytes! + regional.packedLearnedStateBytes + sensory.packedLearnedStateBytes,
    parallelTopologyControlBytes: base.parallelTopologyControlBytes! + regional.parallelTopologyControlBytes + sensory.parallelTopologyControlBytes,
    regionalProjectionOwners: regional.owners,
    regionalLogicalParameters: regional.logicalContacts,
    regionalMinimumStateBytes: regional.regionalStateBytes,
    regionalMinimumCandidateBytes: regional.regionalCandidateBytes,
    regionalRetainedPredecessorBytes: regional.retainedPredecessorBytes,
    regionalRetainedReadoutBytes: regional.retainedReadoutBytes,
    regionalTransitionScratchReserveBytes: regional.transitionScratchReserveBytes,
    regionalMetadataReserveBytes: regional.metadataReserveBytes,
    sensoryProjectionOwners: sensory.owners,
    sensoryLogicalParameters: sensory.logicalContacts,
    sensoryMetadataReserveBytes: sensory.metadataReserveBytes,
  };
  if (Object.values(result).some(number => !Number.isSafeInteger(number) || number < 0)) {
    throw new Error("Standard fresh inventory exceeds exact safe integer accounting.");
  }
  return result;
}

export type StandardFreshInventory = ReturnType<typeof standardFreshInventory>;
export type StandardArchitectureMutation = { mutation: "grow-experts"; addExperts: number }
  | { mutation: "grow-depth"; addLayers: number } | { mutation: "grow-router"; addNeurons: number }
  | { mutation: "grow-regions"; addRegions: number; neuronsPerRegion: number }
  | { mutation: "resize-width"; dModel: number; feedForward?: number; nHeads?: number }
  | { mutation: "repartition-heads"; nHeads: number };
export interface StandardEvolutionLineage {
  format: "omni-compatible-architecture-lineage" | "omni-native-candidate-architecture-lineage";
  formatVersion: 1 | 2;
  rootArchitectureSha256: string;
  parentArchitectureSha256: string;
  rootShape: NativeArchitectureShape;
  mutations: StandardArchitectureMutation[];
  normalizationAndHeadGeometryChanged: boolean;
  qualityVerified: false;
}
export interface StandardNativeArchitectureDescriptor {
  format: "omni-main-selected-native-architecture";
  formatVersion: typeof STANDARD_NATIVE_ARCHITECTURE_VERSION;
  architecture: "OmniCortex";
  externalPretrainedWeights: false;
  hardwareTier: StandardHardwareTier;
  shape: NativeArchitectureShape;
  regional: { format: "omni-standard-regional-revisiting"; version: 2; width: number; regions: number; revisits: number };
  inventory: StandardFreshInventory;
  sizing: Record<string, string | number | boolean | null>;
  qualityEvidence: "unmeasured-native-quality-deferred";
  runtimeProfile: typeof STANDARD_NATIVE_RUNTIME_PROFILE;
  evolutionLineage?: StandardEvolutionLineage;
  sha256: string;
}

const descriptorKeys = ["format", "formatVersion", "architecture", "externalPretrainedWeights", "hardwareTier",
  "shape", "regional", "inventory", "sizing", "qualityEvidence", "runtimeProfile", "sha256"] as const;

export function standardNativeArchitectureSha256(value: Omit<StandardNativeArchitectureDescriptor, "sha256"> | StandardNativeArchitectureDescriptor): string {
  if (!record(value)) throw new Error("Standard architecture hash requires a closed object.");
  const payload = { ...value } as Record<string, unknown>;
  delete payload.sha256;
  return createHash("sha256").update(canonical(payload), "utf8").digest("hex");
}

function lineageMutation(value: unknown): StandardArchitectureMutation {
  const fields: Record<string, readonly string[]> = { "grow-experts": ["addExperts"], "grow-depth": ["addLayers"],
    "grow-router": ["addNeurons"], "grow-regions": ["addRegions", "neuronsPerRegion"],
    "resize-width": ["dModel", "feedForward", "nHeads"], "repartition-heads": ["nHeads"] };
  if (!record(value) || typeof value.mutation !== "string" || !Object.hasOwn(fields, value.mutation)) {
    throw new Error("Standard lineage has an unsupported mutation.");
  }
  const allowed = fields[value.mutation]!;
  const required = value.mutation === "resize-width" ? ["dModel"] : allowed;
  if (required.some(key => !Object.hasOwn(value, key)) || Object.keys(value).some(key => key !== "mutation"
      && (!allowed.includes(key) || typeof value[key] !== "number" || !Number.isSafeInteger(value[key]) || Number(value[key]) < 1))) {
    throw new Error("Standard lineage mutation dimensions/fields are not canonical.");
  }
  return { ...value } as StandardArchitectureMutation;
}

function atShape(base: StandardNativeArchitectureDescriptor, value: NativeArchitectureShape): StandardNativeArchitectureDescriptor {
  const shape = shapeValue(value);
  const { projectionScale: _scale, ...regional } = standardRegionalGeometry(shape.dModel, base.regional.regions, base.regional.revisits);
  const next = { ...base, shape, regional, inventory: standardFreshInventory(shape, regional.regions, regional.revisits) };
  return { ...next, sha256: standardNativeArchitectureSha256(next) };
}

function evolutionLineage(current: StandardNativeArchitectureDescriptor): StandardEvolutionLineage {
  const lineage: unknown = current.evolutionLineage;
  if (!record(lineage) || !exact(lineage, ["format", "formatVersion", "rootArchitectureSha256", "parentArchitectureSha256",
    "rootShape", "mutations", "normalizationAndHeadGeometryChanged", "qualityVerified"])
      || !(lineage.format === "omni-compatible-architecture-lineage" && lineage.formatVersion === 1
        || lineage.format === "omni-native-candidate-architecture-lineage" && lineage.formatVersion === 2)
      || typeof lineage.normalizationAndHeadGeometryChanged !== "boolean" || lineage.qualityVerified !== false
      || !closedArray(lineage.mutations) || !lineage.mutations.length
      || [lineage.rootArchitectureSha256, lineage.parentArchitectureSha256].some(value => typeof value !== "string" || !/^[0-9a-f]{64}$/.test(value))) {
    throw new Error("Standard descriptor needs its exact existing evolution lineage.");
  }
  const birth = { ...current };
  delete birth.evolutionLineage;
  const root = atShape(birth, shapeValue(lineage.rootShape));
  if (root.sha256 !== lineage.rootArchitectureSha256) throw new Error("Standard lineage does not reconstruct its birth descriptor.");
  let previous = root, geometry = false;
  const history: StandardArchitectureMutation[] = [];
  for (const payload of lineage.mutations) {
    const mutation = lineageMutation(payload), shape = { ...previous.shape };
    history.push(mutation);
    switch (mutation.mutation) {
      case "grow-depth": shape.layers += mutation.addLayers; break;
      case "grow-router": shape.routerNeurons += mutation.addNeurons; break;
      case "grow-regions": shape.routerNeurons += mutation.addRegions * mutation.neuronsPerRegion; break;
      case "resize-width": shape.dModel = mutation.dModel; shape.feedForward = mutation.feedForward ?? shape.feedForward;
        shape.nHeads = mutation.nHeads ?? shape.nHeads; geometry = true; break;
      case "repartition-heads": shape.nHeads = mutation.nHeads; geometry = true; break;
    }
    const step = atShape(root, shape);
    step.evolutionLineage = { format: geometry ? "omni-native-candidate-architecture-lineage" : "omni-compatible-architecture-lineage",
      formatVersion: geometry ? 2 : 1, rootArchitectureSha256: root.sha256, parentArchitectureSha256: previous.sha256,
      rootShape: { ...root.shape }, mutations: [...history], normalizationAndHeadGeometryChanged: geometry, qualityVerified: false };
    step.sha256 = standardNativeArchitectureSha256(step);
    previous = step;
  }
  if (canonical(previous) !== canonical(current)) throw new Error("Standard lineage shape, inventory or original parent chain is invalid.");
  const result = previous.evolutionLineage!;
  return Object.freeze({ ...result, rootShape: Object.freeze(result.rootShape),
    mutations: Object.freeze(result.mutations.map(value => Object.freeze(value))) }) as unknown as StandardEvolutionLineage;
}

export function validateStandardNativeArchitectureDescriptor(value: unknown): StandardNativeArchitectureDescriptor {
  if (!record(value) || !exact(value, Object.hasOwn(value, "evolutionLineage") ? [...descriptorKeys, "evolutionLineage"] : descriptorKeys)
      || value.format !== "omni-main-selected-native-architecture"
      || value.formatVersion !== STANDARD_NATIVE_ARCHITECTURE_VERSION || value.architecture !== "OmniCortex"
      || value.externalPretrainedWeights !== false || typeof value.hardwareTier !== "string"
      || !["micro", "personal", "gpu", "workstation"].includes(value.hardwareTier)
      || value.runtimeProfile !== STANDARD_NATIVE_RUNTIME_PROFILE || value.qualityEvidence !== "unmeasured-native-quality-deferred") {
    throw new Error("Standard descriptor5 requires its exact native16 identity and unmeasured-quality closure.");
  }
  const shape = shapeValue(value.shape);
  if (!record(value.regional) || !exact(value.regional, ["format", "version", "width", "regions", "revisits"])) {
    throw new Error("Standard descriptor lacks its exact original regional geometry.");
  }
  const suppliedRegional = value.regional;
  const { projectionScale: _scale, ...regional } = standardRegionalGeometry(shape.dModel,
    suppliedRegional.regions as number, suppliedRegional.revisits as number);
  if (Object.entries(regional).some(([key, entry]) => suppliedRegional[key] !== entry)) {
    throw new Error("Standard descriptor regional geometry differs from its native owners.");
  }
  const inventory = standardFreshInventory(shape, regional.regions, regional.revisits);
  if (!record(value.inventory) || !exact(value.inventory, Object.keys(inventory))
      || Object.entries(inventory).some(([key, entry]) => (value.inventory as Record<string, unknown>)[key] !== entry)) {
    throw new Error("Standard descriptor inventory differs from its actual native16 owner closure.");
  }
  if (!record(value.sizing) || Object.values(value.sizing).some(entry => entry !== null && typeof entry !== "string"
      && typeof entry !== "boolean" && !(typeof entry === "number" && Number.isSafeInteger(entry)))) {
    throw new Error("Standard descriptor sizing requires flat safe canonical primitives.");
  }
  if (typeof value.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(value.sha256)
      || standardNativeArchitectureSha256(value as unknown as StandardNativeArchitectureDescriptor) !== value.sha256) {
    throw new Error("Standard descriptor hash mismatch.");
  }
  const result = { ...value, shape: Object.freeze(shape), regional: Object.freeze(regional),
    inventory: Object.freeze(inventory), sizing: Object.freeze({ ...value.sizing }) } as unknown as StandardNativeArchitectureDescriptor;
  if (Object.hasOwn(value, "evolutionLineage")) result.evolutionLineage = evolutionLineage(result);
  return Object.freeze(result);
}

export function makeStandardNativeArchitecture(shape: unknown, hardwareTier: StandardHardwareTier,
  sizing: StandardNativeArchitectureDescriptor["sizing"], regions = 2, revisits = 2): StandardNativeArchitectureDescriptor {
  const selected = shapeValue(shape);
  const { projectionScale: _scale, ...regional } = standardRegionalGeometry(selected.dModel, regions, revisits);
  const descriptor: Omit<StandardNativeArchitectureDescriptor, "sha256"> = {
    format: "omni-main-selected-native-architecture", formatVersion: STANDARD_NATIVE_ARCHITECTURE_VERSION,
    architecture: "OmniCortex", externalPretrainedWeights: false, hardwareTier,
    shape: selected, regional, inventory: standardFreshInventory(selected, regions, revisits), sizing,
    qualityEvidence: "unmeasured-native-quality-deferred", runtimeProfile: STANDARD_NATIVE_RUNTIME_PROFILE,
  };
  return validateStandardNativeArchitectureDescriptor({ ...descriptor, sha256: standardNativeArchitectureSha256(descriptor) });
}
