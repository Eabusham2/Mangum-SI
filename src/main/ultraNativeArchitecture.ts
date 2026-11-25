/** Internal descriptor3/preflight only, not public tier or runtime availability.
 * Mirrored by omni_core/ultra_native_architecture.py. No native model is built.
 */
import { createHash } from "node:crypto";
import type { ActionKind } from "../shared/types";
import { nativeCoreInventory, type NativeArchitectureShape } from "./nativeCoreInventory";
import { ultraProjectionInventory, ultraCorticalInventory, ultraRegionalHeadLayout } from "./ultraNativeInventory";

export const ULTRA_NATIVE_ARCHITECTURE_VERSION = 3;
export const ULTRA_NATIVE_RUNTIME_PROFILE = "native-ultra26-overlapping-cortex-v1";
export const ULTRA_NATIVE_ROW_TILE = 32;
export const ULTRA_NATIVE_COLUMN_TILE = 256;
export const ULTRA_NATIVE_BATCH_TILE = 128;
const nativeActionKinds: Record<ActionKind, true> = {
  talk: true, tool: true, imagine: true, agent: true, ponder: true, learn: true, evolve: true, stop: true
};
const shapeKeys = ["dModel", "layers", "feedForward", "nHeads", "vsaDimensions", "routerNeurons", "modalityChannels",
  "imageSize", "audioSamples", "videoFrames", "workingMemoryItems", "workspaceLatents", "vocabSize"] as const;
const descriptorKeys = ["format", "formatVersion", "architecture", "externalPretrainedWeights", "hardwareTier",
  "shape", "inventory", "sizing", "qualityEvidence", "runtimeProfile", "sha256"] as const;

export type UltraNativeSizing = Record<string, string | number | boolean | null>;

function record(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== null && prototype !== Object.prototype) return false;
  return Reflect.ownKeys(value).every((key) => {
    const field = Object.getOwnPropertyDescriptor(value, key);
    return typeof key === "string" && field?.enumerable === true && "value" in field;
  });
}

function exactFields(value: Record<string, unknown>, keys: readonly string[]): boolean {
  return Object.keys(value).length === keys.length && keys.every((key) => Object.prototype.hasOwnProperty.call(value, key));
}

function unicode(value: string): string {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = value.charCodeAt(++index);
      if (!(next >= 0xdc00 && next <= 0xdfff)) throw new Error("Ultra descriptor strings must be valid Unicode.");
    } else if (code >= 0xdc00 && code <= 0xdfff) throw new Error("Ultra descriptor strings must be valid Unicode.");
  }
  return value;
}

// Python sorts Unicode code points; default JS .sort() instead orders UTF-16
// code units and would hash supplementary sizing keys differently.
function unicodeOrder(first: string, second: string): number {
  let left = 0, right = 0;
  while (left < first.length && right < second.length) {
    const a = first.codePointAt(left)!, b = second.codePointAt(right)!;
    if (a !== b) return a - b;
    left += a > 0xffff ? 2 : 1; right += b > 0xffff ? 2 : 1;
  }
  return first.length - second.length;
}

function canonical(value: unknown): string {
  if (value === null || typeof value === "boolean") return JSON.stringify(value);
  if (typeof value === "string") return JSON.stringify(unicode(value));
  if (typeof value === "number" && Number.isSafeInteger(value)) return JSON.stringify(value);
  if (!record(value)) throw new Error("Ultra descriptor values must be closed canonical JSON primitives/objects.");
  const keys = Object.keys(value);
  for (const key of keys) unicode(key);
  return `{${keys.sort(unicodeOrder).map((key) => `${JSON.stringify(key)}:${canonical(value[key])}`).join(",")}}`;
}

export function validateUltraNativeShape(value: unknown): NativeArchitectureShape {
  if (!record(value) || !exactFields(value, [...shapeKeys, "liquidMode"]) || shapeKeys.some((key) =>
    typeof value[key] !== "number" || !Number.isSafeInteger(value[key]) || value[key] < 1)) {
    throw new Error("Ultra native shape must contain only its positive safe integer dimensions.");
  }
  const shape = value as unknown as NativeArchitectureShape;
  if (shape.dModel % shape.nHeads !== 0 || (shape.dModel / shape.nHeads) % 2 !== 0
      || shape.vocabSize !== 261 || shape.vsaDimensions <= 8 || shape.routerNeurons < 2
      || shape.imageSize < 8 || shape.imageSize % 4 !== 0 || shape.audioSamples < 4 || shape.audioSamples % 4 !== 0
      || shape.videoFrames < 2 || !["cfc", "ltc"].includes(shape.liquidMode)
      || shape.workspaceLatents !== Math.max(8, Math.floor(shape.workingMemoryItems / 4))) {
    throw new Error("Ultra native shape violates the existing constructor contract.");
  }
  return { ...shape };
}

/** Every fresh constructor owner, including the36 cortical and14 regional heads. */
export function ultraFreshInventory(value: unknown) {
  const shape = validateUltraNativeShape(value);
  const base = ultraProjectionInventory(shape), cortical = ultraCorticalInventory(shape);
  type Layout = { inputFeatures: number; outputFeatures: number; biasColumns: number; repeat: number };
  const layouts: Layout[] = [];
  nativeCoreInventory(shape, "block-sparse-v1", 2, (layout) => layouts.push(layout));
  layouts.push({ inputFeatures: shape.dModel, outputFeatures: shape.dModel, biasColumns: 0, repeat: cortical.projectionOwners });
  const heads = ultraRegionalHeadLayout(shape.dModel, shape.modalityChannels, Object.keys(nativeActionKinds).length);
  layouts.push(...heads);
  const counts = { projectionOwners: 0, logicalParameters: 0, packedSignBytes: 0, packedStrengthBytes: 0,
    packedResistanceBytes: 0, creditRemainderBytes: 0, rowStabilityBytes: 0, maximumPackedOwnerBytes: 0,
    minimumPackedTileBytes: 0, minimumPackedTileScratchBytes: 0 };
  for (const layout of layouts) {
    const { inputFeatures: width, outputFeatures: rows, biasColumns: bias, repeat } = layout;
    if (![width, rows, bias, repeat].every((number) => Number.isSafeInteger(number) && number >= 0)) {
      throw new Error("Ultra fresh projection geometry is invalid.");
    }
    const parameters = rows * width + bias;
    let packed = 0;
    for (const [field, bits] of [["packedSignBytes", 2], ["packedStrengthBytes", 5], ["packedResistanceBytes", 4]] as const) {
      const encoded = rows * Math.ceil(bits * width / 8) + Math.ceil(bits * bias / 8);
      counts[field] += repeat * encoded;
      packed += encoded;
    }
    const tileRows = Math.min(ULTRA_NATIVE_ROW_TILE, rows), tileColumns = Math.min(ULTRA_NATIVE_COLUMN_TILE, width);
    let tile = tileRows * [2, 5, 4].reduce((sum, bits) => sum + Math.ceil(tileColumns * bits / 8), 0);
    if (bias) tile = Math.max(tile, [2, 5, 4].reduce((sum, bits) => sum + Math.ceil(Math.min(bias, ULTRA_NATIVE_COLUMN_TILE) * bits / 8), 0));
    const scratch = 32768 + tileRows * tileColumns * 16 + ULTRA_NATIVE_BATCH_TILE * (tileRows + tileColumns) * 128
      + 8192 + tileRows * tileColumns * 96;
    counts.projectionOwners += repeat;
    counts.logicalParameters += repeat * parameters;
    counts.creditRemainderBytes += repeat * parameters * 2;
    counts.rowStabilityBytes += repeat * (rows + Number(bias > 0));
    counts.maximumPackedOwnerBytes = Math.max(counts.maximumPackedOwnerBytes, packed);
    counts.minimumPackedTileBytes = Math.max(counts.minimumPackedTileBytes, tile);
    counts.minimumPackedTileScratchBytes = Math.max(counts.minimumPackedTileScratchBytes, scratch);
  }
  if (counts.projectionOwners !== base.projectionOwners + cortical.projectionOwners + heads.length) {
    throw new Error("Ultra fresh owner closure lost a native constructor.");
  }
  const packedConnectionBytes = counts.packedSignBytes + counts.packedStrengthBytes + counts.packedResistanceBytes;
  const result = { ...counts, learnedCellControlCount: cortical.learnedCellControlCount,
    learnedCellControlBytes: cortical.learnedCellControlBytes, corticalCreditRemainderBytes: cortical.creditRemainderBytes,
    corticalControlHeaderBytes: cortical.controlHeaderBytes, minimumCorticalCursorBytes: cortical.minimumFloat32CursorPayloadBytes,
    corticalReadoutBytesPerToken: cortical.retainedReadoutBytesPerToken, regionalHeadOwners: heads.length,
    freshRouterContacts: 0, freshMemoryRows: 0, freshRouterActivityBytes: 16 * shape.routerNeurons + 32,
    ownerMetadataReserveBytes: 131072 + (counts.projectionOwners + 3) * 16384,
    packedConnectionBytes, packedLearnedStateBytes: packedConnectionBytes + cortical.learnedCellControlBytes };
  if (Object.values(result).some((number) => !Number.isSafeInteger(number) || number < 0)) {
    throw new Error("Ultra fresh inventory exceeds exact safe integer arithmetic.");
  }
  return result;
}

export type UltraFreshInventory = ReturnType<typeof ultraFreshInventory>;
export interface UltraNativeArchitectureDescriptor {
  format: "omni-main-selected-native-architecture";
  formatVersion: 3;
  architecture: "OmniCortex";
  externalPretrainedWeights: false;
  hardwareTier: "ultra-workstation";
  shape: NativeArchitectureShape;
  inventory: UltraFreshInventory;
  sizing: UltraNativeSizing;
  qualityEvidence: "unmeasured-native-quality-deferred";
  runtimeProfile: typeof ULTRA_NATIVE_RUNTIME_PROFILE;
  sha256: string;
}

function sizing(value: unknown): UltraNativeSizing {
  if (!record(value) || Object.entries(value).some(([key, entry]) => {
    unicode(key);
    if (typeof entry === "string") { unicode(entry); return false; }
    return entry !== null && typeof entry !== "boolean" && !(typeof entry === "number" && Number.isSafeInteger(entry));
  })) throw new Error("Ultra sizing must contain flat canonical safe primitives.");
  return Object.fromEntries(Object.entries(value)) as UltraNativeSizing;
}

export function ultraNativeArchitectureSha256(value: Omit<UltraNativeArchitectureDescriptor, "sha256"> | UltraNativeArchitectureDescriptor): string {
  if (!record(value)) throw new Error("Ultra architecture hash requires a closed object.");
  const payload = { ...value } as Record<string, unknown>;
  delete payload.sha256;
  return createHash("sha256").update(canonical(payload), "utf8").digest("hex");
}

export function validateUltraNativeArchitectureDescriptor(value: unknown): UltraNativeArchitectureDescriptor {
  if (!record(value) || !exactFields(value, descriptorKeys) || value.format !== "omni-main-selected-native-architecture"
      || value.formatVersion !== ULTRA_NATIVE_ARCHITECTURE_VERSION || value.architecture !== "OmniCortex"
      || value.hardwareTier !== "ultra-workstation" || value.externalPretrainedWeights !== false
      || value.runtimeProfile !== ULTRA_NATIVE_RUNTIME_PROFILE || value.qualityEvidence !== "unmeasured-native-quality-deferred") {
    throw new Error("Ultra descriptor3 requires its exact architecture/profile/unmeasured-quality closure.");
  }
  const shape = validateUltraNativeShape(value.shape), inventory = ultraFreshInventory(shape);
  const suppliedInventory = value.inventory;
  if (!record(suppliedInventory) || !exactFields(suppliedInventory, Object.keys(inventory))
      || Object.entries(inventory).some(([key, number]) => suppliedInventory[key] !== number)) {
    throw new Error("Ultra fresh native inventory does not match its actual shape/layout.");
  }
  const selectedSizing = sizing(value.sizing);
  if (typeof value.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(value.sha256)
      || ultraNativeArchitectureSha256(value as unknown as UltraNativeArchitectureDescriptor) !== value.sha256) {
    throw new Error("Ultra native descriptor hash mismatch.");
  }
  return Object.freeze({ format: "omni-main-selected-native-architecture", formatVersion: 3,
    architecture: "OmniCortex", externalPretrainedWeights: false, hardwareTier: "ultra-workstation",
    shape: Object.freeze(shape), inventory: Object.freeze(inventory), sizing: Object.freeze(selectedSizing),
    qualityEvidence: "unmeasured-native-quality-deferred", runtimeProfile: ULTRA_NATIVE_RUNTIME_PROFILE, sha256: value.sha256 });
}

export function makeUltraNativeArchitecture(shape: unknown, selectedSizing: unknown): UltraNativeArchitectureDescriptor {
  const selected = validateUltraNativeShape(shape);
  const descriptor: Omit<UltraNativeArchitectureDescriptor, "sha256"> = {
    format: "omni-main-selected-native-architecture", formatVersion: 3, architecture: "OmniCortex",
    externalPretrainedWeights: false, hardwareTier: "ultra-workstation", shape: selected,
    inventory: ultraFreshInventory(selected), sizing: sizing(selectedSizing),
    qualityEvidence: "unmeasured-native-quality-deferred", runtimeProfile: ULTRA_NATIVE_RUNTIME_PROFILE
  };
  return validateUltraNativeArchitectureDescriptor({ ...descriptor, sha256: ultraNativeArchitectureSha256(descriptor) });
}
