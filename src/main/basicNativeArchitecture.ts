import { createHash } from "node:crypto";
import type { StandardHardwareTier } from "../shared/types";
import { initialLearningDevelopment, type InitialLearningMaterialsSummary } from "./initialLearningDevelopment";

/** Exact Basic learned-payload arithmetic, mirrored from the actual
 * BasicTernarySpec/BasicOwnerLayout. This is not an executable model, accepted
 * six-root inventory, device-fit result or public readiness certificate.
 */
export const BASIC_TERNARY_FORMAT = "omni-basic-radix3-g128-f16";
export const BASIC_TERNARY_VERSION = 1;
export const BASIC_GROUP_TRITS = 128;
export const BASIC_FULL_GROUP_BITS = 203;
export const BASIC_SCALE_BYTES = 2;
export const BASIC_FRESH_HARDWARE_TIER = "personal" as const;
export const BASIC_MATERIAL_BIRTH_POLICY = "basic-initial-material-seed-rcc-admission-v1";

const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);
const groupBits: readonly number[] = (() => {
  const result = [0]; let power = 1n;
  for (let count = 1; count <= BASIC_GROUP_TRITS; count++) {
    power *= 3n; result.push((power - 1n).toString(2).length);
  }
  return Object.freeze(result);
})();

function integer(value: number, label: string, minimum = 0): bigint {
  if (!Number.isSafeInteger(value) || value < minimum) throw new Error(`Basic ${label} must be an exact safe integer.`);
  return BigInt(value);
}
function safe(value: bigint, label: string): number {
  if (value < 0n || value > MAX_SAFE) throw new Error(`Basic ${label} exceeds exact safe arithmetic.`);
  return Number(value);
}

export interface BasicTernaryStreamLayout {
  readonly count: number;
  readonly groups: number;
  readonly codeBits: number;
  readonly codeBytes: number;
  readonly scaleBytes: number;
  readonly payloadBytes: number;
}

/** Flat C-order ternary groups are bit-contiguous, not individually rounded
 * to bytes. Empty streams are DATA only; owner dimensions remain positive.
 */
export function basicTernaryStreamLayout(count: number): Readonly<BasicTernaryStreamLayout> {
  const logical = integer(count, "trit count"), full = logical / 128n, tail = Number(logical % 128n);
  const groups = full + (tail ? 1n : 0n), bits = full * 203n + BigInt(groupBits[tail]!);
  const codes = (bits + 7n) / 8n, scales = groups * 2n;
  return Object.freeze({ count, groups: safe(groups, "group count"), codeBits: safe(bits, "code bit count"),
    codeBytes: safe(codes, "code byte count"), scaleBytes: safe(scales, "scale byte count"),
    payloadBytes: safe(codes + scales, "learned payload") });
}

export interface BasicPackedOwnerPayload {
  readonly rows: number;
  readonly columns: number;
  readonly bias: boolean;
  readonly logicalParameters: number;
  readonly weights: Readonly<BasicTernaryStreamLayout>;
  readonly biasStream: Readonly<BasicTernaryStreamLayout> | null;
  readonly payloadBytes: number;
}

/** Weight and bias streams have separate group/scales/padding. No per-contact
 * strength, resistance, eligibility or floating learned master is implied.
 */
export function basicPackedOwnerPayload(rows: number, columns: number, bias = false): Readonly<BasicPackedOwnerPayload> {
  const rowCount = integer(rows, "rows", 1), columnCount = integer(columns, "columns", 1);
  if (typeof bias !== "boolean") throw new Error("Basic bias presence must be an exact boolean.");
  const weightCount = safe(rowCount * columnCount, "shape product");
  const weights = basicTernaryStreamLayout(weightCount), biasStream = bias ? basicTernaryStreamLayout(rows) : null;
  return Object.freeze({ rows, columns, bias, logicalParameters: safe(BigInt(weightCount) + (bias ? rowCount : 0n), "logical parameter count"),
    weights, biasStream, payloadBytes: safe(BigInt(weights.payloadBytes) + BigInt(biasStream?.payloadBytes ?? 0), "owner payload") });
}

export interface BasicOwnerDeclarationData {
  readonly qualifiedName: string;
  readonly rows: number;
  readonly columns: number;
  readonly bias: boolean;
}

export interface BasicPackedPayloadInventory {
  readonly owners: number;
  readonly logicalParameters: number;
  readonly weightParameters: number;
  readonly biasParameters: number;
  readonly codeBytes: number;
  readonly scaleBytes: number;
  readonly payloadBytes: number;
  readonly maximumOwnerPayloadBytes: number;
}

/** Recompute the supplied actual owner's payloads independently. The caller
 * must ALSO match this ordered list to the fixed six-root constructor recipe;
 * arbitrary complete-looking lists never prove whole-brain coverage or fit.
 */
export function basicPackedPayloadInventory(declarations: readonly BasicOwnerDeclarationData[]): Readonly<BasicPackedPayloadInventory> {
  if (!Array.isArray(declarations)) throw new Error("Basic payload inventory needs an ordered owner declaration array.");
  const names = new Set<string>();
  let logical = 0n, weights = 0n, biases = 0n, codes = 0n, scales = 0n, payload = 0n, maximum = 0n;
  for (const declaration of declarations) {
    if (!declaration || typeof declaration !== "object" || Array.isArray(declaration) ||
        ![Object.prototype, null].includes(Object.getPrototypeOf(declaration)) ||
        Reflect.ownKeys(declaration).length !== 4 ||
        ["qualifiedName", "rows", "columns", "bias"].some(key => {
          const field = Object.getOwnPropertyDescriptor(declaration, key);
          return !field?.enumerable || !("value" in field);
        })) throw new Error("Basic owner declaration must be closed plain DATA without getters.");
    const { qualifiedName, rows, columns, bias } = declaration;
    if (typeof qualifiedName !== "string" || !/^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$/.test(qualifiedName) || names.has(qualifiedName))
      throw new Error("Basic owner declarations cannot alias or escape their qualified neural names.");
    names.add(qualifiedName);
    const owner = basicPackedOwnerPayload(rows, columns, bias);
    logical += BigInt(owner.logicalParameters); weights += BigInt(owner.weights.count); biases += BigInt(owner.biasStream?.count ?? 0);
    codes += BigInt(owner.weights.codeBytes) + BigInt(owner.biasStream?.codeBytes ?? 0);
    scales += BigInt(owner.weights.scaleBytes) + BigInt(owner.biasStream?.scaleBytes ?? 0);
    payload += BigInt(owner.payloadBytes); maximum = BigInt(owner.payloadBytes) > maximum ? BigInt(owner.payloadBytes) : maximum;
    // Refuse overflow at the current owner, not after traversing an enormous
    // caller list or silently rounding a storage commitment.
    for (const [label, value] of [["logical parameters", logical], ["weight parameters", weights], ["bias parameters", biases],
      ["code bytes", codes], ["scale bytes", scales], ["payload bytes", payload]] as const) safe(value, label);
  }
  return Object.freeze({ owners: declarations.length, logicalParameters: safe(logical, "logical parameters"),
    weightParameters: safe(weights, "weight parameters"), biasParameters: safe(biases, "bias parameters"),
    codeBytes: safe(codes, "code bytes"), scaleBytes: safe(scales, "scale bytes"), payloadBytes: safe(payload, "payload bytes"),
    maximumOwnerPayloadBytes: safe(maximum, "maximum owner payload") });
}

export const BASIC_NATIVE_RUNTIME_PROFILE = "native-basic-radix3-g128-f16-v1";
export const BASIC_ROOT_NAMES = ["decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"] as const;
export interface BasicBrainShape {
  dModel: number; layers: number; feedForward: number; nHeads: number; vsaDimensions: number;
  routerNeurons: number; modalityChannels: number; imageSize: number; audioSamples: number;
  videoFrames: number; workingMemoryItems: number; workspaceLatents: number; vocabSize: number;
  maxSequenceLength: number; liquidSteps: number; liquidMode: "cfc" | "ltc";
}
const shapeKeys = ["dModel", "layers", "feedForward", "nHeads", "vsaDimensions", "routerNeurons", "modalityChannels",
  "imageSize", "audioSamples", "videoFrames", "workingMemoryItems", "workspaceLatents", "vocabSize",
  "maxSequenceLength", "liquidSteps", "liquidMode"] as const;

function plain(value: unknown): value is Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)
      || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) return false;
  return Reflect.ownKeys(value).every(key => {
    const field = Object.getOwnPropertyDescriptor(value, key);
    return typeof key === "string" && field?.enumerable === true && "value" in field;
  });
}
export function validateBasicBrainShape(value: unknown): BasicBrainShape {
  if (!plain(value) || Object.keys(value).length !== shapeKeys.length || shapeKeys.some(key => !Object.hasOwn(value, key)))
    throw new Error("Basic shape needs the exact constructor fields.");
  for (const key of shapeKeys) if (key !== "liquidMode") integer(value[key] as number, key, 1);
  const shape = value as unknown as BasicBrainShape;
  if (shape.dModel % shape.nHeads || (shape.dModel / shape.nHeads) % 2 || shape.imageSize < 8
      || shape.imageSize % 4 || shape.audioSamples % 4 || shape.audioSamples < 4 || shape.videoFrames < 2
      || shape.vocabSize !== 261 || shape.vsaDimensions <= 8 || shape.routerNeurons < 2 || shape.maxSequenceLength < 8
      || shape.workspaceLatents !== Math.max(8, Math.floor(shape.workingMemoryItems / 4))
      || !["cfc", "ltc"].includes(shape.liquidMode)) throw new Error("Basic shape differs from the native constructor geometry.");
  return { ...shape };
}

/** IEEE binary16, round-to-nearest/ties-even directly from the binary64
 * value. Going through Float32 first would introduce double rounding.
 */
export function positiveHalfBits(value: number): number {
  if (!Number.isFinite(value) || value <= 0) throw new Error("Basic shared scale must be finite and positive.");
  const even = (number: number): number => {
    const floor = Math.floor(number), fraction = number - floor;
    return floor + (fraction > .5 || fraction === .5 && floor % 2 ? 1 : 0);
  };
  const binary = new DataView(new ArrayBuffer(8)); binary.setFloat64(0, value);
  let exponent = ((binary.getUint32(0) >>> 20) & 0x7ff) - 1023;
  let bits: number;
  if (exponent < -14) bits = even(value / 2 ** -24);
  else {
    let significand = even(value / 2 ** (exponent - 10));
    if (significand === 2048) { significand = 1024; exponent++; }
    bits = (exponent + 15) * 1024 + significand - 1024;
  }
  if (bits <= 0 || bits >= 0x7c00) throw new Error("Basic shared scale is not positive finite binary16.");
  return bits;
}

type InitialTrit = -1 | 0 | 1 | null;
interface BasicPlanOwner extends BasicOwnerDeclarationData {
  scaleBits: number; weightInitialLevel: InitialTrit; biasInitialLevel: InitialTrit;
  weights: Readonly<BasicTernaryStreamLayout>; biasStream: Readonly<BasicTernaryStreamLayout> | null;
}
interface BasicPlanBuffer { qualifiedName: string; dtype: "U8" | "F32" | "I64"; shape: number[]; persistent: boolean; bytes: number }

/** Independent Main mirror of build_basic_brain_plan/_record, not a caller
 * supplied inventory. Deriving this DATA neither constructs a neural model
 * nor grants readiness. Dynamic memory, working activity, artifacts and
 * inference/training working sets need their separate actual admissions.
 */
export function basicFreshConstructorPlan(value: unknown, seed = 7) {
  const shape = validateBasicBrainShape(value), d = shape.dModel, channels = shape.modalityChannels;
  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("Basic seed must be an exact nonnegative safe integer.");
  const product = (...items: number[]) => safe(items.reduce((result, item) => result * integer(item, "shape factor"), 1n), "shape product");
  const sum = (...items: number[]) => safe(items.reduce((result, item) => result + integer(item, "shape term"), 0n), "shape sum");
  // Check the descriptor's compact record allocation before its layer loop.
  // This is arithmetic validation, not a claim that host RAM is available.
  safe(112n + 6n * BigInt(shape.layers), "constructor owner count");
  const owners: BasicPlanOwner[] = [], views: { modulePath: string; kind: string }[] = [], buffers: BasicPlanBuffer[] = [];
  const owner = (qualifiedName: string, rows: number, columns: number, bias: boolean, scale: number,
    weightInitialLevel: InitialTrit = null, biasInitialLevel: InitialTrit = null) => {
    const payload = basicPackedOwnerPayload(rows, columns, bias);
    owners.push({ qualifiedName, rows, columns, bias, scaleBits: positiveHalfBits(scale), weightInitialLevel, biasInitialLevel,
      weights: payload.weights, biasStream: payload.biasStream });
  };
  const view = (modulePath: string, kind: string) => { views.push({ modulePath, kind }); };
  const linear = (path: string, incoming: number, outgoing: number, bias = false) => {
    owner(path, outgoing, incoming, bias, Math.sqrt(3 / sum(incoming, outgoing)), null, bias ? 0 : null); view(path, "linear");
  };
  const table = (path: string, entries: number, width: number, scale = .025, column = false) => {
    owner(path + (column ? ".projection" : ".owner"), column ? width : entries, column ? entries : width, false, scale);
    view(path, column ? "column-codebook" : "embedding");
  };
  const gain = (path: string, scalar = false) => {
    owner(path + (scalar ? ".levels.owner" : ".scale_delta.owner"), 1, scalar ? 16 : d, false, scalar ? .025 : .125, 0);
    view(path, scalar ? "scalar" : "rms");
  };
  const buffer = (qualifiedName: string, dtype: BasicPlanBuffer["dtype"], dimensions: number[], persistent = true) => {
    buffers.push({ qualifiedName, dtype, shape: dimensions, persistent, bytes: product(...dimensions, { U8: 1, F32: 4, I64: 8 }[dtype]) });
  };
  const conv = (path: string, incoming: number, outgoing: number, kernelVolume: number, transpose = false) => {
    const rows = transpose ? product(outgoing, kernelVolume) : outgoing;
    const columns = transpose ? incoming : product(incoming, kernelVolume);
    const scale = Math.sqrt(3 / sum(rows, columns));
    owner(path + ".owner", rows, columns, false, scale);
    owner(path + ".bias_values.owner", 1, outgoing, false, scale, 0);
    view(path, "convolution");
  };
  const latent = (path: string, tokens: number) => {
    table(path + ".positions", tokens, channels, .02, true);
    linear(path + ".condition", d, channels, true);
    linear(path + ".diffusion_time.0", 1, channels, true); linear(path + ".diffusion_time.2", channels, channels, true);
    for (let index = 0; index < 2; index++) {
      const block = path + ".blocks." + index;
      linear(block + ".qkv", channels, product(3, channels), true);
      linear(block + ".attention_output", channels, channels, true);
      linear(block + ".feed_forward.0", channels, product(3, channels), true);
      linear(block + ".feed_forward.2", product(3, channels), channels, true);
    }
    linear(path + ".output", channels, channels, true);
  };
  const side = shape.imageSize / 4, audio = shape.audioSamples / 4, frames = shape.videoFrames;
  table("decoder.embedding", shape.vocabSize, d); table("decoder.global_workspace.latent_table", shape.workspaceLatents, d);
  for (const name of ["query", "key", "value", "update", "broadcast"]) linear("decoder.global_workspace." + name, d, d);
  gain("decoder.global_workspace.norm"); gain("decoder.workspace_strength", true);
  linear("decoder.memory_projection", d, d); gain("decoder.memory_strength", true);
  for (let index = 0; index < shape.layers; index++) {
    const path = "decoder.blocks." + index;
    gain(path + ".attention_norm"); linear(path + ".attention.qkv", d, product(3, d)); linear(path + ".attention.output", d, d);
    const halfHead = d / shape.nHeads / 2;
    buffer(path + ".attention.rotary.inverse_frequency", "F32", [halfHead], false);
    for (const name of ["cos", "sin"]) buffer(path + ".attention.rotary." + name, "F32", [0, halfHead], false);
    gain(path + ".feed_forward_norm"); linear(path + ".feed_forward.up", d, product(2, shape.feedForward));
    linear(path + ".feed_forward.down", shape.feedForward, d);
  }
  gain("decoder.final_norm"); linear("decoder.language_head", d, shape.vocabSize);
  for (const name of ["action_policy", "internal_action_policy"]) {
    gain("decoder." + name + ".norm"); linear("decoder." + name + ".hidden", d, product(4, d), true);
    linear("decoder." + name + ".projection", product(4, d), 8, true);
  }
  linear("decoder.tool_route_head.query", 1024, 96, true); linear("decoder.tool_route_head.internal_query", d, 96, true);
  linear("decoder.tool_route_head.candidate", 1024, 96);
  buffer("decoder.tool_route_head.route_keys", "U8", [0, 32]); buffer("decoder.tool_route_head.route_features", "F32", [0, 1024]);
  for (const name of ["training_steps", "internal_training_steps", "experience_updates"]) buffer("decoder.tool_route_head." + name, "I64", []);
  buffer("decoder.tool_route_head.experience_event_keys", "U8", [0, 32]); buffer("decoder.tool_route_head.null_features", "F32", [1024]);
  linear("decoder.action_argument_head.condition", sum(d, 1024), d, true); table("decoder.action_argument_head.token_embedding", 258, d);
  linear("decoder.action_argument_head.transition", product(2, d), d, true); linear("decoder.action_argument_head.output", d, 257, true);
  for (const name of ["training_steps", "grounded_steps"]) buffer("decoder.action_argument_head." + name, "I64", []);
  buffer("decoder.action_argument_head.route_keys", "U8", [0, 32]); buffer("decoder.action_argument_head.grounded_route_updates", "I64", [0]);
  linear("memory_bridge", shape.vsaDimensions, d, true);
  linear("idea_adapter.0", d, product(2, d), true); linear("idea_adapter.2", product(2, d), d, true);
  const routerScale = Math.sqrt(3 / sum(d, shape.routerNeurons));
  owner("router.input_projection", shape.routerNeurons, d, true, routerScale, null, 0);
  owner("router.output_projection", d, shape.routerNeurons, true, routerScale, null, 0); view("router", "router");
  for (const name of ["population.membrane", "population.spike_count", "synapses.pre_trace", "synapses.post_trace"])
    buffer("router." + name, "F32", [shape.routerNeurons]);
  for (const name of ["synapses.plasticity_events", "synapses.decay_cycles", "active_prefix_neurons"]) buffer("router." + name, "I64", []);
  buffer("router.region_ends", "I64", [1]);
  const liquidScale = Math.sqrt(3 / product(3, d));
  for (const name of shape.liquidMode === "cfc" ? ["candidate", "gate", "time_constant"] : ["conductance", "reversal"])
    owner("liquid.cell." + name, d, product(2, d), true, liquidScale, null, 0);
  if (shape.liquidMode === "ltc") {
    owner("liquid.cell.input_drive", d, d, true, Math.sqrt(3 / product(2, d)), null, 0);
    owner("liquid.cell.leak_logit", d, 1, false, .25, -1); owner("liquid.cell.capacitance_logit", d, 1, false, .25, 0);
  }
  view("liquid.cell", shape.liquidMode); linear("liquid.controls", d, 4, true);
  conv("modalities.vision.features.0", 3, channels, 9); conv("modalities.vision.features.2", channels, product(2, channels), 9);
  linear("modalities.vision.projection", product(2, channels), d, true);
  conv("modalities.image.encoder.0", 3, channels, 16); conv("modalities.image.encoder.2", channels, channels, 16);
  table("modalities.image.quantizer.codebook", 32, channels, .08, true);
  conv("modalities.image.decoder.0", channels, channels, 16, true); conv("modalities.image.decoder.2", channels, 3, 16, true);
  linear("modalities.image.idea_projection", d, channels, true); linear("modalities.image.encoder_projection", channels, d, true);
  latent("modalities.image.denoiser", product(side, side));
  conv("modalities.audio.encoder.0", 1, channels, 4); conv("modalities.audio.encoder.2", channels, channels, 4);
  table("modalities.audio.quantizer_a.codebook", 32, channels, .08, true); table("modalities.audio.quantizer_b.codebook", 16, channels, .08, true);
  conv("modalities.audio.decoder.0", channels, channels, 4, true); conv("modalities.audio.decoder.2", channels, 1, 4, true);
  linear("modalities.audio.idea_projection", d, product(channels, audio), true); linear("modalities.audio.encoder_projection", channels, d, true);
  latent("modalities.audio.token_generator", audio);
  linear("modalities.video.idea_projection", d, product(channels, frames, side, side), true);
  for (const index of [0, 2]) conv("modalities.video.temporal." + index, channels, channels, 3);
  for (const index of [0, 2]) conv("modalities.video.spatial." + index, channels, channels, 9);
  linear("modalities.video.liquid_gate.proposal", product(2, channels), channels, true);
  linear("modalities.video.liquid_gate.time_constant", product(2, channels), channels, true);
  conv("modalities.video.decoder.0", channels, channels, 16, true); conv("modalities.video.decoder.2", channels, 3, 16, true);
  conv("modalities.video.encoder.0", 3, channels, 16); conv("modalities.video.encoder.2", channels, channels, 16);
  linear("modalities.video.encoder_projection", channels, d, true); linear("modalities.imagination_selector", d, 3, true);
  const inventory = basicPackedPayloadInventory(owners.map(({ qualifiedName, rows, columns, bias }) => ({ qualifiedName, rows, columns, bias })));
  const nonweightBytes = sum(...buffers.map(item => item.bytes));
  const namespaceUnits = sum(1, ...owners.map(item => item.qualifiedName.split(".").length));
  return { format: "omni-basic-six-root-constructor-plan", version: 1, runtimeProfile: BASIC_NATIVE_RUNTIME_PROFILE,
    roots: [...BASIC_ROOT_NAMES], shape, owners, views, nonweightBuffers: buffers,
    counts: { packedOwners: inventory.owners, logicalParameters: inventory.logicalParameters, packedCodeBytes: inventory.codeBytes,
      sharedScaleBytes: inventory.scaleBytes, packedLearnedPayloadBytes: inventory.payloadBytes, maximumOwnerPayloadBytes: inventory.maximumOwnerPayloadBytes,
      rootNonweightTensorBytes: nonweightBytes, externalLiquidStateBytes: product(4, d), freshRouterBlocks: 0 },
    scratch: { ownerReadWindowBytes: 65536, ownerControlReservationBytes: 65536, ownerWindowControlReservationTotalBytes: product(owners.length, 131072),
      domainBaseControlReservationBytes: sum(6 * 65536, product(owners.length, 16384), product(namespaceUnits, 2048)),
      nonweightConstructorReservationBytes: sum(65536, product(2, nonweightBytes), product(4096, views.length)),
      nonModuleMemoryControlReservationBytes: 16384, birthCodecChunkBytes: 65536, matrixNativeScratchBytes: 160,
      tableNativeScratchBytes: 2208, gainNativeScratchBytes: 160, convolutionNativeScratchBytes: 160,
      convolutionGeometryBytes: 200, maximumDerivativeTileBytes: 512, workingActivityAndArtifactMappingsIncluded: false },
    nonModuleLearnedMemory: { format: "omni-basic-substrate", version: 1, encoding: BASIC_TERNARY_FORMAT,
      groupTrits: 128, scaleType: "F16", dimensions: shape.vsaDimensions, seed, neuronVectorRows: 0, assemblyAliases: 0, synapseCount: 0,
      logicalVectorParameters: 0, logicalSynapseParameters: 0, learnedPayloadBytes: 0, topologyBytes: 0, vectorTileRows: 64, edgeTileTrits: 128, owners: [] } };
}

export type BasicFreshConstructorPlan = ReturnType<typeof basicFreshConstructorPlan>;
export interface BasicNativeArchitectureDescriptor {
  format: "omni-main-selected-native-architecture"; formatVersion: 6; architecture: "OmniCortex";
  externalPretrainedWeights: false; hardwareTier: StandardHardwareTier; architectureChoice: "basic";
  shape: BasicBrainShape; constructorPlan: BasicFreshConstructorPlan;
  sizing: Record<string, string | number | boolean | null>;
  qualityEvidence: "unmeasured-native-quality-deferred"; runtimeProfile: typeof BASIC_NATIVE_RUNTIME_PROFILE; sha256: string;
}
const descriptorKeys = ["format", "formatVersion", "architecture", "externalPretrainedWeights", "hardwareTier", "architectureChoice",
  "shape", "constructorPlan", "sizing", "qualityEvidence", "runtimeProfile", "sha256"] as const;

export function canonicalBasicData(value: unknown): string {
  if (value === null || typeof value === "boolean") return JSON.stringify(value);
  if (typeof value === "number" && Number.isSafeInteger(value)) return JSON.stringify(value);
  if (typeof value === "string") {
    // Match Python's UTF-8 canonical JSON; lone surrogates have no UTF-8 identity.
    for (let index = 0; index < value.length; index++) {
      const code = value.charCodeAt(index);
      if (code >= 0xd800 && code <= 0xdbff) {
        const next = value.charCodeAt(++index);
        if (!(next >= 0xdc00 && next <= 0xdfff)) throw new Error("Basic descriptor has invalid Unicode.");
      } else if (code >= 0xdc00 && code <= 0xdfff) throw new Error("Basic descriptor has invalid Unicode.");
    }
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    if (Object.getPrototypeOf(value) !== Array.prototype || Object.keys(value).length !== value.length
        || Reflect.ownKeys(value).length !== value.length + 1) throw new Error("Basic descriptor needs dense plain arrays.");
    const items: string[] = [];
    for (let index = 0; index < value.length; index++) {
      const field = Object.getOwnPropertyDescriptor(value, String(index));
      if (!field?.enumerable || !("value" in field)) throw new Error("Basic descriptor array has an accessor or hole.");
      items.push(canonicalBasicData(field.value));
    }
    return "[" + items.join(",") + "]";
  }
  if (!plain(value)) throw new Error("Basic descriptor requires closed, safe JSON data.");
  const keys = Object.keys(value).sort((a, b) => {
    const left = Array.from(a, char => char.codePointAt(0)!), right = Array.from(b, char => char.codePointAt(0)!);
    for (let index = 0; index < Math.min(left.length, right.length); index++) if (left[index] !== right[index]) return left[index]! - right[index]!;
    return left.length - right.length;
  });
  return "{" + keys.map(key => canonicalBasicData(key) + ":" + canonicalBasicData(value[key])).join(",") + "}";
}

export function basicNativeArchitectureSha256(value: Omit<BasicNativeArchitectureDescriptor, "sha256"> | BasicNativeArchitectureDescriptor): string {
  if (!plain(value)) throw new Error("Basic architecture hashing requires plain descriptor data.");
  const payload: Record<string, unknown> = { ...value }; delete payload.sha256;
  return createHash("sha256").update(canonicalBasicData(payload), "utf8").digest("hex");
}

/** Old Basic saves have no material provenance and keep their own shape. */
export function basicMaterialBirthInput(shape: BasicBrainShape, hardwareTier: unknown,
  sizing: Readonly<Record<string, unknown>>): InitialLearningMaterialsSummary | undefined {
  if (sizing.policy !== BASIC_MATERIAL_BIRTH_POLICY && sizing.selectionMode !== "initial-learning-developmental-seed" &&
      sizing.initialLearningSeedPolicy === undefined) return undefined;
  const { initialLearningBakedBytes: bakedBytes, initialLearningSelectedBytes: selectedBytes,
    initialLearningInventoryCompleteness: completeness } = sizing;
  if (sizing.policy !== BASIC_MATERIAL_BIRTH_POLICY || sizing.selectionMode !== "initial-learning-developmental-seed" ||
      hardwareTier !== BASIC_FRESH_HARDWARE_TIER || typeof bakedBytes !== "number" || !Number.isSafeInteger(bakedBytes) || bakedBytes < 0 ||
      typeof selectedBytes !== "number" || !Number.isSafeInteger(selectedBytes) || selectedBytes < 0 ||
      (completeness !== "complete" && completeness !== "estimated"))
    throw new Error("Basic material birth proof has invalid source or policy.");
  const input = { bakedBytes, selectedBytes, completeness } satisfies InitialLearningMaterialsSummary;
  const expected = initialLearningDevelopment(input);
  if (Object.entries(expected.provenance).some(([key, value]) => sizing[key] !== value) ||
      Object.entries(expected.shape).some(([key, value]) => shape[key as keyof BasicBrainShape] !== value))
    throw new Error("Basic material birth proof does not match the selected geometry.");
  return input;
}

/** Descriptor identity and exact sizing DATA validation only. This function
 * must not be used to turn on a public runtime or to authorize restoration.
 */
export function validateBasicNativeArchitectureDescriptor(value: unknown): BasicNativeArchitectureDescriptor {
  if (!plain(value) || Object.keys(value).length !== descriptorKeys.length || descriptorKeys.some(key => !Object.hasOwn(value, key))
      || value.format !== "omni-main-selected-native-architecture" || value.formatVersion !== 6 || value.architecture !== "OmniCortex"
      || value.externalPretrainedWeights !== false || value.architectureChoice !== "basic"
      || !["micro", "personal", "gpu", "workstation"].includes(value.hardwareTier as string)
      || value.runtimeProfile !== BASIC_NATIVE_RUNTIME_PROFILE || value.qualityEvidence !== "unmeasured-native-quality-deferred")
    throw new Error("Basic descriptor6 requires its exact plain-ternary architecture identity.");
  const shape = validateBasicBrainShape(value.shape);
  if (!plain(value.constructorPlan) || !plain(value.constructorPlan.nonModuleLearnedMemory))
    throw new Error("Basic descriptor lacks its complete constructor recipe.");
  const ownerCount = safe(BigInt(shape.liquidMode === "cfc" ? 110 : 112) + 6n * BigInt(shape.layers), "owner count");
  const viewCount = safe(89n + 6n * BigInt(shape.layers), "view count");
  if (!Array.isArray(value.constructorPlan.owners) || value.constructorPlan.owners.length !== ownerCount
      || !Array.isArray(value.constructorPlan.views) || value.constructorPlan.views.length !== viewCount)
    throw new Error("Basic descriptor recipe has another actual owner/view extent.");
  const plan = basicFreshConstructorPlan(shape, value.constructorPlan.nonModuleLearnedMemory.seed as number);
  if (canonicalBasicData(plan) !== canonicalBasicData(value.constructorPlan)) throw new Error("Basic descriptor differs from its exact native constructor recipe.");
  if (!plain(value.sizing) || Object.values(value.sizing).some(item => item !== null && typeof item !== "string"
      && typeof item !== "boolean" && !(typeof item === "number" && Number.isSafeInteger(item))))
    throw new Error("Basic sizing requires flat safe JSON values.");
  basicMaterialBirthInput(shape, value.hardwareTier, value.sizing);
  if (typeof value.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(value.sha256)
      || basicNativeArchitectureSha256(value as unknown as BasicNativeArchitectureDescriptor) !== value.sha256)
    throw new Error("Basic architecture hash mismatch.");
  return { ...value, shape, constructorPlan: plan, sizing: { ...value.sizing } } as BasicNativeArchitectureDescriptor;
}

export function makeBasicNativeArchitecture(shape: unknown, hardwareTier: StandardHardwareTier,
  sizing: BasicNativeArchitectureDescriptor["sizing"], seed = 7): BasicNativeArchitectureDescriptor {
  const selected = validateBasicBrainShape(shape);
  const descriptor: Omit<BasicNativeArchitectureDescriptor, "sha256"> = {
    format: "omni-main-selected-native-architecture", formatVersion: 6, architecture: "OmniCortex", externalPretrainedWeights: false,
    hardwareTier, architectureChoice: "basic", shape: selected, constructorPlan: basicFreshConstructorPlan(selected, seed), sizing,
    qualityEvidence: "unmeasured-native-quality-deferred", runtimeProfile: BASIC_NATIVE_RUNTIME_PROFILE,
  };
  return validateBasicNativeArchitectureDescriptor({ ...descriptor, sha256: basicNativeArchitectureSha256(descriptor) });
}
