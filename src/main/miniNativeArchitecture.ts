import { createHash } from "node:crypto";
import type { StandardHardwareTier } from "../shared/types";
import { MINI_COMPACT_RUNTIME_PROFILE, MINI_PRECISE_RUNTIME_PROFILE, type MiniBpwPreset } from "../shared/miniBpw";
import { basicFreshConstructorPlan, canonicalBasicData, validateBasicBrainShape,
  type BasicBrainShape, type BasicFreshConstructorPlan } from "./basicNativeArchitecture";

export const MINI_NATIVE_RUNTIME_PROFILE = "native-mini-littlebit-f16-v1";
export const MINI_POOLED_RUNTIME_PROFILE = "native-mini-littlebit-f16-pooled-v1";
/** Fresh Mini uses the pooled birth shape. Saved layouts remain valid. */
export const MINI_FRESH_HARDWARE_TIER = "workstation" as const;
export type MiniRuntimeProfile = typeof MINI_NATIVE_RUNTIME_PROFILE | typeof MINI_POOLED_RUNTIME_PROFILE |
  typeof MINI_COMPACT_RUNTIME_PROFILE | typeof MINI_PRECISE_RUNTIME_PROFILE;

export function isMiniRuntimeProfile(value: unknown): value is MiniRuntimeProfile {
  return value === MINI_NATIVE_RUNTIME_PROFILE || value === MINI_POOLED_RUNTIME_PROFILE ||
    value === MINI_COMPACT_RUNTIME_PROFILE || value === MINI_PRECISE_RUNTIME_PROFILE;
}

export function miniRuntimeProfileForBpw(preset: MiniBpwPreset | undefined): MiniRuntimeProfile {
  return preset === "0.10" ? MINI_COMPACT_RUNTIME_PROFILE
    : preset === "0.55" ? MINI_PRECISE_RUNTIME_PROFILE : MINI_POOLED_RUNTIME_PROFILE;
}

const exact = (value: bigint): number => {
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Mini weight inventory exceeds exact byte arithmetic.");
  return Number(value);
};
const positive = (value: number): bigint => {
  if (!Number.isSafeInteger(value) || value < 1) throw new Error("Mini factor dimensions must be positive exact integers.");
  return BigInt(value);
};

function factorPathSizing(m: bigint, n: bigint, rank: number, scaleGroup = 1) {
  const r = BigInt(rank), g = BigInt(scaleGroup), elements = (m + n) * r;
  const scales = (m + g - 1n) / g + (n + g - 1n) / g + r;
  return { code: (m * r + 7n) / 8n + (n * r + 7n) / 8n, scale: 2n * scales,
    master: 4n * (elements + m + n + r) };
}

function sizedLayout(m: bigint, n: bigint, rank: number, parts: number, scaleGroup = 1) {
  const layout = factorPathSizing(m, n, rank, scaleGroup), count = BigInt(parts);
  return { rank, parts, referenceBudgetBytes: exact(m * n * 3n / 80n), packedCodeBytes: exact(count * layout.code),
    scaleBytes: exact(count * layout.scale), trainingMasterBytes: exact(count * layout.master),
    ...(scaleGroup === 1 ? {} : { scaleGroup }) };
}

/** The native two-part/one-part/minimum-rank selection. Each sign factor is
 * independently byte padded; small owners never discard their minimum rank
 * just to report that they meet the reference bit budget. */
export function miniFactorLayout(rows: number, columns: number) {
  const m = positive(rows), n = positive(columns), smaller = Math.min(rows, columns);
  const budget = m * n * 3n / 80n, minimum = Math.min(8, smaller);
  const fit = (limit: number, parts: bigint): number | undefined => {
    let low = minimum, high = limit, best: number | undefined;
    while (low <= high) {
      const rank = low + Math.floor((high - low) / 2), layout = factorPathSizing(m, n, rank);
      if ((layout.code + layout.scale) * parts <= budget) { best = rank; low = rank + 1; }
      else high = rank - 1;
    }
    return best;
  };
  const twoPartRank = fit(Math.floor(smaller / 2), 2n);
  const parts = twoPartRank === undefined ? 1 : 2;
  const rank = twoPartRank ?? fit(smaller, 1n) ?? minimum;
  return sizedLayout(m, n, rank, parts);
}

export type MiniFactorSizing = ReturnType<typeof miniFactorLayout>;

export function miniMinimumFactorLayout(rows: number, columns: number): MiniFactorSizing {
  return sizedLayout(positive(rows), positive(columns), Math.min(8, rows, columns), 1);
}

export function miniRankOneFactorLayout(rows: number, columns: number): MiniFactorSizing {
  return sizedLayout(positive(rows), positive(columns), 1, 1);
}

export interface MiniFactorPlan {
  readonly owners: readonly Pick<BasicFreshConstructorPlan["owners"][number], "qualifiedName" | "rows" | "columns" | "bias">[];
  readonly views: readonly Pick<BasicFreshConstructorPlan["views"][number], "modulePath" | "kind">[];
}

function directOwners(plan: MiniFactorPlan): Set<string> {
  return new Set(plan.views.flatMap(({ modulePath, kind }) => {
    if (kind === "scalar") return [`${modulePath}.levels.owner`];
    if (kind === "rms") return [`${modulePath}.scale_delta.owner`];
    if (kind === "convolution") return [`${modulePath}.bias_values.owner`];
    return [];
  }));
}

const isTransformerMatrix = (name: string): boolean => /^decoder\.blocks\.\d+\./.test(name);

function transformerLayouts(plan: MiniFactorPlan, profile: typeof MINI_COMPACT_RUNTIME_PROFILE | typeof MINI_PRECISE_RUNTIME_PROFILE) {
  const ordinary = new Map(miniFactorLayouts(plan, MINI_POOLED_RUNTIME_PROFILE));
  const blocks = plan.owners.filter(o => ordinary.has(o.qualifiedName) && isTransformerMatrix(o.qualifiedName));
  if (profile === MINI_PRECISE_RUNTIME_PROFILE) {
    for (const { qualifiedName, rows, columns } of blocks) {
      const m = positive(rows), n = positive(columns), dimensions = m + n;
      // LittleBit Appendix D, Eq. 17: choose two equal ranks at 11/20
      // BPW, rounded to the nearest integer without floating-point drift.
      const numerator = 11n * m * n - 640n * dimensions;
      const denominator = 20n * (2n * dimensions + 32n);
      const rank = Math.min(Math.floor(Math.min(rows, columns) / 2),
        Math.max(1, Number((2n * numerator + denominator) / (2n * denominator))));
      ordinary.set(qualifiedName, sizedLayout(m, n, rank, 2));
    }
    return ordinary;
  }
  const rows = blocks.map(({ qualifiedName, rows, columns }) => ({
    qualifiedName, m: positive(rows), n: positive(columns), ceiling: Math.min(rows, columns),
    rank: Math.min(8, rows, columns)
  }));
  const price = (m: bigint, n: bigint, rank: number) => {
    const { code, scale } = factorPathSizing(m, n, rank, 4);
    return code + scale;
  };
  let remaining = rows.reduce((sum, row) => sum + row.m * row.n, 0n) / 80n
    - rows.reduce((sum, row) => sum + price(row.m, row.n, row.rank), 0n);
  if (remaining < 0n) throw new Error("Mini's grouped transformer factors cannot fit the 0.10 BPW preset.");
  for (let active = rows; active.length && remaining > 0n;) {
    active = active.filter(row => {
      if (row.rank >= row.ceiling) return false;
      const delta = price(row.m, row.n, row.rank + 1) - price(row.m, row.n, row.rank);
      if (delta > remaining) return false;
      remaining -= delta;
      row.rank++;
      return row.rank < row.ceiling;
    });
  }
  for (const row of rows) ordinary.set(row.qualifiedName, sizedLayout(row.m, row.n, row.rank, 1, 4));
  return ordinary;
}

/** A versioned integer budget for the same Basic-derived owner census.
 * Dense values, biases, and every factor's minimum primary path are paid
 * first. Keep as many existing residual paths as fit, then grow one rank at
 * a time in constructor order. No owner exceeds its old per-path ceiling. */
export function miniFactorLayouts(plan: MiniFactorPlan, profile: MiniRuntimeProfile): ReadonlyMap<string, MiniFactorSizing> {
  if (profile === MINI_COMPACT_RUNTIME_PROFILE || profile === MINI_PRECISE_RUNTIME_PROFILE)
    return transformerLayouts(plan, profile);
  const direct = directOwners(plan);
  const matrices = plan.owners.filter(owner => !direct.has(owner.qualifiedName));
  if (profile === MINI_NATIVE_RUNTIME_PROFILE)
    return new Map(matrices.map(owner => [owner.qualifiedName, miniFactorLayout(owner.rows, owner.columns)]));
  if (profile !== MINI_POOLED_RUNTIME_PROFILE) throw new Error("Invalid Mini weight runtime profile.");

  let logical = 0n, used = 0n;
  for (const { rows, columns, bias, qualifiedName } of plan.owners) {
    const m = positive(rows), n = positive(columns), explicit = bias ? m : 0n;
    logical += m * n + explicit;
    used += 2n * (explicit + (direct.has(qualifiedName) ? m * n : 0n));
  }
  const states = matrices.map((owner, index) => {
    const m = positive(owner.rows), n = positive(owner.columns), rank = Math.min(8, owner.rows, owner.columns);
    const first = factorPathSizing(m, n, rank), price = first.code + first.scale;
    used += price;
    return { name: owner.qualifiedName, m, n, index, rank, parts: 1, price,
      ceiling: miniFactorLayout(owner.rows, owner.columns) };
  });
  let remaining = logical * 3n / 80n - used;
  if (remaining < 0n) throw new Error("Mini's minimum native factor inventory cannot meet the pooled 0.30 BPW budget.");
  const residual = states.filter(state => state.ceiling.parts === 2)
    .sort((a, b) => a.price < b.price ? -1 : a.price > b.price ? 1 : a.index - b.index);
  for (const state of residual) {
    if (state.price > remaining) break;
    remaining -= state.price;
    state.parts = 2;
  }
  let active = states.filter(state => state.rank < state.ceiling.rank);
  while (active.length && remaining > 0n) {
    // Every increment costs positive bytes. If an entire sequence of
    // complete ordered sweeps is affordable, every prefix fits as well.
    // Skip that sequence arithmetically so verifying large real shapes
    // does not take time proportional to the number of individual ranks.
    const costAt = (sweeps: number): bigint => active.reduce((sum, state) => {
      const rank = state.rank + Math.min(sweeps, state.ceiling.rank - state.rank);
      const next = factorPathSizing(state.m, state.n, rank);
      return sum + BigInt(state.parts) * (next.code + next.scale - state.price);
    }, 0n);
    let low = 0, high = active.reduce((max, state) => Math.max(max, state.ceiling.rank - state.rank), 0);
    while (low < high) {
      const mid = low + Math.ceil((high - low) / 2);
      if (costAt(mid) <= remaining) low = mid;
      else high = mid - 1;
    }
    if (low) {
      remaining -= costAt(low);
      for (const state of active) {
        state.rank += Math.min(low, state.ceiling.rank - state.rank);
        const next = factorPathSizing(state.m, state.n, state.rank);
        state.price = next.code + next.scale;
      }
    }
    active = active.filter(state => {
      if (state.rank >= state.ceiling.rank) return false;
      const next = factorPathSizing(state.m, state.n, state.rank + 1), price = next.code + next.scale;
      const cost = BigInt(state.parts) * (price - state.price);
      // A failed next rank cannot become affordable later in this budget.
      if (cost > remaining) return false;
      remaining -= cost;
      state.rank++;
      state.price = price;
      return state.rank < state.ceiling.rank;
    });
  }
  return new Map(states.map(state => [state.name, sizedLayout(state.m, state.n, state.rank, state.parts)]));
}

export interface MiniWeightSizing extends Record<string, number | undefined> {
  referenceBitsPerWeightNumerator: 1 | 3 | 11;
  referenceBitsPerWeightDenominator: 10 | 20;
  transformerLogicalWeightCount?: number;
  transformerPackedBytes?: number;
  logicalWeightCount: number;
  referenceBudgetBytes: number;
  packedCodeBytes: number;
  scaleBytes: number;
  codebookBytes: 0;
  artifactPayloadBytes: number;
  trainingMasterBytes: number;
  minimumPeakTrainingWeightBytes: number;
}

/** Static constructor payload, not checkpoint/file or measured process RAM.
 * Includes the separate factor scales, explicit biases, and dense gains. */
export function miniWeightSizing(plan: BasicFreshConstructorPlan, profile: MiniRuntimeProfile = MINI_NATIVE_RUNTIME_PROFILE): MiniWeightSizing {
  const layouts = miniFactorLayouts(plan, profile);
  let logical = 0n, code = 0n, scale = 0n, master = 0n;
  let transformerLogical = 0n, transformerBytes = 0n;
  for (const owner of plan.owners) {
    const rows = positive(owner.rows), cols = positive(owner.columns);
    const elements = rows * cols, bias = owner.bias ? rows : 0n;
    logical += elements + bias;
    let denseElements = bias;
    const layout = layouts.get(owner.qualifiedName);
    if (!layout) denseElements += elements;
    else {
      code += BigInt(layout.packedCodeBytes); scale += BigInt(layout.scaleBytes); master += BigInt(layout.trainingMasterBytes);
      if (isTransformerMatrix(owner.qualifiedName)) {
        transformerLogical += elements;
        transformerBytes += BigInt(layout.packedCodeBytes) + BigInt(layout.scaleBytes);
      }
    }
    scale += 2n * denseElements;
    master += 4n * denseElements;
  }
  const target = profile === MINI_COMPACT_RUNTIME_PROFILE ? [1, 10] as const : profile === MINI_PRECISE_RUNTIME_PROFILE ? [11, 20] as const : undefined;
  return {
    referenceBitsPerWeightNumerator: target?.[0] ?? 3, referenceBitsPerWeightDenominator: target?.[1] ?? 10, logicalWeightCount: exact(logical),
    ...(target ? { transformerLogicalWeightCount: exact(transformerLogical), transformerPackedBytes: exact(transformerBytes) } : {}),
    referenceBudgetBytes: exact(target ? transformerLogical * BigInt(target[0]) / (8n * BigInt(target[1])) : logical * 3n / 80n),
    packedCodeBytes: exact(code), scaleBytes: exact(scale), codebookBytes: 0,
    artifactPayloadBytes: exact(code + scale), trainingMasterBytes: exact(master), minimumPeakTrainingWeightBytes: exact(code + scale + master)
  };
}

export interface MiniNativeArchitectureDescriptor {
  format: "omni-main-selected-native-architecture";
  formatVersion: 8;
  architecture: "OmniCortex";
  architectureChoice: "mini";
  hardwareTier: StandardHardwareTier;
  externalPretrainedWeights: false;
  shape: BasicBrainShape;
  constructorPlan: BasicFreshConstructorPlan;
  sizing: MiniWeightSizing;
  qualityEvidence: "unmeasured-native-quality-deferred";
  runtimeProfile: MiniRuntimeProfile;
  sha256: string;
}

const TIERS = ["micro", "personal", "gpu", "workstation"] as const;
function fields(shape: BasicBrainShape, hardwareTier: StandardHardwareTier, seed: number,
  runtimeProfile: MiniRuntimeProfile): Omit<MiniNativeArchitectureDescriptor, "sha256"> {
  const constructorPlan = basicFreshConstructorPlan(shape, seed);
  return { format: "omni-main-selected-native-architecture", formatVersion: 8, architecture: "OmniCortex",
    architectureChoice: "mini", externalPretrainedWeights: false, hardwareTier, shape, constructorPlan,
    sizing: miniWeightSizing(constructorPlan, runtimeProfile), qualityEvidence: "unmeasured-native-quality-deferred", runtimeProfile };
}
const digest = (value: unknown): string => createHash("sha256").update(canonicalBasicData(value), "utf8").digest("hex");

export function makeMiniNativeArchitecture(shape: unknown, hardwareTier: StandardHardwareTier, seed = 7,
  runtimeProfile: MiniRuntimeProfile = MINI_NATIVE_RUNTIME_PROFILE): MiniNativeArchitectureDescriptor {
  if (!TIERS.includes(hardwareTier)) throw new Error("Mini requires a non-Ultra hardware resource tier.");
  const body = fields(validateBasicBrainShape(shape), hardwareTier, seed, runtimeProfile);
  return { ...body, sha256: digest(body) };
}

export function validateMiniNativeArchitectureDescriptor(value: unknown): MiniNativeArchitectureDescriptor {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid Mini native descriptor8.");
  // This checks the complete object for accessors, hidden data, alternate
  // prototypes, unsafe integers and malformed Unicode before reading fields.
  const encoded = canonicalBasicData(value);
  const candidate = value as Partial<MiniNativeArchitectureDescriptor>;
  const shape = validateBasicBrainShape(candidate.shape);
  if (candidate.formatVersion !== 8 || !TIERS.includes(candidate.hardwareTier as StandardHardwareTier) ||
      !isMiniRuntimeProfile(candidate.runtimeProfile) ||
      !Array.isArray(candidate.constructorPlan?.owners) || candidate.constructorPlan.owners.length !== 6 * shape.layers + (shape.liquidMode === "cfc" ? 110 : 112)
      || !Array.isArray(candidate.constructorPlan?.views) || candidate.constructorPlan.views.length !== 6 * shape.layers + 89
      || !Number.isSafeInteger(candidate.constructorPlan?.nonModuleLearnedMemory?.seed)) throw new Error("Invalid Mini native descriptor8.");
  const expected = makeMiniNativeArchitecture(shape, candidate.hardwareTier!, candidate.constructorPlan.nonModuleLearnedMemory.seed, candidate.runtimeProfile);
  if (canonicalBasicData(expected) !== encoded) throw new Error("Mini native descriptor8 does not match its exact constructor and weight accounting.");
  return expected;
}
