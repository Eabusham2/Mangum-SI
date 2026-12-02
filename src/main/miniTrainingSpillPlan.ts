/** Main-owned arithmetic over an authenticated Mini owner census. These
 * values are estimates/caps, never a renderer or serialized-file grant. */
import { miniFactorLayouts, type MiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";

export interface MiniPagingOwnerCensus {
  readonly streamBytes: readonly number[];
  readonly masterBytes: number;
  /** Only geometry from the validated constructor or selected native layout. */
  readonly operator?: Readonly<{ rows: number; columns: number; ranks: readonly number[];
    kind?: "linear" | "table" | "gain" | "scalar" | "convolution" }>;
}
export interface MiniPagingCensus {
  readonly owners: readonly MiniPagingOwnerCensus[];
  readonly ownerBytes: number;
  readonly masterBytes: number;
  readonly maximumOwnerBytes: number;
  readonly maximumMasterBytes: number;
  readonly unpageableOwnerBytes: number;
}
export interface MiniTrainingSpillBudget {
  readonly workingRamBytes: number;
  readonly privateStorageBytes: number;
  readonly activationStorageBytes: number;
  readonly allocationUnitBytes: number;
}
export interface MiniTrainingSpillPlan extends MiniTrainingSpillBudget {
  readonly modelStorageBytes: number;
  readonly maximumOwnerBytes: number;
  readonly residentTrainingRamBytes: number;
  readonly residentControlBytes: number;
  readonly maximumOperatorRamBytes: number;
}
const exact = (value: bigint): number => {
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Mini paging census exceeds exact byte arithmetic.");
  return Number(value);
};
const positive = (value: number): bigint => {
  if (!Number.isSafeInteger(value) || value < 1) throw new Error("Mini paging needs exact positive owner extents.");
  return BigInt(value);
};
export function miniPagingCensus(owners: readonly MiniPagingOwnerCensus[]): MiniPagingCensus {
  if (!owners.length) throw new Error("Mini paging needs its actual nonempty owner census.");
  let total = 0n, masters = 0n, maximum = 0n, maximumMaster = 0n, tiny = 0n;
  const selected = owners.map(owner => {
    const master = positive(owner.masterBytes);
    if (!owner.streamBytes.length || !owner.streamBytes.includes(owner.masterBytes)) throw new Error("Mini paging omitted an owner's FP32 stream.");
    const streams = owner.streamBytes.map(bytes => Number(positive(bytes)));
    const size = streams.reduce((sum, bytes) => sum + BigInt(bytes), 0n);
    total += size; masters += master; maximum = size > maximum ? size : maximum;
    tiny += streams.reduce((sum, bytes) => sum + (bytes < 1024 ? BigInt(bytes) : 0n), 0n);
    maximumMaster = master > maximumMaster ? master : maximumMaster;
    const operator = owner.operator;
    if (operator) {
      positive(operator.rows); positive(operator.columns);
      operator.ranks.forEach(positive);
    }
    return Object.freeze({ streamBytes: Object.freeze(streams), masterBytes: owner.masterBytes,
      ...(operator ? { operator: Object.freeze({ rows: operator.rows, columns: operator.columns,
        ranks: Object.freeze([...operator.ranks]), ...(operator.kind ? { kind: operator.kind } : {}) }) } : {}) });
  });
  return Object.freeze({ owners: Object.freeze(selected), ownerBytes: exact(total), masterBytes: exact(masters),
    maximumOwnerBytes: exact(maximum), maximumMasterBytes: exact(maximumMaster), unpageableOwnerBytes: exact(tiny) });
}
export function combineMiniPagingCensus(censuses: readonly MiniPagingCensus[]): MiniPagingCensus {
  return miniPagingCensus(censuses.flatMap(census => census.owners));
}
export function miniOwnerOperatorKind(descriptor: MiniNativeArchitectureDescriptor, name: string): NonNullable<MiniPagingOwnerCensus["operator"]>["kind"] {
  const view = descriptor.constructorPlan.views.filter(view => name === view.modulePath || name.startsWith(view.modulePath + "."))
    .sort((left, right) => right.modulePath.length - left.modulePath.length)[0];
  return view?.kind === "embedding" || view?.kind === "column-codebook" ? "table"
    : view?.kind === "scalar" ? "scalar" : view?.kind === "rms" ? "gain"
      : view?.kind === "convolution" ? name.endsWith(".bias_values.owner") ? "gain" : "convolution" : "linear";
}
/** Exact born streams; saved growth instead uses its verified tensor header. */
export function miniDescriptorPagingCensus(descriptor: MiniNativeArchitectureDescriptor): MiniPagingCensus {
  const layouts = miniFactorLayouts(descriptor.constructorPlan, descriptor.runtimeProfile);
  return miniPagingCensus(descriptor.constructorPlan.owners.map(owner => {
    const layout = layouts.get(owner.qualifiedName), elements = positive(owner.rows) * positive(owner.columns);
    const masterBytes = layout ? exact(BigInt(layout.trainingMasterBytes) + (owner.bias ? 4n * BigInt(owner.rows) : 0n)) : exact(4n * elements);
    return { masterBytes, operator: { rows: owner.rows, columns: owner.columns,
      ranks: layout ? Array.from({ length: layout.parts }, () => layout.rank) : [], kind: miniOwnerOperatorKind(descriptor, owner.qualifiedName) }, streamBytes: layout
      ? [layout.packedCodeBytes + layout.scaleBytes, masterBytes, ...(owner.bias ? [owner.rows * 2] : [])]
      : [exact(2n * elements), masterBytes] };
  }));
}
/** Matches the complete Mini decoder output/activation envelope already used
 * by the connected pager review, with no batch or context truncation. */
export function miniTrainingGraphBytes(tokens: number, regions: readonly { width: number; feedForward: number; vocabSize: number; workspaceSlots: number }[]): number {
  const rows = positive(tokens);
  let perToken = 0n;
  for (const region of regions) {
    const width = positive(region.width), ff = positive(region.feedForward), vocab = positive(region.vocabSize), slots = positive(region.workspaceSlots);
    perToken += 48n * width + 4n * (32n * width + 8n * ff + 2n * vocab + 8n * (slots < 256n ? slots : 256n) * width);
  }
  return exact(rows * perToken);
}
/** Bound one live native operator, not the sum of the saved autograd graph.
 * The matrix bound covers the existing linear, lookup/codebook and tiled
 * convolution admission laws (including the worst one-position tile). Direct
 * FP32 vectors use the existing doubled RMS/scalar gain envelope. Unbounded
 * user media still goes through its own actual operator admission at runtime.
 */
export function miniOperatorRamBytes(census: MiniPagingCensus, samples: number): number | undefined {
  const count = positive(samples);
  let maximum = 0n;
  for (const owner of census.owners) {
    if (!owner.operator) return undefined;
    const rows = positive(owner.operator.rows), columns = positive(owner.operator.columns);
    const rank = owner.operator.ranks.reduce((sum, value) => sum + positive(value), 0n);
    let bytes: bigint;
    if (rank === 0n) {
      const elements = rows * columns;
      bytes = owner.operator.kind === "scalar" ? 8192n + 64n * elements
        : 2n * (4096n + 56n * count * elements + 32n * (count + elements));
    } else {
      const dimensions = rows + columns, factors = rank * dimensions;
      const linear = 4096n + 32n * (factors + count * (dimensions + rank));
      const table = 4096n + 64n * (factors + count * (dimensions + rank) + rank * rank + dimensions);
      const taps = rows > columns ? rows : columns;
      const positions = count < 32n ? count : 32n;
      const common = 4096n + 48n * count * dimensions
        + 96n * (dimensions + taps + positions * (taps + dimensions + rank));
      const convolution = common + 64n * count * (taps + dimensions + rank)
        + 32768n * count + 64n * rank * (dimensions + 1n);
      bytes = owner.operator.kind === "linear" ? linear : owner.operator.kind === "table" ? table
        : owner.operator.kind === "convolution" ? convolution
          : [linear, table, convolution].reduce((largest, value) => value > largest ? value : largest, 0n);
    }
    maximum = bytes > maximum ? bytes : maximum;
  }
  return exact(maximum);
}

export function miniTrainingSpillPlan(census: MiniPagingCensus, options: { graphBytes: number; allocationUnitBytes: number; operatorSamples?: number }): MiniTrainingSpillPlan {
  const unit = BigInt(Math.max(65536, Number(positive(options.allocationUnitBytes))));
  if (unit % 4096n || !Number.isSafeInteger(options.graphBytes) || options.graphBytes < 0) throw new Error("Mini paging needs the actual filesystem allocation unit and graph envelope.");
  const aligned = (bytes: number) => ((positive(bytes) + unit - 1n) / unit) * unit;
  const model = census.owners.reduce((sum, owner) => sum + owner.streamBytes.reduce((part, bytes) => part + aligned(bytes), 0n), 0n);
  const privateMasters = census.owners.reduce((sum, owner) => sum + aligned(owner.masterBytes), 0n);
  const activation = 16n * BigInt(census.masterBytes) + 2n * BigInt(options.graphBytes);
  // Older native inventories without operator geometry retain the existing
  // conservative graph envelope; absent dimensions never manufacture fit.
  const maximumOperatorRamBytes = options.operatorSamples === undefined ? undefined : miniOperatorRamBytes(census, options.operatorSamples);
  return Object.freeze({ workingRamBytes: exact(270336n + 9n * BigInt(census.maximumOwnerBytes)),
    privateStorageBytes: exact(2n * model + 2n * privateMasters),
    activationStorageBytes: exact(((activation + unit - 1n) / unit) * unit), allocationUnitBytes: Number(unit),
    modelStorageBytes: exact(model), maximumOwnerBytes: census.maximumOwnerBytes,
    residentTrainingRamBytes: exact(270336n + 9n * BigInt(census.ownerBytes)),
    residentControlBytes: exact(BigInt(census.unpageableOwnerBytes) + 4096n * BigInt(census.owners.length)),
    maximumOperatorRamBytes: maximumOperatorRamBytes ?? exact(8n * BigInt(census.maximumMasterBytes) + BigInt(options.graphBytes)) });
}
export function miniTrainingSpillBudget(plan: MiniTrainingSpillPlan): MiniTrainingSpillBudget {
  return Object.freeze({ workingRamBytes: plan.workingRamBytes, privateStorageBytes: plan.privateStorageBytes,
    activationStorageBytes: plan.activationStorageBytes, allocationUnitBytes: plan.allocationUnitBytes });
}
