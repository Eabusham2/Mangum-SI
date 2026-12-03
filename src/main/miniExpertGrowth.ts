/** Exact append-only Mini host census; never an owner or model load grant. */
import { MINI_NATIVE_RUNTIME_PROFILE, MINI_POOLED_RUNTIME_PROFILE, miniFactorLayouts, miniMinimumFactorLayout,
  type MiniFactorPlan, type MiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";

const isExpertName = (name: string): boolean => name.startsWith("decoder.experts.") || name.startsWith("decoder.expert_prototypes.");
export const isMiniExpertHostTensor = (name: string): boolean => name.startsWith("forest.") && isExpertName(name.slice("forest.".length)) && !name.endsWith("._mini_nap_slot");

/** Ownership/cadence controls are not learned factor bytes or a rank change. */
export function checkedMiniNapControlNames(names: readonly string[], expertCount: number): readonly string[] {
  return names.filter(name => name.endsWith("._mini_nap_slot")).map(name => {
    const match = /^forest\.decoder\.experts\.(0|[1-9][0-9]*)\._mini_nap_slot$/.exec(name);
    if (!match || !Number.isSafeInteger(Number(match[1])) || Number(match[1]) >= expertCount)
      throw new Error("Mini Nap ownership names a foreign or nonexistent expert.");
    return name;
  });
}

const exact = (value: bigint): number => {
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Mini expert inventory exceeds exact arithmetic.");
  return Number(value);
};

interface MiniExpertOwnerExtent {
  readonly tensorPrefix: string;
  readonly streams: Readonly<Record<string, number>>;
  readonly operator: { readonly rows: number; readonly columns: number; readonly ranks: readonly number[]; readonly kind: "linear" | "gain" };
}

export interface MiniExpertInventory {
  readonly expertCount: number;
  readonly logicalWeights: number;
  readonly packedBytes: number;
  readonly masterBytes: number;
  readonly overheadBytes: number;
  readonly owners: ReadonlyMap<string, MiniExpertOwnerExtent>;
}

function cohortNames(index: number) {
  const branch = `decoder.experts.${index}`;
  return [`${branch}.norm.scale_delta.owner`, `${branch}.network.up`, `${branch}.network.down`, `decoder.expert_prototypes.${index}`] as const;
}

export function checkedMiniExpertInventory(descriptor: MiniNativeArchitectureDescriptor, ownerNames: readonly string[]): MiniExpertInventory {
  const appended = ownerNames.filter(isExpertName), members = new Set(appended), owners = new Map<string, MiniExpertOwnerExtent>();
  if (appended.length !== members.size || members.size % 4 !== 0) throw new Error("Mini host omits part of an exact expert cohort.");
  const expertCount = members.size / 4;
  if (!expertCount) return { expertCount, logicalWeights: 0, packedBytes: 0, masterBytes: 0, overheadBytes: 0, owners };

  const { dModel: width, feedForward } = descriptor.shape, hidden = Math.max(16, Math.floor(feedForward / 2));
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(feedForward) || feedForward < 1)
    throw new Error("Mini expert inventory needs the original decoder geometry.");
  const names = cohortNames(0), upRows = exact(2n * BigInt(hidden));
  const cohort: MiniFactorPlan = { views: [{ kind: "rms", modulePath: "decoder.experts.0.norm" }], owners: [
    { qualifiedName: names[0], rows: 1, columns: width, bias: false },
    { qualifiedName: names[1], rows: upRows, columns: width, bias: false },
    { qualifiedName: names[2], rows: width, columns: hidden, bias: false },
    { qualifiedName: names[3], rows: 1, columns: width, bias: false }
  ] };
  const logical = cohort.owners.reduce((sum, { rows, columns }) => sum + BigInt(rows) * BigInt(columns), 0n), reference = 3n * logical / 80n;
  const min = new Map(cohort.owners.slice(1).map(({ qualifiedName, rows, columns }) => [qualifiedName, miniMinimumFactorLayout(rows, columns)]));
  const minPacked = [...min.values()].reduce((sum, layout) => sum + BigInt(layout.packedCodeBytes) + BigInt(layout.scaleBytes), 2n * BigInt(width));
  if (minPacked > reference && descriptor.runtimeProfile !== MINI_NATIVE_RUNTIME_PROFILE)
    throw new Error("Mini expert minimum payload exceeds its pooled 0.30 BPW budget.");
  const layouts = minPacked <= reference ? miniFactorLayouts(cohort, MINI_POOLED_RUNTIME_PROFILE) : min;
  if (layouts.size !== 3) throw new Error("Mini expert factor census differs from its exact original role order.");

  let packed = 2n * BigInt(width), master = 4n * BigInt(width);
  const streams = names.map((name, index): Readonly<Record<string, number>> => {
    if (!index) return Object.freeze({ _mini_fp16_values: exact(packed), _mini_fp32_masters: exact(master) });
    const layout = layouts.get(name);
    if (!layout) throw new Error("Mini expert factor extent is missing.");
    const artifact = BigInt(layout.packedCodeBytes) + BigInt(layout.scaleBytes);
    packed += artifact;
    master += BigInt(layout.trainingMasterBytes);
    return Object.freeze({ _mini_packed_weights: exact(artifact), _mini_fp32_masters: layout.trainingMasterBytes });
  });
  if (minPacked <= reference && packed > reference) throw new Error("Mini expert exceeds its exact pooled budget.");
  for (let index = 0; index < expertCount; index++) {
    cohortNames(index).forEach((name, role) => {
      if (!members.delete(name)) throw new Error("Mini host expert cohort has a gap or foreign owner.");
      const source = cohort.owners[role]!, layout = layouts.get(names[role]!);
      owners.set(name, { tensorPrefix: `forest.${name}${role ? ".owner" : ""}`, streams: streams[role]!,
        operator: { rows: source.rows, columns: source.columns, ranks: layout ? Array(layout.parts).fill(layout.rank) : [], kind: role === 0 ? "gain" : "linear" } });
    });
  }
  const count = BigInt(expertCount);
  return { expertCount, logicalWeights: exact(logical * count), packedBytes: exact(packed * count), masterBytes: exact(master * count),
    overheadBytes: exact((packed > reference ? packed - reference : 0n) * count), owners };
}
