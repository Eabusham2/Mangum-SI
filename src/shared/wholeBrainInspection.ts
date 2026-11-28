import type { CortexLink, CortexModule, CortexPage, CortexQuery } from "./cortexInspection";
import type { SubstrateAssembly, SubstrateAssemblyMember, SubstrateCluster, SubstrateNeuron, SubstratePage, SubstrateQuery, SubstrateSynapse } from "./types";
import type { RouterContactRecord, RouterSpikeActivity } from "./routerActivity";

export interface WholeBrainSnapshotFence {
  brainId: string;
  metadataSha256: string;
  coreGeneration: string;
  substrateGeneration: string;
  attentionOverlaySha256: string;
  connectedDescriptorSha256: string | null;
  connectedGraphStatesSha256: string | null;
  catalogSha256: string | null;
  nativeSource?: UltraCatalogSourceBinding;
  basicSource?: BasicCatalogSourceBinding;
  miniSource?: MiniCatalogSourceBinding;
}
export interface MiniCatalogSourceBinding {
  format: "omni-mini-application-checkpoint-1";
  coreSha256: string; generationSha256: string; nativeArchitectureSha256: string;
}
export interface MiniCatalogFactorStream {
  field: "_mini_packed_weights" | "_mini_packed_bias" | "_mini_fp16_values" | "_mini_fp32_masters";
  tensorKey: string; byteLength: number; sha256: string;
  encoding: "littlebit-binary-f16" | "f16le" | "f32le-training-master";
}
export interface BasicCatalogSourceBinding {
  format: "omni-basic-native-mss-catalog-binding"; version: 1; sourceId: string; stateGeneration: string; domainSha256: string;
}
export interface UltraCatalogStatePointer {
  format: "omni-ultra-state-pointer"; version: 1; owner: string; generation: string; revision: number; manifestSha256: string;
}
export interface UltraCatalogSingleSourceBinding {
  format: "omni-ultra-store2-catalog-binding"; version: 1; neural: UltraCatalogStatePointer; memory: UltraCatalogStatePointer;
}
export interface UltraCatalogCurrentMemorySource {
  regionId: string; enginePath: string; brainId: string; metadataSha256: string;
  parent: { format: "omni-ultra-complete-brain-state"; version: 1; pointer: UltraCatalogStatePointer; metadataSha256: string };
  memory: UltraCatalogStatePointer;
}
export interface UltraCatalogConnectedSourceBinding {
  format: "omni-ultra-store2-catalog-binding"; version: 2; neural: UltraCatalogStatePointer; memory: UltraCatalogStatePointer;
  connectedStateSha256: string; rootMemoryRegionId: string; currentMemories: UltraCatalogCurrentMemorySource[];
}
export type UltraCatalogSourceBinding = UltraCatalogSingleSourceBinding | UltraCatalogConnectedSourceBinding;
export interface WholeBrainRegion {
  kind: "region"; id: string; parentRegionId: string | null; label: string;
  regionKind: "whole-brain" | "registered-role" | "connected-parent" | "ultra-cortical-role" | "ultra-connected-region" | "ultra-native-region" | "basic-memory" | "basic-router";
  lineage: { brainId?: string; registeredRoot?: string; regionId?: string; parentId?: string; generationSha256?: string;
    nativeControlOwnerId?: string; circuitRole?: string; nativeRegionId?: string; parentIds?: string[];
    completeSha256?: string; runtimeSha256?: string; connectedOwnershipSha256?: string;
    nativeConnectedRegionPath?: string[]; nativeRegionParentId?: string; sourceGenerationSha256?: string;
    dModel?: number; ideaDimensions?: number; vsaDimensions?: number };
  nativeRegionPath?: string[];
  sourceKind?: "basic-unified-mss"; sourceGeneration?: string; modulePath?: string;
  evidence: "actual-brain-owner" | "actual-trainable-role-reference" | "actual-NativeRegion-identity" | "actual-ultra-cortical-role" | "actual-ultra-connected-ownership" | "actual-ultra-NativeRegion-view" | "actual-basic-memory-structure" | "actual-basic-router-population";
}
export interface WholeBrainRegisteredOwner {
  kind: "owner"; id: string; canonicalAlias: string; className: string;
  packedFields: Array<{ field: string; shape: number[]; storageDtype?: "U8"; encoding?: "omni-basic-radix3-g128-f16";
    part?: "radix3-codes" | "scales-f16le"; logicalShape?: number[]; logicalCount?: number; groups?: number; codeBits?: number; codeBytes?: number; scaleBytes?: number }>;
  sourceKind?: "basic-unified-mss" | "mini-unified-mss"; sourceGeneration?: string;
  canonicalAllocation?: false; storageOwnerId?: string; storageOwnerIds?: string[];
  originalId?: string; memoryModulePath?: string; routerModulePath?: string; structureKey?: string;
  logicalStart?: number; logicalCount?: number; neuronIndex?: number;
  nativeOwnerId?: string;
  miniStreams?: MiniCatalogFactorStream[];
  nativeVectorId?: string;
  nativeRegionId?: string; originalNativeOwnerId?: string; sourceStateVersion?: 3; connectedOwnershipSha256?: string;
  memoryRegionId?: string; nativeMemoryOwnerId?: string; originalNativeVectorOwnerId?: string;
  evidence: "actual-registered-object" | "actual-ultra-store2-owner";
}
export interface WholeBrainAlias {
  kind: "alias"; id: string; alias: string; ownerId: string; evidence: "same-actual-registered-object";
}
export interface WholeBrainMembership {
  kind: "membership"; id: string; regionId: string; ownerId: string;
  evidence: "actual-registered-containment-not-semantic-neuron-overlap";
}
export interface WholeBrainBridge {
  kind: "bridge"; id: string; sourceRegionId: string; targetRegionId: string; ownerId: string;
  exchange: "workspace_exchange" | "cortical_exchange" | "argument_transition_exchange" | "ultra-role-projection" | "ultra-region-projection" | "basic-memory-contact" | "basic-router-contact";
  endpointKind?: "owner"; plainTrit?: -1 | 0 | 1; sourceKind?: "basic-unified-mss"; sourceGeneration?: string;
  logicalStart?: number; logicalCount?: 1; memoryModulePath?: string; routerModulePath?: string;
  structureKey?: string; originalId?: string; sourceNeuron?: number; targetNeuron?: number;
  nativeProjectionOwnerId?: string; nativeProjectionSlot?: string;
  nativeExchangeKind?: "workspace" | "cortical" | "argument"; nativeConnectedRegionPath?: string[]; sourceManifestSha256?: string;
  evidence: "actual-RegionExchange-registration" | "actual-ultra-cortical-role-projection" | "actual-ultra-RegionExchange-view" | "actual-basic-plain-contact"; learnedNonzeroObserved: false; firingObserved: false;
}
export interface WholeBrainOwnerInspection {
  kind: "inspection"; id: string; ownerId: string; role: "core" | "plasticity" | "ultra-neural" | "ultra-memory";
  moduleId: string; tensorKey?: string; field: "weight" | "bias" | "control" | "weight-radix3-codes" | "weight-scales-f16le" | "bias-radix3-codes" | "bias-scales-f16le" | "basic-memory-structure";
  memoryModulePath?: string;
  nativeOwnerId?: string; sourceKind?: "projection" | "recurrence" | "cortical-control" | "memory-vector" | "memory-contact" | "basic-unified-mss";
  sourceGeneration?: string;
  sourceComponent?: "neural" | "memory"; sourceManifestSha256?: string; nativeVectorId?: string;
  nativeRegionId?: string; originalNativeOwnerId?: string; sourceStateVersion?: 3; connectedOwnershipSha256?: string;
  memoryRegionId?: string; nativeMemoryOwnerId?: string; originalNativeVectorOwnerId?: string;
  evidence: "actual-save-role-and-registered-buffer-key" | "actual-ultra-store2-owner";
}
export type WholeBrainCatalogRecord = WholeBrainRegion | WholeBrainRegisteredOwner | WholeBrainAlias | WholeBrainMembership | WholeBrainBridge | WholeBrainOwnerInspection;
export interface WholeBrainAssemblyNeuronAlias {
  assemblyId: string; neuronId: string; evidence: "actual-assembly_neuron_id" | "actual-shared-Basic-vector-row";
}

/** Source facets page ONE graph; they are not separate brain/map identities. */
export interface WholeBrainInspectionQuery {
  entity?: "catalog" | "cortex" | "substrate";
  cursor?: string; pageSize?: number;
  catalogFacet?: "overview" | "all" | "members" | "owner";
  ownerId?: string;
  /** Exact catalog region ID. Omit for the current root graph. */
  regionId?: string;
  cortex?: CortexQuery;
  substrate?: SubstrateQuery;
}
export interface WholeBrainInspectionPage {
  format: "omni-whole-brain-inspection"; version: 1; brainId: string;
  snapshot: WholeBrainSnapshotFence;
  entity: "catalog" | "cortex" | "substrate";
  scope: { id: string; sourceBrainId: string; nativeRegionPath: string[] };
  catalog: { available: boolean; reason: string; records: number; shards: number };
  records: WholeBrainCatalogRecord[];
  /** Real indexed endpoint records, not placeholders manufactured from IDs. */
  anchors: WholeBrainCatalogRecord[];
  sparseAliases?: WholeBrainAssemblyNeuronAlias[];
  hasMore: boolean; nextCursor: string | null;
  cortex: CortexPage | null;
  substrate: SubstratePage | null;
  evidence: {
    topology: "registered-ownership-and-explicit-regional-bridges";
    semanticAxisMapping: false; tokenNeuronEquivalence: false;
    liveActivityJoined: false; snapshotConsistent: true;
    unavailable: string[];
  };
}
export interface WholeBrainInspectionApi {
  query(brainId: string, query?: WholeBrainInspectionQuery): Promise<WholeBrainInspectionPage>;
}

export type WholeBrainGraphNodeKind = "region" | "registered-owner" | "cortical-storage" | "tensor-axis" | "substrate-neuron" | "substrate-assembly" | "substrate-cluster" | "substrate-pathway-summary" | "router-channel";
export interface WholeBrainGraphNode {
  id: string; recordId: string; kind: WholeBrainGraphNodeKind; label: string; scopeId: string;
  source: "committed" | "independent-live-router";
  regionIds: string[];
  /** True only for an actual observed event, never inferred from a stored sign. */
  firingObserved: boolean;
  data: WholeBrainRegion | WholeBrainRegisteredOwner | CortexModule | SubstrateNeuron | SubstrateAssembly | SubstrateCluster |
    Omit<SubstrateAssembly, "neuronIds" | "childAssemblyIds" | "relationshipsPaged"> |
    { moduleId: string; axis: "tensor-column" | "tensor-row" | "constant-one" | "output-row"; index: number } |
    { channel: number; captureId: string; epoch: string; owner: "root.router.population" };
}
export type WholeBrainGraphEdgeKind = "registered-containment" | "registered-membership" | "packed-storage-ownership" | "regional-trainable-bridge" |
  "tensor-contact" | "tensor-axis-ownership" | "memory-vector-row" | "substrate-synapse" | "substrate-pathway-aggregate" | "aggregate-band-membership" | "assembly-membership" | "assembly-neuron-alias" | "source-region-membership" | "router-contact";
export interface WholeBrainGraphEdge {
  id: string; recordId: string; kind: WholeBrainGraphEdgeKind; sourceId: string; targetId: string; scopeId: string;
  learnedConnection: boolean; firingObserved: false;
  effectiveWeight?: -1 | 0 | 1; effectiveContribution?: number; sharedScale?: number; strength?: number; resistance?: number;
  data?: WholeBrainBridge | WholeBrainOwnerInspection | WholeBrainAssemblyNeuronAlias | SubstrateCluster | SubstrateAssemblyMember | CortexLink | SubstrateSynapse | RouterContactRecord;
}
export interface WholeBrainGraphProjection {
  brainId: string; snapshot: WholeBrainSnapshotFence | null;
  nodes: WholeBrainGraphNode[]; edges: WholeBrainGraphEdge[];
  aliases: WholeBrainAlias[];
  inspectionBindings: WholeBrainOwnerInspection[];
  boundaries: Array<{ source: "committed" | "independent-live-router"; label: string; joinable: false; captureId?: string; epoch?: string }>;
  unavailable: string[];
  /** Membership is actual containment/aliasing, not inferred semantic neuron overlap. */
  semanticAxisMapping: false; tokenNeuronEquivalence: false;
}
export interface WholeBrainProjectionInput { pages: readonly WholeBrainInspectionPage[]; router?: RouterSpikeActivity }
