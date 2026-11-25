import type { SubstratePage } from "./types";

export type CortexEntity = "modules" | "rows" | "elements" | "links" | "boundaries";
export interface CortexQuery {
  entity?: CortexEntity; moduleId?: string; group?: string; search?: string;
  row?: number; offset?: number; pageSize?: number; cursor?: string;
}
export interface CortexModule {
  id: string; module: string; field: "weight" | "bias" | "control"; role: "core" | "plasticity" | "ultra-neural" | "ultra-memory";
  group: string; rows: number; columns: number | null; packedColumns: number;
  packedBytes: number; logicalShape: number[] | null; logicalParameters: number | null;
  layout: string; shapeEvidence: string; activationObserved: false; activation: null;
  storageKind?: "base-projection" | "repeated-contact-page" | "neuron-control" | "basic-projection";
  nativeOwnerId?: string; sourceKind?: "projection" | "recurrence" | "cortical-control" | "memory-vector" | "memory-contact";
  sourceComponent?: "neural" | "memory"; sourceManifestSha256?: string; nativeVectorId?: string; updateCount?: number;
  nativeRegionId?: string; originalNativeOwnerId?: string; sourceStateVersion?: 3; connectedOwnershipSha256?: string;
  memoryRegionId?: string; nativeMemoryOwnerId?: string; originalNativeVectorOwnerId?: string;
  encoding?: "sign2-strength5-resistance4" | "signed26-neuron-control" | "omni-basic-radix3-g128-f16";
  codeBytes?: number; scaleBytes?: number; allocatedRows?: number; allocatedColumns?: number; allocatedLogicalParameters?: number;
  logicalRowStart?: number; logicalRow?: number; logicalContactStart?: number; memoryTile?: number;
  memoryModulePath?: string; structureKey?: string; sourceGeneration?: string;
  rowAddressing?: "stored-used-address-order"; usedRowOffsets?: number[]; usedColumnOffsets?: number[];
  logicalRowOrdinals?: number[]; logicalContactOrdinals?: number[];
  originalNativeVectorId?: string; physicalRow?: number;
  parameterSemantics?: "rms-gain-offset" | "scalar-digit" | "bias"; registeredView?: string;
  strengthLevels?: 26 | null; circuitRole?: string | null; controlFamily?: string | null; controlValues?: number;
  repeatedLiveContacts?: number;
  connectionStateBytes?: number; structuralBytes?: number;
  /** Exact owning forward module; repeated-contact pages do not forward independently. */
  activityOwner?: string;
}
export interface CortexElement { row: number; column: number; value: -1 | 0 | 1; activationObserved: false; activation: null;
  physicalRow?: number; physicalColumn?: number; physicalLane?: number; sourceOffset?: number;
  strength?: number; strengthLevels?: 26; resistance?: number; sharedScale?: number; effectiveContribution?: number; effectiveGain?: number; isRepeatedContact?: boolean; slot?: number; ordinal?: number;
  nativeContactId?: string; originalNativeContactId?: string; sourceNeuronId?: string; targetNeuronId?: string;
  originalSourceNeuronId?: string; originalTargetNeuronId?: string; }
/** Adaptive cell controls are not ternary synapses or semantic labels. */
export interface CortexControlElement { row: number; column: number; code: number; remainder: number;
  controlFamily: string; circuitRole: string; encoding: "signed26-neuron-control"; activationObserved: false; activation: null; }
export interface CortexRow { row: number; columns: number | null; activationObserved: false; activation: null;
  nativeVectorId?: string; originalNativeVectorId?: string; logicalRow?: number; physicalRow?: number; sourceOffset?: number; }
export interface CortexLink { sourceAxis: "tensor-column" | "constant-one"; sourceIndex: number; targetAxis: "tensor-row" | "output-row";
  targetIndex: number; moduleId: string; relationship: string; semanticExplanationVerified: false;
  value?: -1 | 0 | 1; strength?: number; resistance?: number; sharedScale?: number; effectiveContribution?: number; effectiveGain?: number; isRepeatedContact?: boolean; ordinal?: number;
  physicalRow?: number; physicalColumn?: number; physicalLane?: number; sourceOffset?: number;
  catalogBridgeId?: string;
  nativeContactId?: string; originalNativeContactId?: string; sourceNeuronId?: string; targetNeuronId?: string;
  originalSourceNeuronId?: string; originalTargetNeuronId?: string; }
export interface CortexBoundary { position: number; tokenId: number; kind: string; byteValue: number | null;
  embeddingRow: number; languageHeadRow: number; observedInput: true; firingObserved: false; activation: null; }
export interface CortexPage {
  brainId: string; revision: string; source: "committed-packed-native-cortex" | "committed-ultra-store2-cortex" | "committed-basic-native-cortex"; entity: CortexEntity;
  total: number; offset: number; returned: number; hasMore: boolean; nextCursor?: string | null;
  records: Array<CortexModule | CortexElement | CortexControlElement | CortexRow | CortexLink | CortexBoundary>;
  selectedModule: CortexModule | null; groups: string[]; moduleCount: number; packedBytes: number;
  logicalParameters: number; logicalInventoryComplete: boolean;
  connectionStateBytes?: number; structuralBytes?: number; scannedThrough?: number;
  memoryEndpoints?: SubstratePage & { source: "committed-basic-native-substrate";
    sparseAliases: Array<{ assemblyId: string; neuronId: string; evidence: "actual-shared-Basic-vector-row" }> };
  inventory?: { baseLogicalParameters: number; baseLogicalInventoryComplete: boolean;
    repeatedContactPages: number; allocatedRepeatedContactSlots: number; repeatedLiveContacts: number | null; controlValues?: number;
    allocatedLogicalParameters?: number; sharedScaleBytes?: number };
  activity: { observed: false; reason: string };
  integrity: { generationManifestVerified: true; selectedTernaryCodesValidated: boolean; selectedControlCodesValidated?: boolean; wholeRolePayloadScanned: false };
  relationships: { kind: "computational-dependencies-not-semantic-explanation"; ideaInputs: string[]; tokenInputs: string[] };
}
export interface CortexActivityQuery { module: string; enabled: boolean; start?: number; count?: number; captureId?: string; }
export interface CortexActivity {
  available: boolean; observed: boolean; enabled?: boolean; module?: string; reason?: string;
  admittedCount?: number; requestedStart?: number; requestedCount?: number; evidence?: string;
  /** Described by the actual loaded forward owner, never guessed from its path. */
  outputAxis?: "embedding-column" | "output-row" | "output-channel";
  outputSize?: number;
  observation: null | { observedAtUnix: number; axis: string; start: number; end: number;
    values: Array<number | null>; embeddingRowObserved: number | null; sample: string;
    fullPopulationObserved: false; firingClassification: null };
}
