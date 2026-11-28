/** Shape private copies of already verified native/host selections. This is
 * document data only; it cannot issue a load, installation or permission. */
import { createHash } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import { BRAIN_SCHEMA_VERSION, type BrainActivityLedgerSummary, type BrainDocument, type BrainLineage,
  type ConversationLedgerSummary, type ToolPermissionRecord } from "../shared/types";
import { canonicalBasicData } from "./basicNativeArchitecture";
import type { MiniConnectedHostRekeyStage } from "./miniConnectedHostRekey";
import { checkedMiniConnectedArchitectureDescriptor, miniConnectedImmediateMergeParents, type MiniConnectedNativeArchitectureDescriptor } from "./miniConnectedRuntimePlan";

type Descriptor = MiniConnectedNativeArchitectureDescriptor;
type HostSummaries = Pick<MiniConnectedHostRekeyStage, "conversation" | "activity">;

export interface MiniConnectedForkControllerLineage {
  readonly id: string;
  readonly rootId: string;
  readonly generation: number;
}

export interface MiniConnectedOuterRekeyInput {
  readonly current: BrainDocument;
  readonly origin: BrainDocument;
  readonly targetBrainId: string;
  readonly descriptor: Descriptor;
  readonly currentHost: HostSummaries;
  readonly originHost: HostSummaries;
  /** An independently verified local Start controller, never archive data. */
  readonly controllingParent?: MiniConnectedForkControllerLineage;
  /** Main supplies its own stock inventory, never the import's grants. */
  readonly defaultToolPermissions: readonly ToolPermissionRecord[];
}

const DESCRIPTOR_FIELDS = ["format", "formatVersion", "architecture", "architectureChoice", "hardwareTier", "externalPretrainedWeights",
  "runtimeProfile", "qualityEvidence", "graphId", "shape", "regions", "links", "modalitySelector", "sha256"] as const;
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, RESERVED = /\.$|^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i;
const SHA = /^[a-f0-9]{64}$/, ZERO = "0".repeat(64);
const count = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v) && v >= 0;
const id = (v: unknown): v is string => typeof v === "string" && ID.test(v) && !RESERVED.test(v);
const head = (value: unknown, entries: number) => typeof value === "string" && SHA.test(value) && (value === ZERO) === (entries === 0);

function descriptor(value: unknown, expectedOwner: string) {
  const d = value as Descriptor | undefined;
  const grouped = d !== undefined && d !== null && Object.hasOwn(d, "inheritedModalitySelectors");
  if (!d || typeof d !== "object" || !DESCRIPTOR_FIELDS.every(field => Object.hasOwn(d, field)) ||
      Object.keys(d).length !== DESCRIPTOR_FIELDS.length + Number(grouped) || d.format !== "omni-main-selected-native-architecture" || d.formatVersion !== 9 ||
      d.architecture !== "OmniCortex" || d.architectureChoice !== "mini" || d.runtimeProfile !== "native-mini-connected-littlebit-f16-v1" ||
      d.externalPretrainedWeights !== false || d.qualityEvidence !== "unmeasured-native-quality-deferred" || !id(d.graphId) || d.graphId !== expectedOwner ||
      typeof d.sha256 !== "string" || !SHA.test(d.sha256) || !Array.isArray(d.regions) || d.regions.length < 2)
    throw new Error("Connected Mini outer rekey needs the exact saved format-9 descriptor and graph owner.");
  // Verify the closed canonical data before projecting away the two authorized
  // owner fields. The caller already proved the actual retained native files.
  const wire = canonicalBasicData(d), { sha256, ...body } = d;
  const bodyWire = canonicalBasicData(body);
  if (createHash("sha256").update(bodyWire, "utf8").digest("hex") !== sha256)
    throw new Error("Connected Mini outer rekey descriptor checksum differs from its canonical body.");
  const parents = grouped ? miniConnectedImmediateMergeParents(checkedMiniConnectedArchitectureDescriptor(d, expectedOwner))
    : d.regions.map(region => region?.sourceId);
  const known = parents.map(parent => typeof parent === "string" ? parent.toUpperCase() : "");
  if (!parents.every(id) || new Set(known).size !== parents.length || known.includes(expectedOwner.toUpperCase()))
    throw new Error("Connected Mini outer rekey descriptor needs distinct original parents.");
  return { wire, body, bodyWire, sha256, parents };
}

function requireOriginalDocument(doc: BrainDocument, sourceId: string, descriptorSha256: string, parents: string[]): void {
  if (doc.id !== sourceId || doc.schemaVersion !== BRAIN_SCHEMA_VERSION || doc.releaseFormat !== "stable-1.0" ||
      doc.readiness?.state !== "ready" || doc.config?.architectureChoice !== "mini" ||
      Object.hasOwn(doc.config, "native_architecture") || Object.hasOwn(doc.config, "architecture_choice"))
    throw new Error("Connected Mini outer rekey needs both original ready same-owner documents.");
  const lineage = doc.lineage;
  if (!id(lineage?.rootId) || !count(lineage.generation) || lineage.parentId !== undefined && !id(lineage.parentId) ||
      lineage.parentIds !== undefined && !isDeepStrictEqual(lineage.parentIds, parents))
    throw new Error("Connected Mini outer rekey has another original lineage or parent attribution.");
  const provenance = doc.provenance, merge = provenance?.merge;
  if (provenance?.originKind !== "merged-native" || merge?.descriptorSha256 !== descriptorSha256 ||
      merge.initialCurriculumRerun !== false || !isDeepStrictEqual(merge.parentIds, parents))
    throw new Error("Connected Mini outer rekey changed the original merged provenance or parents.");
}

function exactConversation(value: ConversationLedgerSummary | undefined): value is ConversationLedgerSummary {
  return value?.format === "omni-conversation-ledger" && value.formatVersion === 1 &&
    [value.totalEntries, value.messageCount, value.actionCount, value.traceCount, value.headSequence, value.attentionEpoch].every(count) &&
    value.totalEntries === value.headSequence && BigInt(value.totalEntries) === BigInt(value.messageCount) + BigInt(value.actionCount) + BigInt(value.traceCount) &&
    head(value.headSha256, value.totalEntries);
}

function exactActivity(value: BrainActivityLedgerSummary | undefined): value is BrainActivityLedgerSummary {
  return value?.format === "omni-brain-activity-ledger" && value.formatVersion === 1 &&
    [value.journalCount, value.journalHeadSequence, value.trainingSourceCount, value.trainingSourceVersionCount, value.trainingSourceHeadSequence,
      value.trainingSourceBytes, value.learnedIdeas, value.learnedConcepts, value.learnedSynapses, value.learnedRecords, value.learnedParameterSteps,
      value.parametersChangedSources].every(count) && value.journalCount === value.journalHeadSequence &&
    value.trainingSourceVersionCount === value.trainingSourceHeadSequence && value.trainingSourceCount <= value.trainingSourceVersionCount &&
    head(value.journalHeadSha256, value.journalCount) && head(value.trainingSourceHeadSha256, value.trainingSourceVersionCount);
}

function requireHostProjection(doc: BrainDocument, host: HostSummaries): void {
  if (!exactConversation(doc.conversation) || !exactConversation(host?.conversation))
    throw new Error("Connected Mini outer rekey needs original and rebound conversation heads.");
  const { headSha256: priorHead, ...prior } = doc.conversation, { headSha256: newHead, ...rebound } = host.conversation;
  if (!isDeepStrictEqual(prior, rebound) || (priorHead !== newHead) !== (prior.actionCount > 0))
    throw new Error("Connected Mini outer rekey changed the conversation count or has a stale ledger head.");
  if (!exactActivity(doc.activity) || !exactActivity(host.activity) || !isDeepStrictEqual(doc.activity, host.activity))
    throw new Error("Connected Mini outer rekey changed the activity heads, counts, or learned history.");
}

function dormantPolicy(defaults: readonly ToolPermissionRecord[]): ToolPermissionRecord[] {
  if (!Array.isArray(defaults) || !defaults.length) throw new Error("Connected Mini outer rekey needs Main's stock permission inventory.");
  const seen = new Set<string>();
  return defaults.map(({ toolId, label, updatedAt }) => {
    if (typeof toolId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(toolId) || seen.has(toolId) ||
        typeof label !== "string" || typeof updatedAt !== "string") throw new Error("Connected Mini stock tool permission inventory is invalid.");
    seen.add(toolId);
    return { toolId, label, level: "off", updatedAt };
  });
}

export function shapeMiniConnectedRekeyDocuments(input: MiniConnectedOuterRekeyInput): { current: BrainDocument; origin: BrainDocument } {
  const { current, origin, targetBrainId, descriptor: targetDescriptor, currentHost, originHost, defaultToolPermissions } = input;
  const sourceId = current.id;
  if (!id(sourceId) || !id(targetBrainId) || sourceId.toUpperCase() === targetBrainId.toUpperCase())
    throw new Error("Connected Mini outer rekey requires a new distinct graph owner.");
  const source = descriptor(current.config?.nativeArchitecture, sourceId), birth = descriptor(origin.config?.nativeArchitecture, sourceId);
  const target = descriptor(targetDescriptor, targetBrainId);
  if (birth.wire !== source.wire || target.bodyWire !== canonicalBasicData({ ...source.body, graphId: targetBrainId }) || target.sha256 === source.sha256)
    throw new Error("Connected Mini outer rekey descriptor can change only graph identity and its checksum.");
  const { parents } = source;
  requireOriginalDocument(current, sourceId, source.sha256, parents);
  requireOriginalDocument(origin, sourceId, source.sha256, parents);
  if (origin.lineage.rootId !== current.lineage.rootId || current.lineage.generation >= 1_000_000 ||
      [current.lineage.rootId, current.lineage.parentId, origin.lineage.parentId].some(value => value?.toUpperCase() === targetBrainId.toUpperCase()))
    throw new Error("Connected Mini outer rekey cannot extend this original lineage with the requested owner.");
  requireHostProjection(current, currentHost);
  requireHostProjection(origin, originHost);
  const controller = input.controllingParent;
  if (controller && (!id(controller.id) || controller.id.toUpperCase() === sourceId.toUpperCase() ||
      current.lineage.parentId !== controller.id || !id(controller.rootId) || current.lineage.rootId !== controller.rootId ||
      !count(controller.generation) || controller.generation >= 1_000_000))
    throw new Error("Connected Mini Start needs its selected source's actual controlling parent lineage.");
  const lineage: BrainLineage = { rootId: current.lineage.rootId, parentId: controller?.id ?? sourceId,
    generation: (controller?.generation ?? current.lineage.generation) + 1, parentIds: parents };
  const permissions = dormantPolicy(defaultToolPermissions);
  const shaped = (sourceDocument: BrainDocument, host: HostSummaries): BrainDocument => {
    const copy = structuredClone(sourceDocument);
    delete copy.originChecksum; // The repository seals the actually published immutable JSON.
    return { ...copy, id: targetBrainId, lineage: structuredClone(lineage),
      config: { ...copy.config, nativeArchitecture: structuredClone(targetDescriptor), idleCognition: false },
      provenance: { originKind: "merged-native", merge: { descriptorSha256: target.sha256, parentIds: [...parents], initialCurriculumRerun: false } },
      conversation: structuredClone(host.conversation), activity: structuredClone(host.activity), toolPermissions: structuredClone(permissions) };
  };
  return { current: shaped(current, currentHost), origin: shaped(origin, originHost) };
}
