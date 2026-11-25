/** Closed DATA-only inherited media provenance. Never issues a live owner. */
import { createHash } from "node:crypto";
import { ultraPointer } from "./executionCheckpointPortability";

type Row = Record<string, any>;
const SHA = /^[a-f0-9]{64}$/, ACTION = /^[a-f0-9]{32}$/;
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native imagination needs closed source metadata.");
  return value as Row;
};
const exact = (value: Row, fields: string[]): boolean => Object.keys(value).sort().join(",") === fields.sort().join(",");

export interface InheritedImaginationDelivery {
  format: "omni-ultra-inherited-imagination-delivery";
  version: 1;
  brainId: string;
  inheritedExecutionId: string;
  turnId: string;
  rootActionId: string;
  sourceBrainId: string;
  sourceTurnId: string;
  sourceActionId: string;
  intentSha256: string;
  artifactSha256: string;
  resultSha256: string;
  authorizationExecutionId: string;
  jobId: string;
  artifactPath: string;
  artifactBytes: number;
}

/** Correlation DATA only. The already-loaded Worker owns the actual current operation. */
export interface InheritedImaginationContinuationRequest {
  brainId: string;
  storagePath: string;
  streamId: string;
  neuralActionId: string;
  authorizationExecutionId: string;
  ownerNonce: string;
  intentSha256: string;
}

export function checkedInheritedImaginationContinuation(value: unknown): Readonly<InheritedImaginationContinuationRequest> {
  const v = row(value), id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
  if (!exact(v, ["brainId", "storagePath", "streamId", "neuralActionId", "authorizationExecutionId", "ownerNonce", "intentSha256"]) ||
      ["brainId", "streamId"].some(key => typeof v[key] !== "string" || !id.test(v[key])) ||
      typeof v.storagePath !== "string" || !v.storagePath || v.storagePath.includes("\0") ||
      typeof v.neuralActionId !== "string" || !ACTION.test(v.neuralActionId) ||
      typeof v.authorizationExecutionId !== "string" || !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(v.authorizationExecutionId) ||
      typeof v.ownerNonce !== "string" || !ACTION.test(v.ownerNonce) ||
      typeof v.intentSha256 !== "string" || !SHA.test(v.intentSha256)) {
    throw new Error("Native media continuation lost its exact original retained target.");
  }
  return Object.freeze({ ...v }) as Readonly<InheritedImaginationContinuationRequest>;
}

export function checkedInheritedImaginationDelivery(value: unknown): InheritedImaginationDelivery {
  const v = row(value), id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
  if (!exact(v, ["format", "version", "brainId", "inheritedExecutionId", "turnId", "rootActionId", "sourceBrainId",
      "sourceTurnId", "sourceActionId", "intentSha256", "artifactSha256", "resultSha256", "authorizationExecutionId", "jobId", "artifactPath", "artifactBytes"]) ||
      v.format !== "omni-ultra-inherited-imagination-delivery" || v.version !== 1 ||
      ["brainId", "turnId", "sourceBrainId", "sourceTurnId", "jobId"].some(key => typeof v[key] !== "string" || !id.test(v[key])) ||
      ["inheritedExecutionId", "intentSha256", "artifactSha256", "resultSha256"].some(key => typeof v[key] !== "string" || !SHA.test(v[key])) ||
      ["rootActionId", "sourceActionId"].some(key => typeof v[key] !== "string" || !ACTION.test(v[key])) ||
      typeof v.authorizationExecutionId !== "string" || !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(v.authorizationExecutionId) ||
      !Number.isSafeInteger(v.artifactBytes) || v.artifactBytes < 1 || typeof v.artifactPath !== "string" ||
      ![".png", ".wav", ".mp4"].some(suffix => v.artifactPath === `artifacts/${v.artifactSha256}${suffix}`)) {
    throw new Error("Native imagination delivery lost its exact original committed target.");
  }
  return Object.freeze({ ...v }) as InheritedImaginationDelivery;
}

export function sameNativeImaginationDelivery(left: InheritedImaginationDelivery, right: InheritedImaginationDelivery): boolean {
  const a = checkedInheritedImaginationDelivery(left), b = checkedInheritedImaginationDelivery(right);
  return Object.keys(a).every(key => a[key as keyof InheritedImaginationDelivery] === b[key as keyof InheritedImaginationDelivery]);
}

export const checkedNativeImaginationDelivery = checkedInheritedImaginationDelivery;

export function checkedImaginationReference(value: unknown): Row {
  const v = row(value);
  if (!exact(v, ["sequence", "sourceRef", "sourceDigest", "rowDigest", "attentionEpoch", "recordedAt"]) ||
      !Number.isSafeInteger(v.sequence) || v.sequence < 1 || !Number.isSafeInteger(v.attentionEpoch) || v.attentionEpoch < 0 ||
      typeof v.sourceRef !== "string" || !v.sourceRef.startsWith("trace:") ||
      typeof v.recordedAt !== "string" || !v.recordedAt || v.recordedAt.includes("\0") ||
      typeof v.sourceDigest !== "string" || !SHA.test(v.sourceDigest) || typeof v.rowDigest !== "string" || !SHA.test(v.rowDigest)) {
    throw new Error("Native imagination lost its original exact ledger address.");
  }
  return v;
}

export function checkedImaginationArtifact(value: unknown): Row {
  const v = row(value);
  if (!exact(v, ["format", "version", "sourceActionId", "rootActionId", "intentSha256", "authorizationExecutionId", "path", "bytes", "sha256", "mimeType", "modality",
      "resultPath", "resultBytes", "resultSha256", "randomness"]) || v.format !== "omni-ultra-inherited-imagination-artifact" || v.version !== 1 ||
      typeof v.sourceActionId !== "string" || !ACTION.test(v.sourceActionId) || typeof v.rootActionId !== "string" || !ACTION.test(v.rootActionId) ||
      ["intentSha256", "sha256", "resultSha256"].some(key => typeof v[key] !== "string" || !SHA.test(v[key])) ||
      typeof v.authorizationExecutionId !== "string" || !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(v.authorizationExecutionId) ||
      !Number.isSafeInteger(v.bytes) || v.bytes < 1 || typeof v.path !== "string" || v.path.includes("\\") || v.path.includes("\0") ||
      !["image/png", "image/apng", "audio/wav", "video/mp4"].includes(v.mimeType) ||
      !["image", "audio", "video"].includes(v.modality) || v.modality === "image" && v.mimeType !== "image/png" ||
      v.modality === "audio" && v.mimeType !== "audio/wav" || v.modality === "video" && !["video/mp4", "image/apng"].includes(v.mimeType) ||
      !Number.isSafeInteger(v.resultBytes) || v.resultBytes < 1) throw new Error("Native imagination artifact has another closed source schema.");
  const parts = v.path.split("/");
  if (parts.length !== 5 || parts[0] !== "inherited-imagination" || !SHA.test(parts[1]!) || parts[2] !== v.rootActionId ||
      parts[3] !== "artifacts" || ![".png", ".wav", ".mp4"].some(suffix => parts[4] === v.sha256 + suffix)) {
    throw new Error("Native imagination artifact escaped its exact declared source path.");
  }
  if (v.resultPath !== parts.slice(0, 3).join("/") + "/result.json") throw new Error("Native imagination result escaped its exact immutable source file.");
  const random = row(v.randomness);
  if (!exact(random, ["home", "draws", "generators", "sha256"]) || random.home !== "cpu" ||
      !Number.isSafeInteger(random.draws) || random.draws < 0 || !Number.isSafeInteger(random.generators) || random.generators < 0 ||
      typeof random.sha256 !== "string" || !SHA.test(random.sha256)) throw new Error("Native imagination has another original random home.");
  return v;
}

export function checkedImaginationChoicePointer(value: unknown): Row {
  const v = row(value);
  if (!exact(v, ["fingerprint", "choiceSha256", "sourceRef"]) || typeof v.fingerprint !== "string" || !SHA.test(v.fingerprint) ||
      typeof v.choiceSha256 !== "string" || !SHA.test(v.choiceSha256)) throw new Error("Native imagination choice has another exact source pointer.");
  checkedImaginationReference(v.sourceRef);
  return v;
}

export function checkedImaginationIntentPointer(value: unknown): Row {
  const v = row(value);
  const fields = ["sourceActionId", "intentSha256", "sourceRef", "rootRef", "artifact"];
  if (!fields.every(key => Object.hasOwn(v, key)) || Object.keys(v).some(key => ![...fields, "participant", "attempt"].includes(key)) ||
      typeof v.sourceActionId !== "string" || !ACTION.test(v.sourceActionId) || typeof v.intentSha256 !== "string" || !SHA.test(v.intentSha256)) {
    throw new Error("Native imagination intent has another exact source pointer.");
  }
  checkedImaginationReference(v.sourceRef); checkedImaginationReference(v.rootRef);
  if (v.artifact !== null) {
    const artifact = checkedImaginationArtifact(v.artifact);
    if (artifact.sourceActionId !== v.sourceActionId || artifact.intentSha256 !== v.intentSha256) {
      throw new Error("Native imagination artifact changed its original selected intent.");
    }
  }
  if (v.participant !== undefined && v.participant !== null) {
    const participant = checkedUltraSelectedParticipant(v.participant);
    const sameReference = (a: Row, b: Row): boolean => ["sequence", "sourceRef", "sourceDigest", "rowDigest", "attentionEpoch", "recordedAt"]
      .every(key => a[key] === b[key]);
    if (participant.sourceActionId !== v.sourceActionId || participant.intentSha256 !== v.intentSha256 ||
        !sameReference(participant.sourceIntentRef, v.sourceRef) || !sameReference(participant.rootIntentRef, v.rootRef)) {
      throw new Error("Native participant data changed its original selected intent.");
    }
  }
  if (v.attempt !== undefined && v.attempt !== null) {
    const attempt = checkedImaginationAttemptPointer(v.attempt), record = attempt.record;
    const sameReference = (a: Row, b: Row): boolean => ["sequence", "sourceRef", "sourceDigest", "rowDigest", "attentionEpoch", "recordedAt"]
      .every(key => a[key] === b[key]);
    if (record.sourceActionId !== v.sourceActionId || record.intentSha256 !== v.intentSha256 ||
        !sameReference(record.sourceIntentRef, v.sourceRef) || !sameReference(record.rootIntentRef, v.rootRef) ||
        v.artifact !== null && (v.artifact.authorizationExecutionId !== record.authorizationExecutionId || v.artifact.rootActionId !== record.rootActionId)) {
      throw new Error("Native media attempt changed its original selected intent/authorship.");
    }
  }
  return v;
}

export function checkedImaginationAttemptPointer(value: unknown): Row {
  const v = row(value), record = row(v.record), id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
  const hash = (parts: string[]): string => createHash("sha256").update(JSON.stringify(parts), "utf8").digest("hex");
  if (!exact(v, ["record", "sourceRef", "rootRef"]) || !exact(record, ["format", "version", "rootBrainId", "rootExecutionId", "rootTurnId", "rootActionId",
      "sourceBrainId", "sourceTurnId", "sourceActionId", "intentSha256", "choiceSha256", "generationFamilySha256", "authorizationExecutionId",
      "authorizationIntentSha256", "operationId", "stage", "sourceIntentRef", "rootIntentRef"]) ||
      record.format !== "omni-ultra-inherited-imagination-attempt" || record.version !== 1 || record.stage !== "started" ||
      ["rootBrainId", "rootTurnId", "sourceBrainId", "sourceTurnId"].some(key => typeof record[key] !== "string" || !id.test(record[key])) ||
      ["rootActionId", "sourceActionId"].some(key => typeof record[key] !== "string" || !ACTION.test(record[key])) ||
      ["rootExecutionId", "intentSha256", "choiceSha256", "generationFamilySha256", "authorizationIntentSha256", "operationId"]
        .some(key => typeof record[key] !== "string" || !SHA.test(record[key])) ||
      typeof record.authorizationExecutionId !== "string" || !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(record.authorizationExecutionId) ||
      record.rootActionId !== hash(["inherited-new-effect-1", record.rootBrainId, record.rootExecutionId, record.sourceActionId]).slice(0, 32) ||
      record.operationId !== hash(["native-inherited-imagination-data-1", record.rootBrainId, record.rootExecutionId, record.rootActionId, record.authorizationExecutionId])) {
    throw new Error("Native media started-attempt has another closed original DATA correlation.");
  }
  for (const [field, action, kind] of [["sourceRef", record.sourceActionId, "attempt"], ["rootRef", record.rootActionId, "attempt"]]) {
    if (checkedImaginationReference(v[field!]).sourceRef !== `trace:ultra-inherited-imagination-${kind}:${action}`)
      throw new Error("Native media attempt lost its actual original ledger reference.");
  }
  for (const [field, action] of [["sourceIntentRef", record.sourceActionId], ["rootIntentRef", record.rootActionId]]) {
    if (checkedImaginationReference(record[field!]).sourceRef !== `trace:ultra-inherited-imagination-intent:${action}`)
      throw new Error("Native media attempt changed its original intent ledger author.");
  }
  return v; // Dormant DATA only; never a started-effect replay or current-parent permission.
}

export interface InheritedImaginationStorageData {
  format: "omni-ultra-native-media-storage-data";
  version: 1;
  operationId: string;
  intentSha256: string;
  ordinal: number;
  role: "canvas" | "encoded" | "artifact";
  state: "planned" | "reserved" | "bound" | "retired";
  logicalPath: string | null;
  retirement?: Readonly<{ format: "omni-ultra-native-media-retirement"; version: 1; kind: "operator-discard";
    executionId: string; intentSha256: string; targetSha256: string; discardNonce: string }>;
}

/** Portable DATA only. Current local grants and real file custody stay separate. */
export function checkedImaginationStorageData(value: unknown, attempt: unknown): Readonly<InheritedImaginationStorageData> {
  const v = row(value), record = checkedImaginationAttemptPointer(attempt).record;
  if (!exact(v, ["format", "version", "operationId", "intentSha256", "ordinal", "role", "state", "logicalPath", ...(v.retirement === undefined ? [] : ["retirement"])]) ||
      v.format !== "omni-ultra-native-media-storage-data" || v.version !== 1 ||
      v.operationId !== record.operationId || v.intentSha256 !== record.intentSha256 ||
      !Number.isSafeInteger(v.ordinal) || v.ordinal < 0 || !["canvas", "encoded", "artifact"].includes(v.role) ||
      !["planned", "reserved", "bound", "retired"].includes(v.state) ||
      v.logicalPath !== (v.role === "artifact" ? null : `intermediates/${v.ordinal}.activity`)) {
    throw new Error("Pending media storage DATA changed its original operation/logical address.");
  }
  if (v.retirement !== undefined) {
    const audit = row(v.retirement);
    if (v.state !== "retired" || !exact(audit, ["format", "version", "kind", "executionId", "intentSha256", "targetSha256", "discardNonce"]) ||
        audit.format !== "omni-ultra-native-media-retirement" || audit.version !== 1 || audit.kind !== "operator-discard" ||
        typeof audit.executionId !== "string" || !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(audit.executionId) ||
        typeof audit.intentSha256 !== "string" || !SHA.test(audit.intentSha256) || typeof audit.targetSha256 !== "string" || !SHA.test(audit.targetSha256) ||
        typeof audit.discardNonce !== "string" || !ACTION.test(audit.discardNonce)) throw new Error("Pending media retirement DATA has another actual explicit-discard correlation.");
  }
  return Object.freeze({ ...v }) as Readonly<InheritedImaginationStorageData>;
}

export interface InheritedImaginationNoBackingData {
  format: "omni-ultra-native-media-no-backing";
  version: 1;
  operationId: string;
  intentSha256: string;
  storageDataSha256: string;
  entries: ReadonlyArray<Readonly<{ ordinal: number; role: "canvas" | "encoded"; logicalPath: string }>>;
}

/** Snapshot DATA only: no old allocation, started/finished or execution permission. */
export function checkedImaginationNoBackingData(value: unknown, attempt: unknown,
  declarations: ReadonlyMap<number, Readonly<InheritedImaginationStorageData>>): Readonly<InheritedImaginationNoBackingData> {
  const v = row(value), record = checkedImaginationAttemptPointer(attempt).record;
  if (!exact(v, ["format", "version", "operationId", "intentSha256", "storageDataSha256", "entries"]) ||
      v.format !== "omni-ultra-native-media-no-backing" || v.version !== 1 || v.operationId !== record.operationId ||
      v.intentSha256 !== record.intentSha256 || typeof v.storageDataSha256 !== "string" || !SHA.test(v.storageDataSha256) ||
      !Array.isArray(v.entries) || !v.entries.length) throw new Error("Pending media no-backing DATA has another original snapshot schema.");
  let previous = -1;
  for (const item of v.entries) {
    const entry = row(item), original = declarations.get(entry.ordinal);
    if (!exact(entry, ["ordinal", "role", "logicalPath"]) || !Number.isSafeInteger(entry.ordinal) || entry.ordinal <= previous ||
        !original || original.role !== entry.role || !["canvas", "encoded"].includes(entry.role) || original.logicalPath !== entry.logicalPath)
      throw new Error("Pending media no-backing DATA changed its exact original logical descriptor.");
    previous = entry.ordinal;
  }
  return v as Readonly<InheritedImaginationNoBackingData>;
}

export function checkedUltraSelectedParticipant(value: unknown): Row {
  const v = row(value), id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
  const hash = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
  if (!exact(v, ["format", "version", "rootBrainId", "rootExecutionId", "rootTurnId", "sourceBrainId", "sourceTurnId",
      "sourceActionId", "rootActionId", "predictionRef", "predictionSha256", "intentSha256", "sourceIntentRef", "rootIntentRef",
      "sourceParent", "sourceMetadataSha256", "sourceConversation", "contributorAddresses"]) || v.format !== "omni-ultra-selected-participant-source" || v.version !== 1 ||
      ["rootBrainId", "rootTurnId", "sourceBrainId", "sourceTurnId"].some(key => typeof v[key] !== "string" || !id.test(v[key])) ||
      ["rootExecutionId", "predictionSha256", "intentSha256", "sourceMetadataSha256"].some(key => typeof v[key] !== "string" || !SHA.test(v[key])) ||
      ["sourceActionId", "rootActionId"].some(key => typeof v[key] !== "string" || !ACTION.test(v[key])) ||
      v.rootActionId !== hash(JSON.stringify(["inherited-new-effect-1", v.rootBrainId, v.rootExecutionId, v.sourceActionId])).slice(0, 32)) {
    throw new Error("Ultra selected participant has another closed original-source data schema.");
  }
  for (const [key, suffix] of [["predictionRef", `ultra-action-prediction:${v.sourceActionId}`],
    ["sourceIntentRef", `ultra-inherited-imagination-intent:${v.sourceActionId}`],
    ["rootIntentRef", `ultra-inherited-imagination-intent:${v.rootActionId}`]]) {
    if (checkedImaginationReference(v[key!]).sourceRef !== `trace:${suffix}`) throw new Error("Ultra participant changed its original trace author.");
  }
  const parent = row(v.sourceParent), pointer = ultraPointer(parent.pointer);
  if (!exact(parent, ["format", "version", "pointer", "metadataSha256"]) || parent.format !== "omni-ultra-complete-brain-state" ||
      parent.version !== 1 || typeof parent.metadataSha256 !== "string" || !SHA.test(parent.metadataSha256) ||
      pointer.owner !== "brain-ultra-complete:" + hash(v.sourceBrainId)) throw new Error("Ultra participant selected another original complete Parent.");
  const head = row(v.sourceConversation), counts = ["totalEntries", "messageCount", "actionCount", "traceCount", "attentionEpoch", "headSequence"];
  if (!exact(head, ["format", "formatVersion", ...counts, "headSha256"]) || head.format !== "omni-neural-conversation-ledger" || head.formatVersion !== 1 ||
      counts.some(key => !Number.isSafeInteger(head[key]) || head[key] < 0) || head.totalEntries !== head.headSequence ||
      head.messageCount + head.actionCount + head.traceCount !== head.totalEntries || typeof head.headSha256 !== "string" || !SHA.test(head.headSha256) ||
      [v.predictionRef, v.sourceIntentRef].some(ref => ref.sequence > head.headSequence || ref.attentionEpoch > head.attentionEpoch)) {
    throw new Error("Ultra participant original rows escaped their committed ledger head.");
  }
  if (!Array.isArray(v.contributorAddresses) || v.contributorAddresses.length < 1 ||
      v.contributorAddresses.some((address: unknown) => !Array.isArray(address) || address.length !== 2 ||
        address.some((part: unknown) => typeof part !== "string" || !part || part.includes("\0") || Buffer.byteLength(part, "utf8") > 4096)) ||
      new Set(v.contributorAddresses.map((address: string[]) => JSON.stringify(address))).size !== v.contributorAddresses.length) {
    throw new Error("Ultra participant lost its exact original qualified contributor addresses.");
  }
  return v; // DATA only. No PID/session/epoch, model, Source or live owner is restored.
}
