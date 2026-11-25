/** Main/worker warm handoff envelopes. A requested flag is never a commit. */
export type IdleSpeechTarget =
  | { kind: "active-request"; requestId: string }
  | { kind: "paused-job"; jobId: string; traceId: string; checkpointId: string; bindingId: string };

export interface IdleSpeechSteer {
  format: "omni-idle-speech-steer";
  version: 1;
  brainId: string;
  controlId: string;
  successorTurnId: string;
  inputSha256: string;
  target: IdleSpeechTarget;
}

export interface IdleSpeechSteerAck extends Omit<IdleSpeechSteer, "format"> {
  format: "omni-idle-speech-steer-ack";
  status: "requested";
}

export interface IdleHandoffStatusQuery {
  brainId: string;
  successorTurnId: string;
  inputSha256: string;
  control?: IdleSpeechSteer;
}
export type IdleHandoffStatus = {
  format: "omni-idle-handoff-status";
  version: 1;
  brainId: string;
  successorTurnId: string;
  inputSha256: string;
} & ({ found: false } | { found: true; control: IdleSpeechSteer; receipt: IdleHandoffReceipt });

export type IdleHandoffReceipt = {
  format: "omni-idle-speech-handoff" | "omni-idle-cognition-handoff";
  version: 1;
  brainId: string;
  controlId: string;
  successorTurnId: string;
  inputSha256: string;
  traceId: string;
  committed: true;
  promptFree: true;
  cognitionRepeated: false;
  parentMetadataSha256: string;
} & ({ format: "omni-idle-speech-handoff"; status: "steered"; jobId: string;
  prefixMessageId: string | null; generatedTokens: number; publishedUtf8Bytes: number; prefixSha256: string }
  | { format: "omni-idle-cognition-handoff"; status: "safe-handoff"; requestId: string });

export class IdleSpeechOwnerUnavailableError extends Error {
  constructor() { super("Idle handoff requires the exact existing prompt-free request owner; no replacement was started."); }
}

const identity = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const id = /^[a-f0-9]{32}$/, sha = /^[a-f0-9]{64}$/;
const matches = (value: unknown, pattern: RegExp): value is string => typeof value === "string" && pattern.test(value);
const record = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Idle handoff requires a closed envelope.");
  return value as Record<string, unknown>;
};
const exact = (row: Record<string, unknown>, fields: readonly string[]): boolean =>
  Object.keys(row).sort().join(",") === [...fields].sort().join(",");

export function checkedIdleSpeechSteer(value: unknown): IdleSpeechSteer {
  const row = record(value), target = record(row.target);
  if (!exact(row, ["format", "version", "brainId", "controlId", "successorTurnId", "inputSha256", "target"]) ||
      row.format !== "omni-idle-speech-steer" || row.version !== 1 || !matches(row.brainId, identity) ||
      !matches(row.controlId, id) || !matches(row.successorTurnId, identity) || !matches(row.inputSha256, sha)) {
    throw new Error("Idle handoff lost its main-owned successor identity.");
  }
  if (target.kind === "active-request") {
    if (!exact(target, ["kind", "requestId"]) || !matches(target.requestId, identity)) throw new Error("Idle handoff needs its exact active request.");
  } else if (target.kind === "paused-job") {
    if (!exact(target, ["kind", "jobId", "traceId", "checkpointId", "bindingId"]) ||
        !matches(target.jobId, id) || !matches(target.traceId, id) || !matches(target.checkpointId, id) || !matches(target.bindingId, sha)) {
      throw new Error("Idle handoff needs its exact saved job frontier.");
    }
  } else throw new Error("Idle handoff has an unsupported source target.");
  // Own a frozen copy: callers cannot change an outstanding control's target.
  return Object.freeze({ ...row, target: Object.freeze({ ...target }) }) as unknown as IdleSpeechSteer;
}

export function checkedIdleSpeechSteerAck(value: unknown, control: IdleSpeechSteer): IdleSpeechSteerAck {
  const row = record(value);
  if (!exact(row, ["format", "version", "brainId", "controlId", "successorTurnId", "inputSha256", "target", "status"]) ||
      row.format !== "omni-idle-speech-steer-ack" || row.status !== "requested") throw new Error("Idle handoff did not acknowledge the exact requested direction.");
  const { status: _status, format: _format, ...direction } = row;
  const checked = checkedIdleSpeechSteer({ ...direction, format: "omni-idle-speech-steer" });
  if (checked.brainId !== control.brainId || checked.controlId !== control.controlId ||
      checked.successorTurnId !== control.successorTurnId || checked.inputSha256 !== control.inputSha256 ||
      Object.entries(control.target).some(([key, value]) => (checked.target as unknown as Record<string, unknown>)[key] !== value) ||
      Object.keys(checked.target).length !== Object.keys(control.target).length) {
    throw new Error("Idle handoff acknowledgement belongs to another source or successor.");
  }
  return Object.freeze({ ...checked, format: "omni-idle-speech-steer-ack", status: "requested" });
}

export function checkedIdleHandoffReceipt(value: unknown, control: IdleSpeechSteer): IdleHandoffReceipt {
  const row = record(value), common = ["format", "version", "brainId", "controlId", "successorTurnId", "inputSha256",
    "traceId", "status", "committed", "promptFree", "cognitionRepeated", "parentMetadataSha256"];
  if (row.version !== 1 || row.brainId !== control.brainId || row.controlId !== control.controlId ||
      row.successorTurnId !== control.successorTurnId || row.inputSha256 !== control.inputSha256 || !matches(row.traceId, id) ||
      row.committed !== true || row.promptFree !== true || row.cognitionRepeated !== false || !matches(row.parentMetadataSha256, sha)) {
    throw new Error("Idle handoff has no exact committed successor receipt.");
  }
  if (row.format === "omni-idle-speech-handoff") {
    if (!exact(row, [...common, "jobId", "prefixMessageId", "generatedTokens", "publishedUtf8Bytes", "prefixSha256"]) ||
        row.status !== "steered" || !matches(row.jobId, id) || !matches(row.prefixSha256, sha) ||
        !Number.isSafeInteger(row.generatedTokens) || Number(row.generatedTokens) < 0 ||
        !Number.isSafeInteger(row.publishedUtf8Bytes) || Number(row.publishedUtf8Bytes) < 0 ||
        (row.publishedUtf8Bytes === 0 ? row.prefixMessageId !== null : row.prefixMessageId !== row.jobId) ||
        (row.publishedUtf8Bytes === 0 && row.prefixSha256 !== "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") ||
        (Number(row.publishedUtf8Bytes) > 0 && Number(row.generatedTokens) < 1) ||
        control.target.kind === "paused-job" && (row.jobId !== control.target.jobId || row.traceId !== control.target.traceId)) {
      throw new Error("Idle handoff lost its exact retained speech prefix.");
    }
  } else if (row.format === "omni-idle-cognition-handoff") {
    if (!exact(row, [...common, "requestId"]) || row.status !== "safe-handoff" ||
        control.target.kind !== "active-request" || row.requestId !== control.target.requestId) {
      throw new Error("Idle cognition handoff belongs to another actual pass.");
    }
  } else throw new Error("Idle handoff has an unsupported receipt format.");
  return Object.freeze({ ...row }) as IdleHandoffReceipt;
}

export function checkedIdleHandoffStatusQuery(value: unknown): IdleHandoffStatusQuery {
  const row = record(value), fields = ["brainId", "successorTurnId", "inputSha256"];
  if (row.control !== undefined) fields.push("control");
  if (!exact(row, fields) || !matches(row.brainId, identity) || !matches(row.successorTurnId, identity) || !matches(row.inputSha256, sha)) {
    throw new Error("Idle handoff lookup needs the exact original human delivery identity.");
  }
  const control = row.control === undefined ? undefined : checkedIdleSpeechSteer(row.control);
  if (control && (control.brainId !== row.brainId || control.successorTurnId !== row.successorTurnId || control.inputSha256 !== row.inputSha256)) {
    throw new Error("Idle handoff lookup cannot adopt another human delivery.");
  }
  return Object.freeze({ brainId: row.brainId, successorTurnId: row.successorTurnId, inputSha256: row.inputSha256,
    ...(control ? { control } : {}) });
}

export function checkedIdleHandoffStatus(value: unknown, query: IdleHandoffStatusQuery): IdleHandoffStatus {
  query = checkedIdleHandoffStatusQuery(query);
  const row = record(value), fields = ["format", "version", "brainId", "successorTurnId", "inputSha256", "found"];
  if (row.found === true) fields.push("control", "receipt");
  if (!exact(row, fields) || row.format !== "omni-idle-handoff-status" || row.version !== 1 ||
      row.brainId !== query.brainId || row.successorTurnId !== query.successorTurnId || row.inputSha256 !== query.inputSha256 ||
      typeof row.found !== "boolean") throw new Error("Idle handoff lookup lost its exact original delivery.");
  if (!row.found) return Object.freeze({ ...row }) as IdleHandoffStatus;
  const control = checkedIdleSpeechSteer(row.control);
  if (control.brainId !== query.brainId || control.successorTurnId !== query.successorTurnId || control.inputSha256 !== query.inputSha256) {
    throw new Error("Idle handoff lookup returned another delivery's receipt.");
  }
  if (query.control) checkedIdleSpeechSteerAck({ ...control, format: "omni-idle-speech-steer-ack", status: "requested" }, query.control);
  return Object.freeze({ ...row, control, receipt: checkedIdleHandoffReceipt(row.receipt, control) }) as IdleHandoffStatus;
}
