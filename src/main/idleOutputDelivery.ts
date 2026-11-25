import { EngineRequestError } from "./engineSupervisor";

export interface IdleOutputDelivery {
  format: "omni-idle-speech-result-delivery";
  version: 1;
  brainId: string;
  originalRequestId: string;
  jobId: string;
  resultSha256: string;
}
const id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const object = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Idle delivery needs its exact source record.");
  return value as Record<string, unknown>;
};
const keys = (value: Record<string, unknown>, names: string[]): boolean =>
  Object.keys(value).sort().join(",") === names.sort().join(",");
const fields = ["format", "version", "brainId", "originalRequestId", "jobId", "resultSha256"];
export function checkedIdleOutputDelivery(value: unknown, brainId?: string): IdleOutputDelivery {
  const row = object(value);
  if (!keys(row, [...fields]) || row.format !== "omni-idle-speech-result-delivery" || row.version !== 1 ||
      typeof row.brainId !== "string" || !id.test(row.brainId) || brainId !== undefined && row.brainId !== brainId ||
      typeof row.originalRequestId !== "string" || !id.test(row.originalRequestId) ||
      typeof row.jobId !== "string" || !/^[a-f0-9]{32}$/.test(row.jobId) ||
      typeof row.resultSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.resultSha256))
    throw new Error("Idle delivery changed its original request/job/digest.");
  return { ...row } as unknown as IdleOutputDelivery;
}
export const sameIdleOutputDelivery = (left: IdleOutputDelivery, right: IdleOutputDelivery): boolean =>
  fields.every(key => left[key as keyof IdleOutputDelivery] === right[key as keyof IdleOutputDelivery]);

export function checkedIdleOutputRetry(value: unknown, expected: IdleOutputDelivery): unknown {
  const row = object(value);
  if (!keys(row, [...fields, "result"]) || row.format !== "omni-idle-speech-result-delivery-ack")
    throw new Error("Idle retry has no exact original result acknowledgement.");
  const { result, ...target } = row;
  const actual = checkedIdleOutputDelivery({ ...target, format: "omni-idle-speech-result-delivery" });
  if (!sameIdleOutputDelivery(actual, expected) || !sameIdleOutputDelivery(checkedIdleOutputDelivery(object(result).idleDelivery), expected))
    throw new Error("Idle retry returned another original result.");
  return result;
}
export function checkedIdleOutputReceipt(value: unknown, expected: IdleOutputDelivery): void {
  const row = object(value);
  if (!keys(row, [...fields, "retired"]) || row.format !== "omni-idle-speech-result-receipt-ack" || row.retired !== true)
    throw new Error("Idle result has no actual host receipt acknowledgement.");
  const { retired: _retired, ...target } = row;
  if (!sameIdleOutputDelivery(checkedIdleOutputDelivery({ ...target, format: "omni-idle-speech-result-delivery" }), expected))
    throw new Error("Idle host receipt acknowledged another result.");
}
export function pendingIdleOutputDelivery(error: unknown, brainId: string): IdleOutputDelivery | undefined {
  if (!(error instanceof EngineRequestError) || error.code !== -32021) return;
  const data = error.data;
  if (!data || typeof data !== "object" || Array.isArray(data)) return;
  const row = data as Record<string, unknown>;
  if (!keys(row, ["outputDeliveryPending", "recoverable", "sourcePreserved", "committed", "cognitionRepeated", "delivery"]) ||
      row.outputDeliveryPending !== true || row.recoverable !== true || row.sourcePreserved !== true ||
      row.committed !== true || row.cognitionRepeated !== false) return;
  return checkedIdleOutputDelivery(row.delivery, brainId);
}
