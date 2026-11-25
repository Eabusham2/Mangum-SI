import { constants as bufferConstants } from "node:buffer";
import { createHash } from "node:crypto";
import { HostReceiveRamLease } from "./sharedResourceRegistry";
import { checkedIdleOutputDelivery, sameIdleOutputDelivery, type IdleOutputDelivery } from "./idleOutputDelivery";

export const IDLE_OUTPUT_RECEIVE_METHOD = "idle_output_receive";
export const IDLE_OUTPUT_CHUNK_BYTES = 32768;
const format = "omni-idle-output-receive", identifier = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const digest = /^[a-f0-9]{64}$/, receiveIdentifier = /^[a-f0-9]{32}$/;
const object = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Idle receive needs a closed frame.");
  return value as Record<string, unknown>;
};
const exact = (value: Record<string, unknown>, names: readonly string[]): boolean =>
  Object.keys(value).sort().join(",") === [...names].sort().join(",");
const count = (value: unknown): value is number => Number.isSafeInteger(value) && Number(value) >= 0;
const common = ["format", "version", "phase", "requestId"];

export interface IdleOutputReceiveBegin {
  format: "omni-idle-output-receive"; version: 1; phase: "begin";
  requestId: string; delivery: IdleOutputDelivery; bodyBytes: number; bodyRawSha256: string;
}
export interface IdleOutputReceiveControl extends Omit<IdleOutputReceiveBegin, "phase"> {
  phase: "control"; receiveId: string; status: "ready" | "denied";
}

export function checkedIdleOutputReceiveBegin(value: unknown): IdleOutputReceiveBegin {
  const row = object(value);
  if (!exact(row, [...common, "delivery", "bodyBytes", "bodyRawSha256"]) || row.format !== format || row.version !== 1 ||
      row.phase !== "begin" || typeof row.requestId !== "string" || !identifier.test(row.requestId) ||
      !count(row.bodyBytes) || row.bodyBytes < 2 || typeof row.bodyRawSha256 !== "string" || !digest.test(row.bodyRawSha256))
    throw new Error("Idle receive changed its exact original RPC/body identity.");
  return Object.freeze({ ...row, delivery: Object.freeze(checkedIdleOutputDelivery(row.delivery)) }) as unknown as IdleOutputReceiveBegin;
}

/** Explicit platform admission, not a generation/output length limit. */
export function idleOutputReceiveForecast(bodyBytes: number): number {
  if (!count(bodyBytes) || bodyBytes < 2 || bodyBytes > bufferConstants.MAX_LENGTH || bodyBytes > bufferConstants.MAX_STRING_LENGTH)
    throw new Error("Exact idle output is retained in Worker; this Node platform cannot materialize its body as one Buffer/string.");
  // Dedicated bytes, UTF8 decoding, parsed object/string expansion and host
  // projection copies. This is a promise, never claimed actual allocation.
  const forecast = bodyBytes * 48 + 1024 * 1024;
  if (!Number.isSafeInteger(forecast)) throw new Error("Idle receive awaits an exactly representable allocation forecast.");
  return forecast;
}

/** Preserve Python's canonical float lexemes; do not JSON.stringify the result. */
function requireOriginalResultDigest(body: Buffer, delivery: IdleOutputDelivery): void {
  const canonicalTarget = JSON.stringify({ brainId: delivery.brainId, format: delivery.format, jobId: delivery.jobId,
    originalRequestId: delivery.originalRequestId, resultSha256: delivery.resultSha256, version: delivery.version });
  const tail = Buffer.from(`,"idleDelivery":${canonicalTarget}}`, "utf8");
  if (body.length <= tail.length || !body.subarray(body.length - tail.length).equals(tail) || body[0] !== 123 ||
      createHash("sha256").update(body.subarray(0, body.length - tail.length)).update("}").digest("hex") !== delivery.resultSha256)
    throw new Error("Idle receive changed the immutable original result/envelope digest.");
}

/** One issued receive; no full-text JS cache exists before its actual lease. */
export class AdmittedIdleOutputReceive {
  private body?: Buffer;
  private readonly hash = createHash("sha256");
  private offset = 0;
  private state: "receiving" | "complete" | "failed" | "retired" = "receiving";
  private result?: unknown;
  constructor(readonly begin: IdleOutputReceiveBegin, readonly receiveId: string, readonly lease: HostReceiveRamLease,
    private readonly requireOwner: () => void) {
    if (!(lease instanceof HostReceiveRamLease) || !receiveIdentifier.test(receiveId))
      throw new Error("Idle receive requires its actual host allocation and Main-issued identity.");
    this.begin = checkedIdleOutputReceiveBegin(begin);
    idleOutputReceiveForecast(this.begin.bodyBytes);
    if (lease.bodyBytes !== this.begin.bodyBytes) throw new Error("Idle body differs from its actual admitted backing size.");
    this.require();
    this.body = Buffer.allocUnsafeSlow(this.begin.bodyBytes);
    lease.bindBacking(this.body); this.require();
  }
  private require(): void { this.requireOwner(); this.lease.require(); }
  control(status: "ready" | "denied"): IdleOutputReceiveControl { return { ...this.begin, phase: "control", receiveId: this.receiveId, status }; }
  consume(value: unknown): { complete: false } | { complete: true; result: unknown } {
    const row = object(value);
    if (this.state !== "receiving" || row.format !== format || row.version !== 1 || row.requestId !== this.begin.requestId || row.receiveId !== this.receiveId)
      throw new Error("Idle receive frame has another actual pending source.");
    this.require();
    if (row.phase === "chunk") {
      if (!exact(row, [...common, "receiveId", "offset", "dataBase64"]) || row.offset !== this.offset ||
          typeof row.dataBase64 !== "string" || !row.dataBase64.length || row.dataBase64.length > Math.ceil(IDLE_OUTPUT_CHUNK_BYTES / 3) * 4 ||
          row.dataBase64.length % 4 || !/^[A-Za-z0-9+/]*={0,2}$/.test(row.dataBase64))
        throw new Error("Idle receive lost its bounded contiguous byte frame.");
      const chunk = Buffer.from(row.dataBase64, "base64");
      if (!chunk.length || chunk.length > IDLE_OUTPUT_CHUNK_BYTES || chunk.toString("base64") !== row.dataBase64 ||
          this.offset + chunk.length > this.begin.bodyBytes) throw new Error("Idle receive chunk exceeds its admitted original body.");
      chunk.copy(this.body!, this.offset); this.hash.update(chunk); this.offset += chunk.length;
      return { complete: false };
    }
    if (row.phase !== "end" || !exact(row, [...common, "receiveId", "bodyBytes", "bodyRawSha256"]) ||
        row.bodyBytes !== this.begin.bodyBytes || row.bodyRawSha256 !== this.begin.bodyRawSha256 ||
        this.offset !== this.begin.bodyBytes || this.hash.digest("hex") !== this.begin.bodyRawSha256)
      throw new Error("Idle receive did not finish its exact admitted body/hash.");
    requireOriginalResultDigest(this.body!, this.begin.delivery);
    const parsed: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(this.body!));
    if (!sameIdleOutputDelivery(checkedIdleOutputDelivery(object(parsed).idleDelivery), this.begin.delivery))
      throw new Error("Idle receive parsed another original result owner.");
    this.require(); this.result = parsed; this.state = "complete";
    return { complete: true, result: parsed };
  }
  fail(): void { if (this.state === "receiving") this.state = "failed"; }
  async endAllocationPhase(): Promise<void> {
    if (this.state === "retired") return;
    if (this.state === "receiving") throw new Error("A live idle receive cannot retire before its terminal frame.");
    await this.lease.endAllocationPhase();
    this.body = undefined; this.result = undefined; this.state = "retired";
  }
}
