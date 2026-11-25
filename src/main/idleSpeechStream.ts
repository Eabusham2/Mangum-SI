import { createHash, randomUUID } from "node:crypto";
import type { EngineEvent } from "./engineSupervisor";
import type { IdleSpeechPresentation, IdleSpeechStreamEvent } from "../shared/idleSpeechStream";

const id = /^[a-f0-9]{32}$/, sha = /^[a-f0-9]{64}$/;
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const object = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Idle stream needs a closed source record.");
  return value as Record<string, unknown>;
};
const exact = (value: Record<string, unknown>, fields: string[]): boolean =>
  Object.keys(value).sort().join(",") === [...fields].sort().join(",");
const text = (value: unknown, maximum: number): value is string => typeof value === "string" &&
  Buffer.byteLength(value, "utf8") <= maximum && Buffer.from(value, "utf8").toString("utf8") === value;
type Body<T> = T extends unknown ? Omit<T, "id" | "brainId" | "turnId" | "jobId" | "traceId" | "requestId" | "createdAt" | "promptFree"> : never;
const subscriptionKey = {}, subscriptions = new WeakSet<IdleSpeechSubscriptionOwner>();

/** Issued only in trusted main IPC from its actual sender object. */
export class IdleSpeechSubscriptionOwner {
  private active = true;
  private readonly controller = new AbortController();
  private readonly destroyed = (): void => this.close();
  constructor(key: object, readonly sender: { id: number; isDestroyed(): boolean;
    once?(event: "destroyed", listener: () => void): unknown; removeListener?(event: "destroyed", listener: () => void): unknown }, readonly brainId: string) {
    if (key !== subscriptionKey || !Number.isSafeInteger(sender.id) || sender.id < 1 || sender.isDestroyed())
      throw new Error("Idle presentation needs its actual renderer subscription.");
    subscriptions.add(this);
    sender.once?.("destroyed", this.destroyed);
  }
  require(brainId: string): void {
    if (!subscriptions.has(this) || !this.active || this.brainId !== brainId || this.sender.isDestroyed())
      throw new Error("Idle renderer subscription is no longer current.");
  }
  get signal(): AbortSignal { return this.controller.signal; }
  close(): void {
    if (!this.active) return;
    this.active = false;
    this.sender.removeListener?.("destroyed", this.destroyed);
    this.controller.abort(new Error("Idle renderer subscription changed."));
  }
}
export const createIdleSpeechSubscription = (sender: { id: number; isDestroyed(): boolean }, brainId: string): IdleSpeechSubscriptionOwner =>
  new IdleSpeechSubscriptionOwner(subscriptionKey, sender, brainId);

/** One actual request's bounded display verifier, never a parent/commit proof. */
export class IdleSpeechStreamRelay {
  private source?: { jobId: string; traceId: string; presentation: IdleSpeechPresentation };
  private prefix = createHash("sha256");
  private prefixOffset = 0;
  private prefixReady = false;
  constructor(readonly brainId: string, readonly requestId: string,
    private readonly publish?: (event: IdleSpeechStreamEvent) => void) {}

  private emit(event: Body<IdleSpeechStreamEvent>): void {
    if (!this.source) throw new Error("Idle stream has no actual source start.");
    const value = { ...event, id: randomUUID(), brainId: this.brainId, turnId: this.source.jobId,
      jobId: this.source.jobId, traceId: this.source.traceId, requestId: this.requestId,
      createdAt: new Date().toISOString(), promptFree: true } as IdleSpeechStreamEvent;
    // A closing renderer cannot change the fate of the actual neural work.
    try { this.publish?.(value); } catch (error) { console.warn("Idle stream subscriber failed", error); }
  }

  consume(event: EngineEvent): void {
    if (!["idle-speech-start", "idle-speech-prefix", "idle-speech-token"].includes(event.type) ||
        event.brainId !== this.brainId) return;
    const data = object(event.data);
    if (data.requestId !== this.requestId) return;
    if (typeof data.jobId !== "string" || !id.test(data.jobId) || event.streamId !== data.jobId ||
        typeof data.traceId !== "string" || !id.test(data.traceId)) throw new Error("Idle stream changed its exact original job/trace.");
    const common = ["requestId", "jobId", "traceId"];
    if (event.type === "idle-speech-start") {
      const presentation = object(data.presentation);
      if (!exact(data, [...common, "promptFree", "presentation"]) || data.promptFree !== true ||
          !exact(presentation, ["sequence", "utf8Bytes", "outputTokens", "sha256"]) ||
          !count(presentation.sequence) || !count(presentation.utf8Bytes) || !count(presentation.outputTokens) ||
          typeof presentation.sha256 !== "string" || !sha.test(presentation.sha256) ||
          presentation.utf8Bytes === 0 && presentation.sha256 !== createHash("sha256").digest("hex")) {
        throw new Error("Idle stream lost its exact saved presentation frontier.");
      }
      if (this.source && (this.source.jobId !== data.jobId || this.source.traceId !== data.traceId || !this.prefixReady ||
          this.source.presentation.sequence !== presentation.sequence || this.source.presentation.utf8Bytes !== presentation.utf8Bytes ||
          this.source.presentation.outputTokens !== presentation.outputTokens || this.prefix.copy().digest("hex") !== presentation.sha256))
        throw new Error("Idle reattachment changed its actual already-published source.");
      this.source = { jobId: data.jobId, traceId: data.traceId, presentation: { ...presentation } as unknown as IdleSpeechPresentation };
      this.prefix = createHash("sha256"); this.prefixOffset = 0;
      this.prefixReady = presentation.utf8Bytes === 0;
      this.emit({ type: "idle-speech-start", sequence: presentation.sequence, presentation: { ...this.source.presentation } });
      return;
    }
    const source = this.source;
    if (!source || source.jobId !== data.jobId || source.traceId !== data.traceId) throw new Error("Idle stream has another invocation source.");
    if (event.type === "idle-speech-prefix") {
      if (!exact(data, [...common, "sequence", "utf8Offset", "delta", "publishedUtf8Bytes", "prefixSha256", "complete"]) ||
          this.prefixReady || data.sequence !== source.presentation.sequence || data.utf8Offset !== this.prefixOffset ||
          !text(data.delta, 4096) || typeof data.complete !== "boolean" ||
          data.publishedUtf8Bytes !== source.presentation.utf8Bytes || data.prefixSha256 !== source.presentation.sha256 ||
          data.complete && data.delta !== "" || !data.complete && data.delta === "") throw new Error("Idle prefix reconstruction lost its bounded ordered source.");
      const bytes = Buffer.from(data.delta, "utf8");
      this.prefix.update(bytes); this.prefixOffset += bytes.length;
      if (this.prefixOffset > source.presentation.utf8Bytes) throw new Error("Idle prefix exceeds its actual published frontier.");
      if (data.complete) {
        if (this.prefixOffset !== source.presentation.utf8Bytes || this.prefix.copy().digest("hex") !== source.presentation.sha256)
          throw new Error("Idle prefix reconstruction checksum differs from its saved frontier.");
        this.prefixReady = true;
      }
      this.emit({ type: "idle-speech-prefix", sequence: source.presentation.sequence, utf8Offset: this.prefixOffset - bytes.length,
        delta: data.delta, publishedUtf8Bytes: source.presentation.utf8Bytes, prefixSha256: source.presentation.sha256, complete: data.complete });
      return;
    }
    if (!exact(data, [...common, "sequence", "utf8Offset", "delta", "outputTokens"]) || !this.prefixReady ||
        data.sequence !== source.presentation.sequence + 1 || data.utf8Offset !== source.presentation.utf8Bytes ||
        !text(data.delta, 65536) || data.delta === "" || !count(data.outputTokens) || data.outputTokens <= source.presentation.outputTokens)
      throw new Error("Idle sampled output lost its exact ordered UTF8 frontier.");
    const utf8Offset = source.presentation.utf8Bytes;
    this.prefix.update(Buffer.from(data.delta, "utf8"));
    source.presentation = { ...source.presentation, sequence: source.presentation.sequence + 1,
      utf8Bytes: source.presentation.utf8Bytes + Buffer.byteLength(data.delta, "utf8"), outputTokens: data.outputTokens };
    this.emit({ type: "idle-speech-token", sequence: source.presentation.sequence,
      utf8Offset, delta: data.delta, outputTokens: data.outputTokens });
  }

  finish(state: "complete" | "steered" | "paused" | "failed", durable?: boolean): void {
    if (!this.source) return;
    this.emit({ type: "idle-speech-state", sequence: this.source.presentation.sequence, state,
      ...(durable === undefined ? {} : { durable }) });
  }

  requireSavedProjection(found: boolean): void {
    if (found ? !this.source || !this.prefixReady : this.source !== undefined)
      throw new Error("Idle saved presentation did not finish its exact verified source projection.");
  }
}
