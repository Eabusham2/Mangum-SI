import { createHash } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import type { InstanceResumeFrontier } from "../shared/instanceLifecycle";

const digest = /^[a-f0-9]{64}$/;
const identifier = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const row = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value)
  ? value as Record<string, unknown> : {};
const sha = (value: string) => createHash("sha256").update(value, "utf8").digest("hex");
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const recorderMimes = ["audio/webm", "audio/ogg", "audio/mp4"] as const;
type RecorderMime = typeof recorderMimes[number];

/** Preserve the original recorder bytes; normalize only known container labels. */
export function connectedMiniRecorderMime(mime: string): RecorderMime | undefined {
  if (mime === "audio/webm" || mime === "audio/ogg" || mime === "audio/mp4") return mime;
  const opus = /^(audio\/webm|audio\/ogg);\s*codecs=(?:opus|"opus")$/.exec(mime)?.[1];
  if (opus === "audio/webm" || opus === "audio/ogg") return opus;
  if (/^audio\/mp4;\s*codecs=(?:mp4a\.40\.2|"mp4a\.40\.2")$/.test(mime)) return "audio/mp4";
  return undefined;
}

export interface MiniConnectedRecorderAdmission {
  readonly mimeTypes: readonly RecorderMime[];
  readonly durationMs: number;
  readonly artifactSha256: string;
  readonly binarySha256: string;
}

export type MiniConnectedCapturePrevious = Readonly<{ checkpointId: string; manifestSha256: string; rootSha256: string; sampledTokens: number }>;

export function checkedMiniConnectedRecorderAdmission(value: unknown): MiniConnectedRecorderAdmission {
  const { mimeTypes, durationMs, artifactSha256, binarySha256 } = row(value);
  const allowedMime = (mime: unknown): mime is RecorderMime => recorderMimes.some(allowed => allowed === mime);
  if (Object.keys(row(value)).sort().join(",") !== "artifactSha256,binarySha256,durationMs,mimeTypes" ||
      !Array.isArray(mimeTypes) || !mimeTypes.length || mimeTypes.length > recorderMimes.length ||
      !mimeTypes.every(allowedMime) || new Set(mimeTypes).size !== mimeTypes.length ||
      typeof durationMs !== "number" || ![500, 750, 1000, 1500].includes(durationMs) ||
      typeof artifactSha256 !== "string" || !digest.test(artifactSha256) || typeof binarySha256 !== "string" || !digest.test(binarySha256))
    throw new Error("Connected Mini recorder has no exact same-session managed codec admission.");
  return Object.freeze({ mimeTypes: Object.freeze([...mimeTypes]), durationMs, artifactSha256, binarySha256 });
}

type PacketCoordinates = Readonly<{ sequence: number; captureRevision: number; timestampMs: number;
  packetSha256: string; permissionSha256: string; packetBytes: number }>;
type PinnedRecorder = Readonly<Omit<MiniConnectedRecorderAdmission, "mimeTypes"> & { mimeType: RecorderMime }>;

/** One private Main offer scoped to the original Chat wire; no raw media or permission is retained. */
export class MiniConnectedVisualPauseFlight {
  readonly packet: Readonly<PacketCoordinates & ({ modality: "image" | "video"; width: number; height: number }
    | { modality: "audio"; pinnedAudio: PinnedRecorder })>;
  readonly receiptId: string;
  readonly observationId: string;
  readonly previousSelection?: MiniConnectedCapturePrevious;
  #settle!: (pause: { frontier: InstanceResumeFrontier; rootSha256: string } | undefined) => void;
  #completion = new Promise<{ frontier: InstanceResumeFrontier; rootSha256: string } | undefined>(resolve => { this.#settle = resolve; });
  #finished = false;
  #markerVerified = false;

  constructor(readonly brainId: string, readonly sessionId: string, readonly turnId: string, readonly inputSha256: string,
    readonly requestId: string, params: Record<string, unknown>, recorded?: MiniConnectedRecorderAdmission,
    previous?: MiniConnectedCapturePrevious) {
    const { modality, mimeType, sequence, captureRevision, timestampMs, packetSha256, permissionSha256, dataBase64 } = params;
    const { width, height, observationControlId, burstIndex, burstCount, durationMs } = row(params.settings);
    if (![brainId, sessionId, turnId, requestId].every(value => identifier.test(value)) || !digest.test(inputSha256) ||
        !count(sequence) || !count(captureRevision) ||
        typeof timestampMs !== "number" || !Number.isFinite(timestampMs) || timestampMs < 0 ||
        typeof packetSha256 !== "string" || !digest.test(packetSha256) || typeof permissionSha256 !== "string" || !digest.test(permissionSha256) ||
        typeof dataBase64 !== "string" || dataBase64.length === 0 || dataBase64.length % 4 !== 0 ||
        observationControlId !== undefined || burstIndex !== undefined || burstCount !== undefined) {
      throw new Error("Connected Mini neural Chat accepts one ordinary authorized capture packet.");
    }
    const packetBytes = dataBase64.length / 4 * 3 - (dataBase64.endsWith("==") ? 2 : dataBase64.endsWith("=") ? 1 : 0);
    const coordinates = { sequence, captureRevision, timestampMs, packetSha256, permissionSha256, packetBytes };
    if (modality === "audio") {
      const normalized = typeof mimeType === "string" ? connectedMiniRecorderMime(mimeType) : undefined;
      if (!recorded || !normalized || normalized !== mimeType || !recorded.mimeTypes.includes(normalized) ||
          durationMs !== recorded.durationMs || width !== undefined || height !== undefined)
        throw new Error("Connected Mini neural Chat needs the original bounded encoded microphone clip and its current pinned codec.");
      const { artifactSha256, binarySha256 } = recorded;
      this.packet = Object.freeze({ ...coordinates, modality,
        pinnedAudio: Object.freeze({ mimeType: normalized, durationMs: recorded.durationMs, artifactSha256, binarySha256 }) });
    } else {
      if ((modality !== "image" && modality !== "video") || !["image/jpeg", "image/png", "image/webp"].includes(String(mimeType)) ||
          !count(width) || width === 0 || !count(height) || height === 0)
        throw new Error("Connected Mini neural Chat needs its original camera or screen frame.");
      this.packet = Object.freeze({ ...coordinates, modality, width, height });
    }
    this.receiptId = sha([`${this.mediaFormat}-v1`, brainId, sessionId, sequence, captureRevision].join("\0"));
    this.observationId = sha(["omni-live-sensory-v1", brainId, turnId, sessionId, sequence, captureRevision, packetSha256].join("\0"));
    if (previous !== undefined) {
      if (Object.keys(previous).sort().join(",") !== "checkpointId,manifestSha256,rootSha256,sampledTokens" ||
          !/^[a-f0-9]{32}$/.test(previous.checkpointId) || !digest.test(previous.manifestSha256) ||
          !digest.test(previous.rootSha256) || !count(previous.sampledTokens))
        throw new Error("Connected Mini warm capture has no exact original selected Resume.");
      this.previousSelection = Object.freeze({ ...previous });
    }
    Object.freeze(this);
  }

  get mediaFormat(): string { return this.packet.modality === "audio" ? "omni-mini-connected-live-audio" : "omni-mini-connected-live-visual"; }

  requireMarker(value: unknown): void {
    const { sequence, captureRevision, packetSha256 } = this.packet;
    const format = this.packet.modality === "audio" ? "omni-mini-connected-neural-audio-pause" : "omni-mini-connected-neural-visual-pause";
    if (!isDeepStrictEqual(value, { format, version: 1, requestId: this.requestId,
      sessionId: this.sessionId, sequence, captureRevision, packetSha256, receiptId: this.receiptId,
      ...(this.previousSelection === undefined ? {} : { previousSelection: this.previousSelection }) }))
      throw new Error("Connected Mini visual suspension is not the exact packet offered on the original Chat wire.");
    this.#markerVerified = true;
  }

  #frontier(value: unknown): value is InstanceResumeFrontier {
    const frontier = row(value);
    return frontier.turnId === this.turnId && frontier.inputSha256 === this.inputSha256 &&
      frontier.phase === "native-text-token-boundary" && frontier.exactSupportedResume === true &&
      typeof frontier.checkpointId === "string" && /^[a-f0-9]{32}$/.test(frontier.checkpointId) &&
      count(frontier.lastStreamSequence) && count(frontier.sampledTokens) && count(frontier.publishedTokens) &&
      frontier.publishedTokens <= frontier.sampledTokens && (this.previousSelection === undefined ||
        frontier.checkpointId !== this.previousSelection.checkpointId && frontier.sampledTokens > this.previousSelection.sampledTokens);
  }

  project(frontier: InstanceResumeFrontier, rootSha256: string): void {
    if (this.#finished || !this.#markerVerified || !this.#frontier(frontier) || !digest.test(rootSha256) || rootSha256 === this.previousSelection?.rootSha256)
      throw new Error("Connected Mini visual capture cannot replace an unrelated or retired paused turn.");
    this.#finished = true;
    this.#settle({ frontier: Object.freeze({ ...frontier }), rootSha256 });
  }

  abandon(): void {
    if (!this.#finished) { this.#finished = true; this.#settle(undefined); }
  }

  async requirePacket(value: unknown): Promise<void> {
    const proof = row(value);
    if (proof.format !== this.mediaFormat || proof.formatVersion !== 1 || proof.receiptId !== this.receiptId ||
        !isDeepStrictEqual(proof.pinnedAudio, this.packet.modality === "audio" ? this.packet.pinnedAudio : undefined) ||
        !isDeepStrictEqual(proof.previousSelection, this.previousSelection) ||
        proof.packetCommitted !== true || proof.replyConditioningUsed !== false || !this.#frontier(proof.suspendedChat) ||
        typeof proof.selectedRootSha256 !== "string" || !digest.test(proof.selectedRootSha256))
      throw new Error("Connected Mini returned no exact selected neural visual packet and paused reply.");
    const pause = await this.#completion;
    if (!pause || proof.selectedRootSha256 !== pause.rootSha256 || !isDeepStrictEqual(proof.suspendedChat, pause.frontier))
      throw new Error("Connected Mini visual packet did not select the original projected Pause boundary. It was not retried.");
  }
}
