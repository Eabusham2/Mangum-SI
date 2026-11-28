import { describe, expect, it } from "vitest";
import { createHash } from "node:crypto";
import { MiniConnectedVisualPauseFlight, connectedMiniRecorderMime, checkedMiniConnectedRecorderAdmission } from "../src/main/miniConnectedVisualPause";
import type { InstanceResumeFrontier } from "../src/shared/instanceLifecycle";

const packet = { modality: "video", mimeType: "image/jpeg", sequence: 3, captureRevision: 2, timestampMs: 250,
  packetSha256: "a".repeat(64), permissionSha256: "b".repeat(64), dataBase64: "YWJj", settings: { width: 8, height: 8 } };
const frontier: InstanceResumeFrontier = { checkpointId: "c".repeat(32), turnId: "original-turn", inputSha256: "d".repeat(64),
  lastStreamSequence: 8, sampledTokens: 5, publishedTokens: 4, phase: "native-text-token-boundary", exactSupportedResume: true };
const rootSha256 = "e".repeat(64);
const receiptId = createHash("sha256").update(["omni-mini-connected-live-visual-v1", "brain", "session", 3, 2].join("\0")).digest("hex");
const marker = { format: "omni-mini-connected-neural-visual-pause", version: 1, requestId: "native-wire", sessionId: "session",
  sequence: 3, captureRevision: 2, packetSha256: packet.packetSha256, receiptId };
const ack = { format: "omni-mini-connected-live-visual", formatVersion: 1, packetCommitted: true, replyConditioningUsed: false,
  receiptId, selectedRootSha256: rootSha256, suspendedChat: frontier };
const offer = () => new MiniConnectedVisualPauseFlight("brain", "session", frontier.turnId, frontier.inputSha256, "native-wire", packet);

describe("Connected Mini neural visual pause handshake", () => {
  it("only releases the packet ACK after the original pause was projected", async () => {
    const flight = offer();
    flight.requireMarker(marker);
    let delivered = false;
    const waiting = flight.requirePacket(ack).then(() => { delivered = true; });
    await Promise.resolve();
    expect(delivered).toBe(false);
    flight.project(frontier, rootSha256);
    await waiting;
    expect(delivered).toBe(true);
  });

  it("rejects a receipt from a different wire, revision, or paused cursor", async () => {
    const flight = offer();
    expect(() => flight.requireMarker({ ...marker, requestId: "second-native-wire" })).toThrow();
    expect(() => flight.requireMarker({ ...marker, captureRevision: 4 })).toThrow();
    expect(() => flight.project(frontier, rootSha256)).toThrow();
    flight.requireMarker(marker);
    flight.project(frontier, rootSha256);
    await expect(flight.requirePacket({ ...ack, suspendedChat: { ...frontier, sampledTokens: 6 } })).rejects.toThrow();
  });

  it("never treats an unselected frame as conditioned or replays a cancelled offer", async () => {
    const flight = offer();
    await expect(flight.requirePacket({ ...ack, packetCommitted: false })).rejects.toThrow();
    await expect(flight.requirePacket({ ...ack, replyConditioningUsed: true })).rejects.toThrow();
    flight.abandon();
    await expect(flight.requirePacket(ack)).rejects.toThrow();
    expect(() => flight.project(frontier, rootSha256)).toThrow();
  });

  it("binds an actual microphone pause to its same-session pinned codec and exact clip", async () => {
    const audio = { ...packet, modality: "audio", mimeType: "audio/webm", settings: { durationMs: 750 } };
    const identity = { artifactSha256: "1".repeat(64), binarySha256: "2".repeat(64) };
    const recorded = checkedMiniConnectedRecorderAdmission({ mimeTypes: ["audio/webm"], durationMs: 750, ...identity });
    expect(() => new MiniConnectedVisualPauseFlight("brain", "session", frontier.turnId, frontier.inputSha256, "native-wire", audio)).toThrow();
    expect(() => new MiniConnectedVisualPauseFlight("brain", "session", frontier.turnId, frontier.inputSha256, "native-wire",
      { ...audio, settings: { durationMs: 1000 } }, recorded)).toThrow();
    const flight = new MiniConnectedVisualPauseFlight("brain", "session", frontier.turnId, frontier.inputSha256, "native-wire", audio, recorded);
    const audioReceiptId = createHash("sha256").update(["omni-mini-connected-live-audio-v1", "brain", "session", 3, 2].join("\0")).digest("hex");
    const pause = { ...marker, format: "omni-mini-connected-neural-audio-pause", receiptId: audioReceiptId };
    const proof = { ...ack, format: "omni-mini-connected-live-audio", receiptId: audioReceiptId,
      pinnedAudio: { mimeType: "audio/webm", durationMs: 750, ...identity } };
    expect(() => flight.requireMarker({ ...pause, format: marker.format })).toThrow();
    flight.requireMarker(pause);
    flight.project(frontier, rootSha256);
    await expect(flight.requirePacket({ ...proof, pinnedAudio: { ...proof.pinnedAudio, binarySha256: "3".repeat(64) } })).rejects.toThrow();
    await expect(flight.requirePacket(proof)).resolves.toBeUndefined();
  });

  it("canonicalizes only known browser recorder labels, not alternate codecs or PCM", () => {
    expect(connectedMiniRecorderMime("audio/webm;codecs=opus")).toBe("audio/webm");
    expect(connectedMiniRecorderMime("audio/ogg; codecs=\"opus\"")).toBe("audio/ogg");
    expect(connectedMiniRecorderMime("audio/mp4;codecs=mp4a.40.2")).toBe("audio/mp4");
    expect(connectedMiniRecorderMime("audio/webm;codecs=vp9")).toBeUndefined();
    expect(connectedMiniRecorderMime("audio/x-pcm-s16le")).toBeUndefined();
  });

  it("re-pauses only an advancing continuation of the same original selected checkpoint", async () => {
    const previousSelection = { checkpointId: "f".repeat(32), manifestSha256: "1".repeat(64), rootSha256: "2".repeat(64), sampledTokens: 4 };
    const flight = new MiniConnectedVisualPauseFlight("brain", "session", frontier.turnId, frontier.inputSha256,
      "native-wire", packet, undefined, previousSelection);
    expect(() => flight.requireMarker(marker)).toThrow();
    expect(() => flight.requireMarker({ ...marker, previousSelection: { ...previousSelection, manifestSha256: "3".repeat(64) } })).toThrow();
    flight.requireMarker({ ...marker, previousSelection });
    expect(() => flight.project({ ...frontier, checkpointId: previousSelection.checkpointId }, rootSha256)).toThrow();
    expect(() => flight.project({ ...frontier, sampledTokens: 4 }, rootSha256)).toThrow();
    expect(() => flight.project(frontier, previousSelection.rootSha256)).toThrow();
    flight.project(frontier, rootSha256);
    await expect(flight.requirePacket(ack)).rejects.toThrow();
    await expect(flight.requirePacket({ ...ack, previousSelection })).resolves.toBeUndefined();
  });
});
