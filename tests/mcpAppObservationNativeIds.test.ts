import { describe, expect, it } from "vitest";
import fixture from "./fixtures/native-app-opaque-head.json";
import type { McpAppObservationArtifact } from "../src/shared/mcpAppArtifacts";
import {
  type NativeAppObservationFrontier,
  type NativeAppObservationHead,
  EMPTY_NATIVE_APP_OBSERVATION_FRONTIER
} from "../src/shared/nativeAppObservation";
import { nativeAppObservationFrontierSha256, nativeAppObservationRawSha256 } from "../src/main/nativeAppObservation";
import { checkedAppObservationFrontier, checkedAppObservationResult } from "../src/main/mcpAppObservationReceipt";
import { validateMcpAppArtifact } from "../src/main/mcpAppArtifacts";

/** Current native/host ID grammar. No Worker, neural constructor or Load. */
const retained = fixture.frontier as NativeAppObservationFrontier;
const uuid = "11111111-1111-4111-8111-111111111111";
function envelope(streamId: unknown): NativeAppObservationFrontier {
  const head = { ...retained.head, streamId } as NativeAppObservationHead;
  return { ...retained, head, frontierSha256: nativeAppObservationFrontierSha256(head) };
}
const artifact: McpAppObservationArtifact = { format: "omni-mcp-app-observation", version: 1, id: uuid, artifactId: uuid,
  captureSha256: "c".repeat(64), source: { brainId: retained.brainId, serverId: "owned-source", serverLabel: "Owned source", endpoint: "fixture:owned" },
  observedAt: "2026-10-13T12:00:00.000Z", reviewId: uuid, method: "ui/update-model-context",
  content: { sha256: retained.head!.dataSha256, bytes: 1, mimeType: "application/json" }, streamId: uuid, ordinal: 1, previousSha256: "0".repeat(64), untrusted: true };

describe("current native App frontier bounded opaque stream IDs", () => {
  it("accepts the actual retained native head/hash without rewriting its opaque app-stream identity", () => {
    expect(nativeAppObservationFrontierSha256(retained.head)).toBe(retained.frontierSha256);
    expect(checkedAppObservationFrontier(retained, retained.brainId)).toBe(retained);
    expect(retained.head!.streamId).toBe("app-stream");
  });
  it("accepts the actual inherited root ID only as a current native grammar fixture, not an App producer claim", () => {
    const id = fixture.inheritedGrammarExample.value;
    expect(id).toBe("ancestral-50bcb3baad27d8fdee107612a3fb17cf896769d9ac20dd2226b69e8619b6de5b");
    expect(fixture.inheritedGrammarExample.scope).toContain("do not inherit");
    const value = envelope(id); expect(checkedAppObservationFrontier(value, retained.brainId).head!.streamId).toBe(id);
  });
  it("uses true full-match ASCII native bounds, not JS dollar or String coercion", () => {
    for (const id of [undefined, null, 123, ["app-stream"], {}, "", "-first", ".first", "_first", "bad/path", "bad space",
      "valid\n", "valid\r", "valid\r\n", "valid\u2028", "valid\0", "é-first", "a".repeat(129)])
      expect(() => checkedAppObservationFrontier(envelope(id), retained.brainId), `rejected ${String(id)}`).toThrow(/invalid committed head/);
    for (const id of ["a", "0", "a".repeat(128), "Native_09.part-two", uuid]) expect(checkedAppObservationFrontier(envelope(id), retained.brainId).head!.streamId).toBe(id);
  });
  it("retains exact owner, native hash and reviewed record/CAS binding after the grammar fix", () => {
    expect(() => checkedAppObservationFrontier(retained, "another-brain")).toThrow(/another instance/);
    expect(() => checkedAppObservationFrontier({ ...retained, head: { ...retained.head!, streamId: "other-valid-stream" } }, retained.brainId)).toThrow(/checksum/);
    const value = envelope(uuid), result = { ...value, duplicate: false };
    expect(checkedAppObservationResult(result, retained.brainId, artifact, value.head!.recordSha256, "observe", value.head!.baseFrontierSha256)).toBe(result);
    expect(() => checkedAppObservationResult(result, retained.brainId, { ...artifact, streamId: "another-reviewed-stream" }, value.head!.recordSha256, "observe", value.head!.baseFrontierSha256)).toThrow(/exact reviewed/);
    expect(() => checkedAppObservationResult(result, retained.brainId, artifact, "f".repeat(64), "observe", value.head!.baseFrontierSha256)).toThrow(/exact reviewed/);
    expect(() => checkedAppObservationResult(result, retained.brainId, artifact, value.head!.recordSha256, "observe", "f".repeat(64))).toThrow(/exact reviewed/);
  });
  it("does not change any queued artifact, review, observation or stream UUID requirement", () => {
    expect(validateMcpAppArtifact(artifact)).toBe(artifact);
    for (const field of ["artifactId", "id", "reviewId", "streamId"])
      expect(() => validateMcpAppArtifact({ ...artifact, [field]: fixture.inheritedGrammarExample.value }), field).toThrow(/Invalid inert|invalid task/);
  });
});

const head: NativeAppObservationHead = {
  format: "omni-native-app-observation-head", version: 1,
  streamId: "11111111-1111-1111-1111-111111111111", ordinal: 1,
  recordSha256: "a".repeat(64), dataSha256: "b".repeat(64), previousSha256: "0".repeat(64),
  baseFrontierSha256: "0".repeat(64), disposition: "observe", state: "observed",
  committedAt: "2026-10-11T12:00:00.000Z",
  learning: { kind: "experience", source: "mcp-app", sourceLabel: "reviewed-mcp-app:fixture/é",
    steps: 0, experienceCountBefore: 7, experienceCountAfter: 8, assemblyId: "assembly-one",
    afterimageId: "scratch-one", textSha256: "c".repeat(64), textBytes: 4 },
};

describe("native App observation exact-byte and frontier hashes", () => {
  it("matches the Python ordered UTF-8 frontier fixture", () => {
    expect(nativeAppObservationFrontierSha256(head)).toBe("e813400ad7d41e20608351a49e89dbade292bb54dd663451731097e6daf3257e");
    expect(nativeAppObservationFrontierSha256(null)).toBe(EMPTY_NATIVE_APP_OBSERVATION_FRONTIER);
  });
  it("does not normalize reviewed JSON bytes or source state", () => {
    expect(nativeAppObservationRawSha256('{"a":1}')).not.toBe(nativeAppObservationRawSha256('{ "a":1 }'));
    expect(nativeAppObservationFrontierSha256({ ...head, disposition: "superseded",
      state: "advanced-without-observation", learning: null })).not.toBe(nativeAppObservationFrontierSha256(head));
    expect(nativeAppObservationFrontierSha256({ ...head, learning: { ...head.learning!, afterimageId: "scratch-two" } }))
      .not.toBe(nativeAppObservationFrontierSha256(head));
  });
  it("rejects unpaired Unicode before cross-process hashing", () => {
    expect(() => nativeAppObservationRawSha256("\ud800")).toThrow(/UTF-8/);
    expect(() => nativeAppObservationRawSha256("\udc00")).toThrow(/UTF-8/);
  });
  it("matches the Python conditional content-head hash without changing text heads", () => {
    const hash = "d".repeat(64), order = "e".repeat(64);
    const mediaHead: NativeAppObservationHead = { ...head,
      learning: { ...head.learning!, textBytes: 0, textSha256: nativeAppObservationRawSha256("") },
      content: { summary: { format: "omni-native-app-content-summary", version: 1, blockCount: 1,
        textBlocks: 0, resourceTextBlocks: 0, referenceBlocks: 0, structuredBlocks: 0, imageBlocks: 1, audioBlocks: 0,
        decodedWindows: 1, imageFrames: 1, audioModelSamples: 0, sourceMediaBytes: 5,
        orderedInputSha256: order, wholeInputTraversed: true, nativeSensory: true },
      audit: { format: "omni-native-app-observation-audit", version: 1, path: `app-observation-audits/${hash}.jsonl`,
        sha256: hash, bytes: 500, rows: 1, sourceBrainId: "fixture-owner", recordSha256: "a".repeat(64),
        dataSha256: "b".repeat(64), orderedInputSha256: order } },
    };
    expect(nativeAppObservationFrontierSha256(mediaHead)).toBe("1fb2e499884681f6a454e8b99408c7e349d20ac928613d7e96156f920f85f099");
    expect(nativeAppObservationFrontierSha256(head)).toBe("e813400ad7d41e20608351a49e89dbade292bb54dd663451731097e6daf3257e");
  });
});
