import { describe, expect, it } from "vitest";
import { buildProgressTimingPresentation, storageOperationTimingPresentation } from "../src/renderer/src/buildProgressPresentation";
import {
  engineBuildProgressEvent,
  hostCommittedBuildProgressEvent
} from "../src/main/buildProgressEvents";

describe("truthful build and storage timing presentation", () => {
  it("shows an estimated total only from measured elapsed plus authoritative remaining time", () => {
    expect(buildProgressTimingPresentation({ phase: "packing", progress: 0.72, elapsedMs: 4_000, etaMs: 12_000, sinceUpdateMs: 3_000 }))
      .toMatchObject({
        percent: 72, elapsedMs: 7_000, remainingMs: 9_000, elapsedText: "7s elapsed",
        remainingText: "9s remaining", totalMs: 16_000, totalText: "16s", terminal: false
      });
    expect(buildProgressTimingPresentation({ phase: "packing", progress: 0.99, elapsedMs: 4_000 }).totalText).toBeUndefined();
    expect(storageOperationTimingPresentation({ state: "complete", phase: "complete", elapsedMs: 19_000 }))
      .toMatchObject({ totalMs: 19_000, totalText: "19s" });
    expect(storageOperationTimingPresentation({ state: "failed", phase: "failed", elapsedMs: 19_000 }).totalText).toBeUndefined();
  });

  it("keeps a 99 percent nonterminal phase estimating instead of claiming completion", () => {
    expect(buildProgressTimingPresentation({ phase: "readiness", progress: 0.999, elapsedMs: 65_000 }))
      .toMatchObject({ percent: 99.9, elapsedText: "1m 05s elapsed", remainingText: "Estimating remaining time · Readiness", terminal: false });
    expect(buildProgressTimingPresentation({ phase: "readiness", progress: 1, elapsedMs: 66_000, etaMs: 0 }))
      .toMatchObject({ percent: 99.99, remainingText: "Estimating remaining time · Readiness", terminal: false });
  });

  it("preserves measured fractional work without advancing the number with elapsed time", () => {
    const input = { phase: "packing" as const, progress: 0.723456, elapsedMs: 4000 };
    expect(buildProgressTimingPresentation(input).percent).toBe(72.35);
    expect(buildProgressTimingPresentation({ ...input, sinceUpdateMs: 5000 }).percent).toBe(72.35);
    expect(buildProgressTimingPresentation({ ...input, progress: 0.72 }).percent).toBe(72);
  });

  it("uses storage elapsed evidence and truthful unknown, paused, and terminal states", () => {
    expect(storageOperationTimingPresentation({ state: "running", phase: "copying blobs", elapsedMs: 9_000, sinceUpdateMs: 2_000 }))
      .toMatchObject({ elapsedText: "11s elapsed", remainingText: "Estimating remaining time · Copying blobs", terminal: false });
    expect(storageOperationTimingPresentation({ state: "paused", phase: "copying", elapsedMs: 12_000, sinceUpdateMs: 8_000, etaMs: 5_000 }))
      .toMatchObject({ elapsedMs: 12_000, remainingText: "Paused · remaining time not advancing", terminal: false });
    expect(storageOperationTimingPresentation({ state: "failed", phase: "failed", elapsedMs: 13_000 }))
      .toMatchObject({ remainingText: "Ended with error", terminal: true });
  });
});

describe("host-owned build completion fence", () => {
  it("echoes only the create intent correlation before identity exists and at durable completion", () => {
    const timing = { startedAt: "2026-10-20T12:00:00.000Z", updatedAt: "2026-10-20T12:00:01.000Z", elapsedMs: 1000 };
    expect(engineBuildProgressEvent({ event: { type: "build-progress", progress: 0.1 },
      uiRequestId: "intent-a", sequence: 0, fallbackLabel: "Building", timing })).toMatchObject({ uiRequestId: "intent-a", sequence: 0 });
    expect(engineBuildProgressEvent({ event: { type: "build-progress", progress: 0.1 },
      sequence: 0, fallbackLabel: "Building", timing })).not.toHaveProperty("uiRequestId");
    expect(hostCommittedBuildProgressEvent({ brainId: "brain-a", uiRequestId: "intent-a", sequence: 1, timing }))
      .toMatchObject({ brainId: "brain-a", uiRequestId: "intent-a", phase: "complete" });
  });
  it("maps native-core completion to readiness 99 before a distinct durable host commit reaches 100", () => {
    const timing = {
      startedAt: "2026-10-13T12:00:00.000Z",
      updatedAt: "2026-10-13T12:01:00.000Z",
      elapsedMs: 60_000
    };
    const core = engineBuildProgressEvent({
      event: {
        type: "build-progress",
        brainId: "brain-a",
        streamId: "stream-a",
        sequence: 7,
        progress: 1,
        message: "Core complete",
        data: { phase: "complete", metrics: { recordsVisited: 12 } }
      },
      sequence: 11,
      fallbackLabel: "Building native core",
      timing
    });

    expect(core).toMatchObject({
      brainId: "brain-a",
      streamId: "stream-a",
      sequence: 11,
      phase: "readiness",
      progress: 0.99,
      elapsedMs: 60_000,
      data: { recordsVisited: 12 }
    });
    expect(core.label).toContain("finalizing documentation");

    const committed = hostCommittedBuildProgressEvent({
      brainId: "brain-a",
      sequence: 12,
      timing: { ...timing, updatedAt: "2026-10-13T12:01:05.000Z", elapsedMs: 65_000 }
    });
    expect(committed).toMatchObject({
      brainId: "brain-a",
      sequence: 12,
      phase: "complete",
      progress: 1,
      elapsedMs: 65_000,
      label: "OmniCortex ready · initialization durably committed"
    });
    expect(buildProgressTimingPresentation(core))
      .toMatchObject({ percent: 99, remainingText: "Estimating remaining time · Readiness", terminal: false });
    expect(buildProgressTimingPresentation(committed))
      .toMatchObject({ percent: 100, remainingText: "Durably complete", terminal: true });
  });
});
