import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ImaginationCaptureControls } from "../src/renderer/src/ImaginationCaptureControls";
import { captureRecordingState, captureTime, mergeCaptureFragments, mergeCaptureRecordings, parseCaptureSeconds } from "../src/renderer/src/imaginationCapturePresentation";
import type { ImaginationCaptureApi, ImaginationCapturedFragment, ImaginationRecording } from "../src/shared/imaginationCapture";
import { ImaginationReplayControls } from "../src/renderer/src/ImaginationReplayControls";
import { EMPTY_REPLAY_OPTIONS, mergeReplayJobs, mergeReplayPlanProgress, replayIsActive, replayOptions, replayPlanStatus, replayState } from "../src/renderer/src/imaginationReplayPresentation";
import type { ImaginationAssembly, ImaginationAssemblyApi } from "../src/shared/imaginationAssembly";

const captureRecording = (id: string, revision = 1): ImaginationRecording => ({ format: "omni-imagination-recording", version: 1, id, brainId: "brain-a", sequence: 1, requestId: "request-a", mode: "manual", state: "complete", revision, controlRevision: 1, startedAt: "2026-10-13T00:00:00Z", requestedLookbackSeconds: 15, availableLookbackSeconds: 2, fragmentCount: 1, bytes: 10, gapCount: 0, representation: "verified-delivered-fragment-timeline", label: "Delivered fragments — not a completed video" });
describe("imagination capture presentation", () => {
  it("validates millisecond-precision windows and permits zero only for record-now", () => {
    expect(parseCaptureSeconds("0", true)).toBe(0); expect(parseCaptureSeconds("15.125")).toBe(15.125); expect(parseCaptureSeconds("300")).toBe(300);
    for (const value of ["0", "301", "-1", "NaN", "1e2", "15.1234"]) expect(() => parseCaptureSeconds(value)).toThrow();
    expect(captureTime(61.9)).toBe("1m 1s"); expect(captureTime(NaN)).toBe("Unavailable");
  });
  it("keeps older pages, rejects another owner and never regresses a newer receipt", () => {
    const old = captureRecording("old", 5), fresh = { ...captureRecording("new"), sequence: 2 };
    const values = mergeCaptureRecordings([old], [captureRecording("old", 2), fresh, { ...captureRecording("foreign"), brainId: "brain-b" }], "brain-a");
    expect(values.map(value => value.id)).toEqual(["new", "old"]); expect(values[1].revision).toBe(5);
    expect(captureRecordingState({ ...old, state: "dormant" })).toBe("Saved · paused");
    expect(captureRecordingState({ ...old, state: "cancelled" })).toContain("saved fragments kept");
  });
  it("does not mix fragment pages from another recording", () => {
    const fragment = { id: "one", index: 0, recordingId: "old", available: false } as ImaginationCapturedFragment;
    expect(mergeCaptureFragments([fragment], [{ ...fragment, id: "new", recordingId: "new" }], "old")).toEqual([fragment]);
  });
  it("does not start, arm, query or render imaginary media during server rendering", () => {
    const api = new Proxy({}, { get: () => { throw new Error("Unexpected capture operation"); } }) as ImaginationCaptureApi;
    const html = renderToStaticMarkup(<ImaginationCaptureControls brainId="brain-a" api={api} />);
    expect(html).toContain("Imagination recording"); expect(html).toContain("Loading recording controls");
    expect(html).not.toContain("<video"); expect(html).not.toContain("<audio"); expect(html).not.toContain("<img");
    expect(html).not.toContain("checked="); expect(html).not.toContain("Cancel");
  });
});

const job = (id: string, revision: number): ImaginationAssembly => ({ format: "omni-imagination-assembly", version: 1, id, brainId: "brain-a", recordingId: "recording-a", recordingRevision: 2, requestId: "request-a", revision, state: "queued", createdAt: "2026-10-13T00:00:00Z", updatedAt: "2026-10-13T00:00:00Z", completedSpans: 0, totalSpans: 0, durationMs: 0, manifestSha256: "a".repeat(64), label: "Delivered timeline replay — presentation timing, not native synchronization" });
const replayRecording = {
  ...captureRecording("recording-a", 2),
  requestId: "capture-a", controlRevision: 2, timelineEndMs: 1000,
  requestedLookbackSeconds: 0, availableLookbackSeconds: 0, fragmentCount: 2, bytes: 200
};
describe("recorded imagination replay controls", () => {
  it("leaves Auto unspecified and preserves explicit millisecond timing without binary-roundoff rejection", () => {
    expect(replayOptions(EMPTY_REPLAY_OPTIONS)).toBeUndefined();
    expect(replayOptions({ ...EMPTY_REPLAY_OPTIONS, width: "1920", height: "1080", fps: "29.97", historicalTailSeconds: "1.001", streamOffsets: "first = 0.029\nsecond = 2.125" })).toEqual({ width: 1920, height: 1080, fps: 29.97, historicalTailMs: 1001, presentationOffsets: [{ streamId: "first", offsetMs: 29 }, { streamId: "second", offsetMs: 2125 }] });
  });
  it("rejects impossible overrides and duplicate, negative, or guessed precision offsets", () => {
    for (const change of [{ width: "1.2" }, { height: "0" }, { fps: "Infinity" }, { historicalTailSeconds: "0.0001" }, { streamOffsets: "one = 1\none = 2" }, { streamOffsets: "one = -2" }, { streamOffsets: "one = unknown" }]) expect(() => replayOptions({ ...EMPTY_REPLAY_OPTIONS, ...change })).toThrow();
  });
  it("keeps new receipts and exact recording ownership without treating stopped or copied replay as active", () => {
    const latest = { ...job("one", 3), state: "complete" as const };
    const values = mergeReplayJobs([latest], [job("one", 1), { ...job("foreign", 9), brainId: "brain-b" }, { ...job("other-record", 9), recordingId: "recording-b" }], "brain-a", "recording-a");
    expect(values).toEqual([latest]); expect(replayIsActive(latest)).toBe(false);
    expect(replayIsActive({ ...latest, state: "dormant" })).toBe(false);
    expect(replayState({ ...latest, state: "cancelled" })).toContain("originals kept"); expect(replayState(job("unknown-total", 1))).not.toContain("0 of 0");
  });
  it("does not plan, encode, resume, load a model, or render fabricated playback on opening markup", () => {
    const api = new Proxy({}, { get: () => { throw new Error("Unexpected replay operation"); } }) as ImaginationAssemblyApi;
    const html = renderToStaticMarkup(<ImaginationReplayControls recording={replayRecording} api={api} />);
    expect(html).toContain("Prepare replay"); expect(html).toContain("Replay options"); expect(html).not.toContain("Make replay");
    expect(html).not.toContain("<video"); expect(html).not.toContain("<audio"); expect(html).not.toContain("native synchronization");
    const activeHtml = renderToStaticMarkup(<ImaginationReplayControls recording={{ ...replayRecording, state: "recording" }} api={api} />);
    expect(activeHtml).toContain("Stop recording to prepare a fixed replay"); expect(activeHtml).toContain("disabled=");
  });
  it("uses only the main-projected current recording alias for copied history, leaving the immutable source identity unchanged", () => {
    const copied = { ...job("copy", 4), recordingId: "original-parent-recording", currentRecordingId: "recording-a", state: "dormant" as const };
    expect(mergeReplayJobs([], [copied], "brain-a", "recording-a")).toEqual([copied]);
    expect(copied.recordingId).toBe("original-parent-recording");
    expect(mergeReplayJobs([], [copied], "brain-b", "recording-a")).toEqual([]);
  });
  it("keeps exact preparation ownership and monotonic progress without inventing zero totals", () => {
    const ready = { brainId: "brain-a", requestId: "prepare-a", sequence: 4, state: "ready" as const };
    expect(mergeReplayPlanProgress(ready, { ...ready, sequence: 3, state: "runtime" }, "brain-a", "prepare-a")).toBe(ready);
    expect(mergeReplayPlanProgress(undefined, ready, "brain-b", "prepare-a")).toBeUndefined();
    expect(mergeReplayPlanProgress(undefined, ready, "brain-a", "prepare-b")).toBeUndefined();
    expect(replayPlanStatus({ ...ready, state: "sources", completedFragments: 0, totalFragments: 0 })).toBe("Inspecting source media · 0 fragments");
    expect(replayPlanStatus({ ...ready, state: "runtime", runtime: { state: "downloading", target: "fixture", message: "", completedBytes: 25, totalBytes: 100 } })).toContain("25 of 100 bytes");
  });
});
