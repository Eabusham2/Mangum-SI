import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { DecoderExecutionControls, decoderExecutionNextAction, decoderMilliseconds } from "../src/renderer/src/DecoderExecutionControls";
import type { DecoderExecutionApi } from "../src/shared/decoderExecution";
import { CachedDecoderExecutionControls, cachedDecoderAction, cachedDecoderDeviceLabel, cachedDecoderStatusText } from "../src/renderer/src/CachedDecoderExecutionControls";
import type { CachedDecoderExecutionStatus } from "../src/shared/cachedDecoderExecution";

describe("full decoder execution controls", () => {
  it("shows only the correct next user action rather than an automatic quiz or measurement", () => {
    expect(decoderExecutionNextAction(undefined, false).kind).toBe("capture");
    expect(decoderExecutionNextAction("awaiting-normal-input", false).kind).toBe("wait");
    expect(decoderExecutionNextAction("captured", false).kind).toBe("prepare");
    expect(decoderExecutionNextAction("prepared", false).kind).toBe("prepare");
    expect(decoderExecutionNextAction("prepared", true).kind).toBe("calibrate");
    expect(decoderExecutionNextAction("calibrating", true).kind).toBe("wait");
    expect(decoderExecutionNextAction("proposal", false).kind).toBe("apply");
  });
  it("keeps operation timings precise without implying complete-brain speed", () => {
    expect(decoderMilliseconds("123456789")).toBe("123.456 ms");
    expect(decoderMilliseconds("9007199254740993")).toBe(`${(9_007_199_254n).toLocaleString()}.740 ms`);
    expect(decoderMilliseconds("NaN")).toBe("unavailable");
    expect(decoderMilliseconds("1e99")).toBe("unavailable");
  });
  it("renders unloaded controls disabled without calling any native API", () => {
    const forbidden = vi.fn(async () => { throw new Error("No native call on initial render"); });
    const api: DecoderExecutionApi = { captureNext: forbidden, prepare: forbidden, calibrate: forbidden, apply: forbidden, status: forbidden, stop: forbidden };
    const html = renderToStaticMarkup(<DecoderExecutionControls api={api} brainId="fixture" loaded={false} foregroundTurnActive={false} dirty={false} />);
    expect(html).toContain("Load this instance before measuring"); expect(html).toContain("does not measure the whole brain");
    expect(html).toMatch(/<button[^>]+disabled=""[^>]*>Use next normal turn/);
    expect(forbidden).not.toHaveBeenCalled();
  });
});

describe("cached decoder execution controls", () => {
  it("arms only after a current review and does not offer another arm during an active frontier", () => {
    expect(cachedDecoderAction("prepared", false).kind).toBe("prepare");
    expect(cachedDecoderAction("prepared", true).kind).toBe("arm");
    expect(cachedDecoderAction("awaiting-retained-frontier", true).kind).toBe("wait");
    expect(cachedDecoderAction("calibrating", true).kind).toBe("wait");
  });
  it("does not call fallback or an unmatched completion an adopted cached step", () => {
    const status = { phase: "completed", actualOperationConsumed: true, exactCacheAndSamplingMatched: false } as CachedDecoderExecutionStatus;
    expect(cachedDecoderStatusText(status)).toContain("without adopting");
    expect(cachedDecoderStatusText({ ...status, exactCacheAndSamplingMatched: true })).toBe("One matching cached step completed.");
    expect(cachedDecoderStatusText({ ...status, phase: "failed-fallback" })).not.toContain("Chat kept");
    expect(cachedDecoderDeviceLabel("cuda:2")).toBe("CUDA device 2");
  });
  it("does not initiate comparison or pretend to measure an unloaded instance", () => {
    const html = renderToStaticMarkup(<CachedDecoderExecutionControls brainId="fixture" loaded={false} foregroundTurnActive={false} dirty={false} />);
    expect(html).toContain("Load this instance before reviewing devices");
    expect(html).toContain("No retained-context comparison requested");
    expect(html).not.toContain("0/0"); expect(html).not.toContain("Matched step:");
  });
});
