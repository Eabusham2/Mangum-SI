import { createHash, randomUUID } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import { beginUltraToolDispatch, finishUltraToolDispatch } from "../src/main/ultraToolTiming";
import { checkedUltraToolTiming, ultraToolTimingCanonical } from "../src/shared/ultraToolTiming";
import { createChatToolObservation } from "../src/main/chatToolObservation";
import type { ActionEvent } from "../src/shared/types";

afterEach(() => vi.restoreAllMocks());
describe("Ultra physical tool time", () => {
  it("owns a monotonic dispatch interval without using wall timestamps or retiming a retry", () => {
    vi.spyOn(Date, "now").mockImplementation(() => { throw new Error("wall clock is not duration"); });
    const clock = vi.spyOn(process.hrtime, "bigint").mockReturnValueOnce(5_000_000n).mockReturnValueOnce(8_000_000n);
    const dispatch = beginUltraToolDispatch("brain", randomUUID()), receipt = finishUltraToolDispatch(dispatch);
    expect(receipt).toMatchObject({ dispatchMicros: 5000, completedMicros: 8000, elapsedMicros: 3000 });
    expect(finishUltraToolDispatch(dispatch)).toBe(receipt); expect(clock).toHaveBeenCalledTimes(2);
    expect(() => finishUltraToolDispatch(structuredClone(dispatch))).toThrow("main-issued");
    expect(() => checkedUltraToolTiming({ ...receipt, elapsedMicros: 1 })).toThrow("monotonic");
    expect(() => checkedUltraToolTiming(receipt, { brainId: "other", executionId: receipt.executionId })).toThrow("binding");
  });

  it("binds optional actual timing into the observation identity while ordinary wire bytes remain exact", () => {
    const executionId = randomUUID(), wall = "2026-10-28T00:00:00Z", output = { coords: { latitude: 1, longitude: 2 } };
    const event: ActionEvent = { id: "event", brainId: "brain", neuralActionId: "a".repeat(32), state: "complete",
      createdAt: wall, updatedAt: wall, action: { source: "brain", kind: "tool", toolId: "system.location", action: "current", arguments: {} },
      execution: { id: executionId, toolId: "system.location", action: "current", state: "complete", startedAt: wall, finishedAt: wall, output } };
    const ordinary = createChatToolObservation("brain", "turn", event, output, () => true)!;
    expect(ordinary).not.toHaveProperty("ultraTiming");
    const parts = [ordinary.format, "brain", "turn", event.neuralActionId!, event.id, executionId,
      "system.location", "current", wall, ordinary.payloadSha256];
    expect(ordinary.observationId).toBe(createHash("sha256").update(parts.join("\0")).digest("hex"));
    event.execution!.ultraTiming = { format: "omni-ultra-monotonic-tool-interval", version: 1, brainId: "brain", executionId,
      clockId: randomUUID(), dispatchMicros: 1000, completedMicros: 5001000, elapsedMicros: 5000000 };
    const timed = createChatToolObservation("brain", "turn", event, output, () => true)!;
    expect(timed.payloadJson).toBe(ordinary.payloadJson);
    expect(timed.observationId).toBe(createHash("sha256").update([...parts, ultraToolTimingCanonical(event.execution!.ultraTiming)].join("\0")).digest("hex"));
    expect(timed.observationId).not.toBe(ordinary.observationId);
  });
});
