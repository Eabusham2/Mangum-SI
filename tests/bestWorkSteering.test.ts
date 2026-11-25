import { describe, expect, it, vi } from "vitest";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { checkedBestWorkSteeringRequest } from "../src/shared/bestWorkSteering";

const target = { brainId: "brain", turnId: "turn", episodeId: "episode" };

function fixture() {
  const host = Object.create(EngineSupervisor.prototype) as EngineSupervisor;
  const rawRequest = vi.fn(async () => ({ ...target, accepted: true, branchIndex: 2 }));
  const controller = new AbortController();
  const start = vi.fn(() => { throw new Error("Best Work steering may not start a worker"); });
  Object.assign(host, { workerRole: "neural", child: { killed: false, exitCode: null, stdin: { writable: true } },
    activeRequest: { dispatched: true, method: "chat", brainId: "brain", turnId: "turn", controller }, rawRequest, start });
  return { host, rawRequest, controller, start };
}

describe("Best Work steering transport", () => {
  it("sends only a scoped control to its busy worker and validates the branch acknowledgement", async () => {
    const { host, rawRequest } = fixture();
    const input = { ...target, branchIndex: 2, text: "try this instead" };
    await expect(host.steerBestWork(input)).resolves.toBe(true);
    expect(rawRequest).toHaveBeenCalledExactlyOnceWith("steer_best_work", {
      brainId: "brain", streamId: "turn", episodeId: "episode", branchIndex: 2, text: "try this instead"
    }, 10_000, undefined, true);
    rawRequest.mockResolvedValueOnce({ ...target, accepted: true, branchIndex: 0 });
    await expect(host.steerBestWork(input)).rejects.toThrow("changed its target");
  });

  it("rejects late or cross-turn steering without sending, scheduling, or starting anything", async () => {
    const { host, rawRequest, controller, start } = fixture();
    await expect(host.steerBestWork({ ...target, turnId: "other", text: "all" })).resolves.toBe(false);
    controller.abort();
    await expect(host.steerBestWork({ ...target, text: "all" })).resolves.toBe(false);
    expect(rawRequest).not.toHaveBeenCalled();
    expect(start).not.toHaveBeenCalled();
  });

  it("checks exact text and identity without converting an invalid branch into broadcast", () => {
    expect(checkedBestWorkSteeringRequest({ ...target, text: " all " })).toEqual({ ...target, text: "all" });
    for (const input of [{ branchIndex: null }, { branchIndex: 17 }, { text: "é".repeat(2049) }, { text: "\ud800" }, { extra: true }])
      expect(() => checkedBestWorkSteeringRequest({ ...target, text: "try this", ...input })).toThrow();
  });
});
