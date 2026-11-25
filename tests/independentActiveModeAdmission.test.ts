import { describe, expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import type { IdleCycleResult } from "../src/shared/types";

// Exercise the production entry guard with inert metadata only. No service
// construction, worker creation, neural files, loading or training is involved.
const idle = (BrainService.prototype as unknown as {
  idleCycleUnlocked(brainId: string, minimumIdleSeconds: number): Promise<IdleCycleResult>;
}).idleCycleUnlocked;

describe("independent Active admission (inert host guards)", () => {
  it("does not load or admit an imported/opened but unloaded Active-eligible identity", async () => {
    const request = vi.fn(), preflightStart = vi.fn();
    const host = { repository: { get: async () => ({ readiness: { state: "ready" }, config: { idleCognition: true } }) },
      instanceLifecycle: { canRun: vi.fn(() => false) }, engine: { request }, preflightStart };
    expect(await idle.call(host as never, "unloaded", 6)).toEqual({
      brainId: "unloaded", ran: false, reason: "instance-unloaded", actions: []
    });
    expect(host.instanceLifecycle.canRun).toHaveBeenCalledWith("unloaded");
    expect(preflightStart).not.toHaveBeenCalled(); expect(request).not.toHaveBeenCalled();
  });

  it("requires shared resource admission before a loaded peer may request cognition", async () => {
    const request = vi.fn(), preflightStart = vi.fn(async () => { throw new Error("combined resources do not fit"); });
    const host = { repository: { get: async () => ({ readiness: { state: "ready" } }) },
      instanceLifecycle: { canRun: () => true }, engine: { request }, preflightStart };
    await expect(idle.call(host as never, "loaded-peer", 6)).rejects.toThrow("combined resources do not fit");
    expect(preflightStart).toHaveBeenCalledExactlyOnceWith("loaded-peer");
    expect(request).not.toHaveBeenCalled();
  });
});
