import { describe, expect, it, vi } from "vitest";
import { optionalIntegration } from "../src/main/optionalIntegration";

describe("optional integration initialization (inert local methods)", () => {
  it("keeps failed startup optional, denies half-ready dispatch, then supports an explicit retry", async () => {
    let unavailable = true;
    const initialize = vi.fn(async () => { if (unavailable) throw new Error("inert storage failure"); });
    const method = vi.fn(async () => "ready"), state = optionalIntegration("Optional app", { method }, initialize, ["method"]);
    let error = ""; await state.initialize().catch(reason => { error = String(reason); });
    expect(error).toContain("Optional app is unavailable");
    await expect(state.api.method()).rejects.toThrow("inert storage failure"); expect(method).not.toHaveBeenCalled();
    unavailable = false; expect(await state.api.method()).toBe("ready"); expect(method).toHaveBeenCalledOnce();
  });
  it("coalesces initialization and forwards only declared methods with their actual receiver", async () => {
    let release!: () => void;
    const service = { value: "owned", method: async function (this: { value: string }, suffix: string) { return this.value + suffix; }, privateSetup: vi.fn() };
    const initialize = vi.fn(() => new Promise<void>(done => { release = done; }));
    const state = optionalIntegration("Optional app", service, initialize, ["method"]);
    const one = state.api.method("1"), two = state.api.method("2"); await Promise.resolve(); release();
    expect(await Promise.all([one, two])).toEqual(["owned1", "owned2"]); expect(initialize).toHaveBeenCalledOnce();
    expect(state.api).not.toHaveProperty("privateSetup"); expect(await state.api.method("3")).toBe("owned3");
    expect(initialize).toHaveBeenCalledOnce();
  });
});
