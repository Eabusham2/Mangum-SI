import { describe, expect, it } from "vitest";
import { InstanceLifecycleController, observedInstanceContextMinimum } from "../src/main/instanceLifecycleController";
import type { NativeInstanceStatus } from "../src/shared/instanceLifecycleApi";
import type { InstanceLifecycleState, InstanceResumeFrontier } from "../src/shared/instanceLifecycle";

/** Lifecycle DATA only. No runtime, learned model, Source or executable resume
 * owner is constructed. The nonexistent preference path is only read. */
function observations() {
  let minimum = 6000, fail = false;
  const events: InstanceLifecycleState[] = [];
  const native = (): NativeInstanceStatus => ({ brainId: "metadata-only", learnedRuntimeResident: false,
    minimumContextTokens: minimum, reconnect: [], unloaded: true });
  const controller = new InstanceLifecycleController("/inert-omni-context-minimum-metadata-only", {
    inspect: async () => { if (fail) throw new Error("observation unavailable"); return native(); },
    fit: async () => { throw new Error("No fit or model work is allowed in this metadata test"); },
    load: async () => { throw new Error("No learned runtime may be loaded"); },
    suspend: async () => { throw new Error("No learned runtime may be suspended"); }
  });
  controller.onChange(value => events.push(value));
  return { controller, events, minimum: (value: number) => { minimum = value; }, fail: (value: boolean) => { fail = value; } };
}

describe("Main-owned retained-context lifecycle observation", () => {
  it("accepts only exact nonnegative native observations, preserving actual zero", () => {
    expect(observedInstanceContextMinimum(0)).toBe(0);
    expect(observedInstanceContextMinimum(8192)).toBe(8192);
    for (const value of [undefined, null, "8192", -1, 0.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
      expect(observedInstanceContextMinimum(value)).toBeUndefined();
    }
  });

  it("forwards fresh observations and invalidates an old frontier before measuring its replacement", async () => {
    const data = observations();
    expect((await data.controller.status("metadata-only")).minimumContextTokens).toBe(6000);
    const frontier: InstanceResumeFrontier = { checkpointId: "metadata-not-an-executable-checkpoint", turnId: "metadata-turn",
      inputSha256: "metadata-only", lastStreamSequence: 0, sampledTokens: 0, publishedTokens: 0,
      phase: "native-text-token-boundary", exactSupportedResume: true };
    data.controller.noteFrontier("metadata-only", frontier);
    expect(data.events.at(-1)?.minimumContextTokens).toBeUndefined();
    data.minimum(9000);
    expect((await data.controller.status("metadata-only")).minimumContextTokens).toBe(9000);
    data.controller.completed("metadata-only");
    expect(data.events.at(-1)?.minimumContextTokens).toBeUndefined();
    data.minimum(0);
    expect((await data.controller.status("metadata-only")).minimumContextTokens).toBe(0);
  });

  it("does not keep an old known minimum when a native observation fails or a worker closes", async () => {
    const data = observations();
    await data.controller.status("metadata-only");
    data.fail(true);
    await expect(data.controller.status("metadata-only")).rejects.toThrow("observation unavailable");
    expect(data.events.at(-1)?.minimumContextTokens).toBeUndefined();
    data.fail(false); data.minimum(1000);
    expect((await data.controller.status("metadata-only")).minimumContextTokens).toBe(1000);
    data.controller.workerClosed("metadata-only");
    expect(data.events.at(-1)?.minimumContextTokens).toBeUndefined();
  });
});
