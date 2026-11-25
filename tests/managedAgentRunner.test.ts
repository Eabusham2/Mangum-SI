import { describe, expect, it, vi } from "vitest";
import { managedAgentRunner } from "../src/main/managedAgentRunner";
import { InstanceContinuationDetachedError } from "../src/main/instanceContinuationDetached";
import { AgentForkCapacityError } from "../src/main/agentForkService";
import type { BrainService } from "../src/main/brainService";
import type { BrainDocument, ChatResult } from "../src/shared/types";

function fixture(prepareTools?: Parameters<typeof managedAgentRunner>[0]["prepareTools"]) {
  const child = { id: "child", config: { idleCognition: false, bestWorkEnabled: false, bestWorkExplorationBranches: 16 } } as BrainDocument;
  const calls: string[] = [];
  const get = vi.fn(async () => child);
  const updateConfig = vi.fn(async () => { calls.push("configure"); return child; });
  const loadInstance = vi.fn(async () => { calls.push("load"); return { brainId: "child", phase: "loaded", learnedRuntimeResident: true }; });
  const result = { brain: child, brainMessage: { content: "actual inert callback" } } as ChatResult;
  const send = vi.fn(async () => { calls.push("send"); return result; });
  const cancel = vi.fn(), cancelTool = vi.fn(), requireRunnable = vi.fn();
  const run = managedAgentRunner({ service: { repository: { get }, updateConfig, loadInstance } as unknown as Pick<BrainService, "repository" | "updateConfig" | "loadInstance">,
    actions: { send, cancel } as unknown as Parameters<typeof managedAgentRunner>[0]["actions"], tools: { cancel: cancelTool }, requireRunnable, prepareTools });
  const context = { parentBrainId: "main", rootBrainId: "main", bestWorkEnabled: true, bestWorkExplorationBranches: 8 };
  return { child, calls, get, updateConfig, loadInstance, result, send, cancel, cancelTool, requireRunnable, run, context };
}
describe("managed agent runner (inert injected lifecycle/actions only)", () => {
  it("applies branch preference, loads exact child, then uses normal permissioned actions", async () => {
    const value = fixture(), signal = new AbortController().signal;
    expect(await value.run("child", "unchanged objective", signal, "turn", value.context)).toBe(value.result);
    expect(value.calls).toEqual(["configure", "load", "send"]);
    expect(value.updateConfig).toHaveBeenCalledWith("child", expect.objectContaining({ bestWorkEnabled: true, bestWorkExplorationBranches: 8 }));
    expect(value.send).toHaveBeenCalledWith("child", "unchanged objective", signal, "turn");
  });
  it("requires exact family context before touching files or models", async () => {
    const value = fixture();
    await expect(value.run("child", "task", new AbortController().signal, "turn")).rejects.toThrow("parent and root");
    expect(value.get).not.toHaveBeenCalled();
  });
  it("refreshes inherited tools after load and before each child message, without dispatch on a failed preparation", async () => {
    const prepareTools = vi.fn(async () => { expect(value.calls.at(-1)).toBe("load"); value.calls.push("tools"); });
    const value = fixture(prepareTools), signal = new AbortController().signal;
    await value.run("child", "first", signal, "one", value.context);
    await value.run("child", "second", signal, "two", value.context);
    expect(value.calls).toEqual(["configure", "load", "tools", "send", "configure", "load", "tools", "send"]);
    expect(prepareTools).toHaveBeenLastCalledWith("child", "main", signal);
    prepareTools.mockRejectedValueOnce(new Error("Inherited access revoked"));
    await expect(value.run("child", "third", signal, "three", value.context)).rejects.toThrow("Inherited access revoked");
    expect(value.send).toHaveBeenCalledTimes(2);
  });
  it("does not send after cancellation while tools are being prepared", async () => {
    const stopped = new AbortController(), prepareTools = vi.fn(async () => { stopped.abort(new Error("Stopped during tool preparation")); });
    const value = fixture(prepareTools);
    await expect(value.run("child", "task", stopped.signal, "turn", value.context)).rejects.toThrow("Stopped during tool preparation");
    expect(value.send).not.toHaveBeenCalled();
  });
  it("fails closed before execution when the family dispatch fence rejects", async () => {
    const value = fixture(); value.requireRunnable.mockImplementation(() => { throw new Error("family paused"); });
    await expect(value.run("child", "task", new AbortController().signal, "turn", value.context)).rejects.toThrow("family paused");
    expect(value.loadInstance).not.toHaveBeenCalled(); expect(value.send).not.toHaveBeenCalled();
  });
  it("never gives a fork its own idle owner or treats unacknowledged load as success", async () => {
    const value = fixture(); value.child.config.idleCognition = true;
    await expect(value.run("child", "task", new AbortController().signal, "turn", value.context)).rejects.toThrow("idle-cognition");
    value.child.config.idleCognition = false; value.loadInstance.mockResolvedValue({ brainId: "foreign", phase: "loaded", learnedRuntimeResident: true });
    await expect(value.run("child", "task", new AbortController().signal, "turn", value.context)).rejects.toThrow("exact load");
    expect(value.send).not.toHaveBeenCalled();
  });
  it("preserves only a matching acknowledged paused turn as a parked receipt", async () => {
    const value = fixture(); value.send.mockRejectedValue(new InstanceContinuationDetachedError("child", "turn"));
    expect(await value.run("child", "task", new AbortController().signal, "turn", value.context)).toMatchObject({ state: "parked", forkId: "child", turnId: "turn" });
    value.send.mockRejectedValue(new InstanceContinuationDetachedError("other", "turn"));
    await expect(value.run("child", "task", new AbortController().signal, "turn", value.context)).rejects.toThrow("unloaded turn");
  });
  it("preserves a resource pause raised while awaiting Load instead of returning a fatal peer-cancelling error", async () => {
    const value = fixture(), held = new AgentForkCapacityError({ brainId: "child", rootBrainId: "main", enabled: true,
      maxConcurrent: 2, activeAgents: 2, capacity: 1, availableSlots: 0, allocationBytes: 1024, estimatedAgentBytes: 500,
      paused: true, canReduceAgents: true, reason: "Family resource pause", policy: null });
    value.loadInstance.mockResolvedValue({ brainId: "child", phase: "error", learnedRuntimeResident: false });
    value.requireRunnable.mockImplementation(() => { if (value.requireRunnable.mock.calls.length >= 3) throw held; });
    await expect(value.run("child", "task", new AbortController().signal, "turn", value.context)).rejects.toBe(held);
    expect(value.send).not.toHaveBeenCalled(); expect(value.cancel).not.toHaveBeenCalled();
  });
  it("explicit cancellation only targets exact child/turn and removes its listener", async () => {
    const value = fixture(), abort = new AbortController();
    value.send.mockImplementation(async () => { abort.abort(); return value.result; });
    await value.run("child", "task", abort.signal, "turn", value.context);
    expect(value.cancel).toHaveBeenCalledWith("child", "turn"); expect(value.cancelTool).toHaveBeenCalledWith("child", "turn");
    const before = fixture(), stopped = new AbortController(); stopped.abort();
    await expect(before.run("child", "task", stopped.signal, "turn", before.context)).rejects.toThrow();
    expect(before.get).not.toHaveBeenCalled();
  });
});
