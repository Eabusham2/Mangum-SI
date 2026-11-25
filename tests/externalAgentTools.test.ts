/** Fake effect ports and synthetic journals only; never create/load a brain or run a model. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { executeExternalAgentCommand, externalAgentToolResult, awaitAgentTask } from "../src/main/externalAgentTools";
import { ExternalAgentService } from "../src/main/externalAgentService";

it("can stop waiting without cancelling or re-running the independent worker", async () => {
  let finish!: (value: string) => void;
  const operation = new Promise<string>(resolve => { finish = resolve; });
  const controller = new AbortController(), waiting = awaitAgentTask(operation, controller.signal);
  controller.abort(new Error("Stop waiting"));
  await expect(waiting).rejects.toThrow("Stop waiting");
  finish("worker result");
  await expect(operation).resolves.toBe("worker result");
});
it("does not deliver a finished task to an already-cancelled waiter", async () => {
  const controller = new AbortController(); controller.abort(new Error("Old turn"));
  await expect(awaitAgentTask(Promise.resolve("done"), controller.signal)).rejects.toThrow("Old turn");
});
import { ToolExecutor } from "../src/main/toolExecutor";
import type { ExternalAgentHistory } from "../src/shared/externalAgents";
import type { ToolInvocation } from "../src/shared/types";

const roots: string[] = [], services: ExternalAgentService[] = [];
afterEach(async () => { for (const service of services.splice(0)) await service.close(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const signal = () => new AbortController().signal;
function ports() {
  const result = { id: "agent-a", brainId: "brain-a", pendingApproval: { result: { approvalToken: "human-only" } }, output: { done: true } };
  const agents = { start: vi.fn(async (..._args: unknown[]) => result), list: vi.fn(async (..._args: unknown[]) => [result]),
    history: vi.fn(async (..._args: unknown[]) => result), send: vi.fn(async (..._args: unknown[]) => result), steer: vi.fn(async (..._args: unknown[]) => result),
    continue: vi.fn(async (..._args: unknown[]) => result), cancel: vi.fn(async (..._args: unknown[]) => result), approve: vi.fn() };
  return { agents, service: agents as unknown as ExternalAgentService };
}
function canonical(value: unknown): string {
  const sorted = (item: unknown): unknown => Array.isArray(item) ? item.map(sorted) : item && typeof item === "object"
    ? Object.fromEntries(Object.entries(item).sort(([a], [b]) => a.localeCompare(b)).map(([key, child]) => [key, sorted(child)])) : item;
  return JSON.stringify(sorted(value));
}

describe("model-facing external agent command boundary", () => {
  it("recursively removes human approvals from arrays/objects without mutating genuine results", () => {
    const source = { pendingApproval: { approvalToken: "hidden-a" }, id: "agent-a", events: [null, 2, { approvalToken: "hidden-b",
      output: { entries: [{ pendingApproval: "hidden-c", text: "visible", approvalToken: "hidden-d" }] } }] };
    expect(externalAgentToolResult(source)).toEqual({ id: "agent-a", events: [null, 2, { output: { entries: [{ text: "visible" }] } }] });
    expect(source.pendingApproval.approvalToken).toBe("hidden-a"); expect(source.events[2]).toHaveProperty("approvalToken", "hidden-b");
  });

  it("requires current origin and a live signal before any service call", async () => {
    const f = ports(), current = vi.fn(async () => { throw new Error("origin changed"); });
    await expect(executeExternalAgentCommand(f.service, "brain-a", "list", {}, signal(), current)).rejects.toThrow("origin changed");
    const aborted = new AbortController(); aborted.abort(new Error("stopped")); current.mockClear();
    await expect(executeExternalAgentCommand(f.service, "brain-a", "list", {}, aborted.signal, current)).rejects.toThrow("stopped"); expect(current).not.toHaveBeenCalled();
    const during = new AbortController();
    await expect(executeExternalAgentCommand(f.service, "brain-a", "list", {}, during.signal, async () => { during.abort(new Error("revoked while checking")); })).rejects.toThrow("revoked while checking");
    for (const method of Object.values(f.agents)) expect(method).not.toHaveBeenCalled();
  });

  it("does not permit model approval, replacement inner arguments, or an alternate parent owner", async () => {
    const f = ports(), current = vi.fn(async () => undefined);
    const proposals: Array<[string, Record<string, unknown>]> = [["approve", { agentId: "agent-a", approvalToken: "stolen" }],
      ["start", { objective: "task", brainId: "brain-b" }], ["start", { objective: "task", connection: { provider: "openai" } }],
      ["send", { agentId: "agent-a", text: "text", approvalToken: "stolen" }], ["continue", { agentId: "agent-a", arguments: { path: "/replacement" } }],
      ["list", { agentId: "unrequested" }]];
    for (const [action, args] of proposals) await expect(executeExternalAgentCommand(f.service, "brain-a", action, args, signal(), current)).rejects.toThrow(/Unknown helper-agent/);
    for (const method of Object.values(f.agents)) expect(method).not.toHaveBeenCalled();
  });

  it("forwards only the authenticated parent and allowed service operands, stripping approvals from every result", async () => {
    const f = ports(), current = vi.fn(async () => undefined), request = "request-a";
    const actions: Array<[string, Record<string, unknown>, keyof typeof f.agents, unknown[]]> = [
      ["start", { objective: "task", requestId: request, channel: "reviewer" }, "start", ["brain-a", { requestId: request, objective: "task", connection: { channel: "reviewer" } }]],
      ["list", {}, "list", ["brain-a"]], ["status", { agentId: "agent-a" }, "list", ["brain-a"]], ["read", { agentId: "agent-a" }, "history", ["brain-a", "agent-a"]],
      ["send", { agentId: "agent-a", text: "message", requestId: request }, "send", ["brain-a", "agent-a", { requestId: request, text: "message" }]],
      ["steer", { agentId: "agent-a", text: "direction", requestId: request }, "steer", ["brain-a", "agent-a", { requestId: request, text: "direction" }]],
      ["continue", { agentId: "agent-a", requestId: request }, "continue", ["brain-a", "agent-a", { requestId: request }]],
      ["stop", { agentId: "agent-a" }, "cancel", ["brain-a", "agent-a"]]
    ];
    for (const [action, args, method, expected] of actions) {
      const result = await executeExternalAgentCommand(f.service, "brain-a", action, args, signal(), current);
      expect(f.agents[method]).toHaveBeenLastCalledWith(...expected); expect(JSON.stringify(result)).not.toContain("human-only");
      expect(JSON.stringify(result)).not.toContain("pendingApproval");
    }
    await executeExternalAgentCommand(f.service, "brain-a", "start", { objective: "default", requestId: "default-request" }, signal(), current);
    expect(f.agents.start).toHaveBeenLastCalledWith("brain-a", { requestId: "default-request", objective: "default", connection: { channel: "assistant" } });
    await expect(executeExternalAgentCommand(f.service, "brain-a", "status", { agentId: "not-owned" }, signal(), current)).rejects.toThrow(/does not belong/);
    expect(f.agents.approve).not.toHaveBeenCalled();
  });

  it("reaches the real service's owner/custody validation instead of rebasing another parent's session", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-agent-command-owner-")); roots.push(root);
    const time = "2026-11-15T12:00:00.000Z", record: ExternalAgentHistory = { format: "omni-external-agent-session", version: 1,
      id: "agent-a", brainId: "brain-a", objective: "synthetic journal", state: "complete", selection: { channel: "assistant" },
      createdAt: time, updatedAt: time, revision: 1, turns: 0, lastText: "retained", kind: "external", mergePolicy: "messages-only", automaticLearning: false,
      messages: [], tools: [], requests: [] };
    const payload = canonical(record), envelope = JSON.stringify({ record, sha256: createHash("sha256").update(payload).digest("hex") });
    for (const owner of ["brain-a", "brain-b"]) {
      await mkdir(join(root, owner, "external-agents"), { recursive: true });
      await writeFile(join(root, owner, "external-agents", "agent-a.json"), envelope, { mode: 0o600 });
    }
    const openModel = vi.fn(async () => { throw new Error("No model is allowed in this test"); });
    const service = new ExternalAgentService({ brainRoot: owner => join(root, owner), openModel,
      authority: async brainId => ({ brainId, epoch: "fake", revision: "fake", enabled: false, maxConcurrent: 0 }),
      tools: { discover: async () => [], execute: async () => { throw new Error("No tool effect is allowed"); } },
      resources: { acquire: async () => ({ release: async () => undefined }) }, admitWrite: async () => undefined });
    services.push(service);
    expect(await executeExternalAgentCommand(service, "brain-a", "read", { agentId: "agent-a" }, signal(), async () => undefined)).toMatchObject({ brainId: "brain-a", lastText: "retained" });
    for (const action of ["read", "stop", "send", "continue"])
      await expect(executeExternalAgentCommand(service, "brain-b", action, { agentId: "agent-a", ...(action === "send" ? { text: "replace" } : {}) }, signal(), async () => undefined)).rejects.toThrow(/owner or format mismatch/);
    expect(await readFile(join(root, "brain-b", "external-agents", "agent-a.json"), "utf8")).toBe(envelope); expect(openModel).not.toHaveBeenCalled();
  });

  it("routes the same agent.fork start to helpers only when explicitly selected, leaving default native dispatch untouched", async () => {
    const helper = vi.fn(async () => ({ backend: "helper" })), native = vi.fn(async () => ({ backend: "native" }));
    const owner = { externalAgentCommand: helper, agent: native }, current = vi.fn(async () => undefined), running = signal();
    const dispatch = (ToolExecutor.prototype as unknown as { dispatch(...args: unknown[]): Promise<unknown> }).dispatch;
    const call = (arguments_: Record<string, unknown>, action = "start") => dispatch.call(owner, { brainId: "brain-a", toolId: "agent.fork", action, arguments: arguments_ } satisfies ToolInvocation,
      running, "dispatch-a", undefined, undefined, undefined, undefined, undefined, undefined, current);
    expect(await call({ backend: "helper", objective: "task", requestId: "helper-a" })).toEqual({ backend: "helper" });
    expect(helper).toHaveBeenCalledExactlyOnceWith("brain-a", "start", { objective: "task", requestId: "helper-a" }, running, current, "dispatch-a"); expect(native).not.toHaveBeenCalled();
    for (const args of [{ objective: "default" }, { backend: "native", objective: "explicit" }]) {
      expect(await call(args)).toEqual({ backend: "native" });
      expect(native).toHaveBeenLastCalledWith("brain-a", "start", args, running, undefined, current);
    }
    expect(helper).toHaveBeenCalledOnce();
    expect(await call({ backend: "helper", objective: "alias" }, "spawn")).toEqual({ backend: "helper" });
    expect(helper).toHaveBeenLastCalledWith("brain-a", "start", { objective: "alias" }, running, current, "dispatch-a");
  });
});
