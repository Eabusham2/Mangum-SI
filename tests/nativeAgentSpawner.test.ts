import { describe, expect, it, vi } from "vitest";
import { spawnNativeAgent } from "../src/main/nativeAgentSpawner";
import type { AgentForkLease } from "../src/main/agentForkService";
import type { NativeAgentMessageJob } from "../src/shared/nativeAgents";
import { normalizeStructuredAction } from "../src/main/actionProtocol";
import { readFileSync } from "node:fs";
import ts from "typescript";

type Dependencies = Parameters<typeof spawnNativeAgent>[1];
const input = { parentId: "parent", objective: "Inspect the report and return findings", requestId: "spawn-request" };
const time = "2026-11-15T13:00:00.000Z";
function deferred<T = void>() { let resolve!: (value: T) => void; const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve }; }
function fixture() {
  const order: string[] = [], controller = new AbortController();
  const lease: AgentForkLease = { id: "lease", rootBrainId: "parent",
    bindChild: vi.fn(async () => { order.push("bind"); }),
    release: vi.fn(async () => { order.push("release"); }) };
  const admit = vi.fn<Dependencies["admit"]>(async () => { order.push("admit"); });
  const acquire = vi.fn<Dependencies["acquire"]>(async () => { order.push("acquire"); return lease; });
  const fork = vi.fn<Dependencies["fork"]>(async () => { order.push("fork"); return { id: "child" }; });
  const queue = vi.fn<Dependencies["queue"]>(async (parentId, childId, data, current) => {
    await current(); order.push("queue");
    const job: NativeAgentMessageJob = { id: "message-job", parentId, childId, requestId: data.requestId, text: data.text, kind: "message", state: "queued", createdAt: time, updatedAt: time };
    return job;
  });
  const wake = vi.fn<Dependencies["wake"]>(() => { order.push("wake"); });
  const retain = vi.fn<Dependencies["retain"]>();
  const current = vi.fn(async () => { controller.signal.throwIfAborted(); });
  const dependencies: Dependencies = { admit, acquire, fork, queue, wake, retain };
  return { dependencies, lease, admit, acquire, fork, queue, wake, retain, current, order, controller,
    run: () => spawnNativeAgent(input, dependencies, controller.signal, current) };
}

describe("asynchronous native agent spawn acceptance", () => {
  it("binds the returned copy, persists its exact objective, closes the preparation lease, then wakes", async () => {
    const f = fixture();
    expect(await f.run()).toMatchObject({ kind: "native", state: "queued", forkId: "child", jobId: "message-job", requestId: input.requestId });
    expect(f.order).toEqual(["admit", "acquire", "fork", "bind", "queue", "release", "wake"]);
    expect(f.lease.bindChild).toHaveBeenCalledExactlyOnceWith("child");
    expect(f.queue).toHaveBeenCalledExactlyOnceWith("parent", "child", { requestId: input.requestId, text: input.objective }, f.current);
    expect(f.lease.release).toHaveBeenCalledExactlyOnceWith({ closeChild: true });
    expect(f.retain).not.toHaveBeenCalled();
  });

  it("returns task acceptance without running or waiting for a child model", async () => {
    const f = fixture(); const result = await f.run();
    expect(result.state).toBe("queued");
    expect(result).not.toHaveProperty("reply"); expect(result).not.toHaveProperty("applied");
    expect(f.fork).toHaveBeenCalledOnce(); expect(f.wake).toHaveBeenCalledOnce();
  });

  it("validates objectives before admission or creating any saved copy", async () => {
    for (const objective of ["", "   ", "bad\0objective"]) {
      const f = fixture();
      await expect(spawnNativeAgent({ ...input, objective }, f.dependencies, f.controller.signal, f.current)).rejects.toThrow("exact self-fork objective");
      expect(f.admit).not.toHaveBeenCalled(); expect(f.fork).not.toHaveBeenCalled();
    }
  });

  it("validates a malformed request identity before any copy is created", async () => {
    const f = fixture();
    await expect(spawnNativeAgent({ ...input, requestId: "../invalid-request" }, f.dependencies, f.controller.signal, f.current)).rejects.toThrow();
    expect(f.fork).not.toHaveBeenCalled(); expect(f.acquire).not.toHaveBeenCalled();
  });

  it("does not acquire a slot if resource admission or the initial current check fails", async () => {
    const f = fixture(); f.admit.mockRejectedValue(new Error("RCC pressure"));
    await expect(f.run()).rejects.toThrow("RCC pressure"); expect(f.acquire).not.toHaveBeenCalled();
    const g = fixture(); g.current.mockRejectedValue(new Error("grant changed"));
    await expect(g.run()).rejects.toThrow("grant changed"); expect(g.acquire).not.toHaveBeenCalled();
  });

  it("does not create a copy if shared slot admission rejects", async () => {
    const f = fixture(); f.acquire.mockRejectedValue(new Error("no shared slot"));
    await expect(f.run()).rejects.toThrow("no shared slot");
    expect(f.fork).not.toHaveBeenCalled(); expect(f.lease.release).not.toHaveBeenCalled(); expect(f.retain).not.toHaveBeenCalled();
  });

  it("releases an unused slot when copying fails, without inventing a child or queue", async () => {
    const f = fixture(); f.fork.mockRejectedValue(new Error("copy failed"));
    await expect(f.run()).rejects.toThrow("copy failed");
    expect(f.lease.release).toHaveBeenCalledExactlyOnceWith({ closeChild: false });
    expect(f.lease.bindChild).not.toHaveBeenCalled(); expect(f.queue).not.toHaveBeenCalled(); expect(f.wake).not.toHaveBeenCalled();
  });

  it("binds a copy returned concurrently with cancellation before closing that exact child", async () => {
    const f = fixture(); const gate = deferred<{ id: string }>(); f.fork.mockImplementation(() => gate.promise);
    const running = f.run(); await vi.waitFor(() => expect(f.fork).toHaveBeenCalledOnce());
    f.controller.abort(new Error("stop during copy")); gate.resolve({ id: "child" });
    expect(await running).toMatchObject({ state: "interrupted", forkId: "child" });
    expect(f.lease.bindChild).toHaveBeenCalledExactlyOnceWith("child");
    expect(f.lease.release).toHaveBeenCalledExactlyOnceWith({ closeChild: true });
    expect(f.queue).not.toHaveBeenCalled(); expect(f.wake).not.toHaveBeenCalled();
  });

  it("keeps the copied fork visible if binding or queue acceptance fails", async () => {
    const f = fixture(); vi.mocked(f.lease.bindChild).mockRejectedValue(new Error("bind paused"));
    expect(await f.run()).toMatchObject({ state: "interrupted", forkId: "child" });
    expect(f.queue).not.toHaveBeenCalled(); expect(f.lease.release).toHaveBeenCalledWith({ closeChild: true });
    const g = fixture(); g.queue.mockRejectedValue(new Error("queue write failed"));
    expect(await g.run()).toMatchObject({ state: "interrupted", forkId: "child" });
    expect(g.fork).toHaveBeenCalledOnce(); expect(g.queue).toHaveBeenCalledOnce(); expect(g.wake).not.toHaveBeenCalled();
  });

  it("does not acknowledge or wake until unloaded preparation cleanup has actually joined", async () => {
    const f = fixture(); const gate = deferred(); vi.mocked(f.lease.release).mockImplementation(() => gate.promise);
    let acknowledged = false; const running = f.run().then(value => { acknowledged = true; return value; });
    await vi.waitFor(() => expect(f.lease.release).toHaveBeenCalledOnce());
    expect(acknowledged).toBe(false); expect(f.wake).not.toHaveBeenCalled();
    gate.resolve(); expect(await running).toMatchObject({ state: "queued", jobId: "message-job" });
    expect(f.wake).toHaveBeenCalledOnce();
  });

  it("retains the same failed-cleanup lease and does not repeat copying or queueing", async () => {
    const f = fixture(); vi.mocked(f.lease.release).mockRejectedValue(new Error("close ACK missing"));
    const result = await f.run();
    expect(result).toMatchObject({ state: "interrupted", forkId: "child" });
    expect(f.retain).toHaveBeenCalledExactlyOnceWith(f.lease);
    expect(f.fork).toHaveBeenCalledOnce(); expect(f.queue).toHaveBeenCalledOnce(); expect(f.wake).not.toHaveBeenCalled();
  });

  it("does not lose a confirmed queued job identity when later preparation cleanup fails", async () => {
    const f = fixture(); vi.mocked(f.lease.release).mockRejectedValue(new Error("close ACK missing"));
    expect(await f.run()).toMatchObject({ state: "interrupted", forkId: "child", jobId: "message-job" });
  });

  it("reports confirmed acceptance if a second cleanup ACK succeeds, without recreating or requeueing", async () => {
    const f = fixture(); vi.mocked(f.lease.release).mockRejectedValueOnce(new Error("first ACK delayed")).mockResolvedValue(undefined);
    expect(await f.run()).toMatchObject({ state: "queued", forkId: "child", jobId: "message-job" });
    expect(f.lease.release).toHaveBeenCalledTimes(2);
    expect(f.fork).toHaveBeenCalledOnce(); expect(f.queue).toHaveBeenCalledOnce(); expect(f.retain).not.toHaveBeenCalled();
  });

  it("retains an unused lease if both copying and unused-slot cleanup fail", async () => {
    const f = fixture(); f.fork.mockRejectedValue(new Error("copy failed")); vi.mocked(f.lease.release).mockRejectedValue(new Error("release failed"));
    expect(await f.run()).toMatchObject({ state: "interrupted" });
    expect(f.retain).toHaveBeenCalledExactlyOnceWith(f.lease); expect(f.queue).not.toHaveBeenCalled(); expect(f.fork).toHaveBeenCalledOnce();
  });

  it("does not lose a durable task receipt if the optional wake notification throws", async () => {
    const f = fixture(); f.wake.mockImplementation(() => { throw new Error("monitor notification failed"); });
    expect(await f.run()).toMatchObject({ state: "queued", forkId: "child", jobId: "message-job" });
    expect(f.fork).toHaveBeenCalledOnce(); expect(f.queue).toHaveBeenCalledOnce();
    expect(f.lease.release).toHaveBeenCalledOnce();
  });
});

describe("native spawn structured route", () => {
  it("accepts native agent.spawn and keeps existing blocking start backward compatible", () => {
    for (const action of ["spawn", "start"]) expect(normalizeStructuredAction({ kind: "agent", toolId: "agent.fork", action, arguments: { objective: "Actual objective" } }, "brain"))
      .toMatchObject({ kind: "agent", toolId: "agent.fork", action });
  });
  it("allows ordinary agent control tools without misclassifying them as fork creation", () => {
    for (const action of ["spawn", "list", "send", "read", "merge", "merge-status"]) expect(normalizeStructuredAction({ kind: "tool", toolId: "agent.fork", action, arguments: {} }, "brain"))
      .toMatchObject({ kind: "tool", toolId: "agent.fork", action });
    expect(normalizeStructuredAction({ kind: "tool", toolId: "agent.fork", action: "start", arguments: {} }, "brain")).toBeUndefined();
  });
  it("keeps periodic dispatch fenced while the copied child is still bound to preparation cleanup", async () => {
    const source = readFileSync("src/main/index.ts", "utf8");
    const tree = ts.createSourceFile("index.ts", source, ts.ScriptTarget.Latest, true);
    let classifier: ts.Expression | undefined;
    const visit = (node: ts.Node): void => {
      if (ts.isNewExpression(node) && node.expression.getText(tree) === "NativeAgentCoordinator") {
        const options = node.arguments?.[0];
        if (options && ts.isObjectLiteralExpression(options)) {
          const member = options.properties.find(property => ts.isPropertyAssignment(property) && property.name.getText(tree) === "childStatus");
          if (member && ts.isPropertyAssignment(member)) classifier = member.initializer;
        }
      }
      ts.forEachChild(node, visit);
    };
    visit(tree);
    if (!classifier) throw new Error("Current Main native-agent readiness classifier is missing.");
    const compiled = ts.transpileModule(`const classify = ${classifier.getText(tree)};`, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } }).outputText;
    let bound = true;
    const classify = new Function("service", "actions", "jobs", "agentForks", `${compiled}\nreturn classify;`)(
      { instanceStatus: async () => ({ phase: "unloaded" }) }, { isBusy: () => false }, { list: () => [] }, { isChild: () => bound }
    ) as (childId: string) => Promise<string>;
    expect(await classify("child")).toBe("unknown");
    bound = false;
    expect(await classify("child")).toBe("idle");
  });
});
