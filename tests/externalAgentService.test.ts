import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ExternalAgentService, type ExternalAgentAuthority, type ExternalAgentServiceOptions, type ExternalAgentToolOutcome } from "../src/main/externalAgentService";
import type { ExternalAgentHistory, ExternalAgentModelSession, ExternalAgentModelTurnInput, ExternalAgentModelTurnResult, ExternalAgentToolCall } from "../src/shared/externalAgents";
import { externalAgentExecutionAuthority, externalAgentToolGateway } from "../src/main/externalAgentToolGateway";
import { executeExternalAgentCommand } from "../src/main/externalAgentTools";
import * as agentProtocol from "../src/shared/externalAgents";
import type { ToolDescription } from "../src/shared/toolDescriptions";
import type { ToolPermissionRecord } from "../src/shared/types";

const roots: string[] = [];
const services: ExternalAgentService[] = [];
const time = "2026-11-15T10:00:00.000Z";
const final = (text = "Done."): ExternalAgentModelTurnResult => ({ text, toolCalls: [], complete: true });
const call = (id = "read-1"): ExternalAgentToolCall => ({ id, toolId: "files", action: "read", arguments: { path: "notes.md" } });
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
function required<T>(array: readonly T[], index = 0): T {
  const value = array[index]; if (value === undefined) throw new Error(`Missing fixture at ${index}.`); return value;
}
function abortable<T>(value: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const abort = () => { signal.removeEventListener("abort", abort); reject(signal.reason); };
    if (signal.aborted) { abort(); return; }
    signal.addEventListener("abort", abort, { once: true });
    value.then(result => { signal.removeEventListener("abort", abort); resolve(result); }, error => { signal.removeEventListener("abort", abort); reject(error); });
  });
}
async function fixture(options: { model?: Partial<ExternalAgentModelSession>; cap?: number; steps?: number } = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-external-agent-test-")); roots.push(root);
  for (const id of ["parent-a", "parent-b"]) await mkdir(join(root, id));
  const authority: ExternalAgentAuthority = { brainId: "parent-a", epoch: "owner-1", revision: "policy-1", enabled: true, maxConcurrent: options.cap ?? 2 };
  const model: ExternalAgentModelSession = {
    channel: "assistant", provider: "openai", model: "fixture-model", kind: "api", localResidentBytes: 0, maxOutputTokens: 128,
    assertCurrent: vi.fn(async () => {}), turn: vi.fn(async () => final()), close: vi.fn(async () => {}), ...options.model
  };
  const acquire = vi.fn<ExternalAgentServiceOptions["resources"]["acquire"]>(async () => ({ check: vi.fn(async () => {}), release: vi.fn(async () => {}) }));
  const execute = vi.fn<ExternalAgentServiceOptions["tools"]["execute"]>(async request => ({
    invocation: { brainId: request.brainId, toolId: request.call.toolId, action: request.call.action, arguments: request.call.arguments },
    result: { id: request.call.id, toolId: request.call.toolId, action: request.call.action, state: "complete", startedAt: time, finishedAt: time, output: { text: "file contents" } }
  }));
  const discover = vi.fn<ExternalAgentServiceOptions["tools"]["discover"]>(async () => [{ toolId: "files", action: "read", inputSchema: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } }]);
  const openModel = vi.fn<ExternalAgentServiceOptions["openModel"]>(async () => model);
  const config: ExternalAgentServiceOptions = {
    brainRoot: id => join(root, id), authority: async id => ({ ...authority, brainId: id }), openModel,
    tools: { discover, execute }, resources: { acquire }, admitWrite: vi.fn(async () => {}), now: () => new Date(time), toolStepsPerRun: options.steps
  };
  const service = new ExternalAgentService(config); services.push(service);
  return { root, service, config, authority, model, openModel, acquire, execute, discover };
}
async function state(service: ExternalAgentService, id: string, expected: string) {
  await vi.waitFor(async () => expect((await service.history("parent-a", id)).state).toBe(expected), { timeout: 3_000, interval: 5 });
}
function canonical(value: unknown): string {
  const sort = (item: unknown): unknown => Array.isArray(item) ? item.map(sort) : item && typeof item === "object"
    ? Object.fromEntries(Object.entries(item).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, sort(child)])) : item;
  return JSON.stringify(sort(value));
}
afterEach(async () => {
  for (const service of services.splice(0)) await service.close();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

describe("independent external agents", () => {
  it("takes a nested helper's optional context only from its spawning helper", async () => {
    const inputs: ExternalAgentModelTurnInput[] = [];
    const f = await fixture({ model: {
      parentExcerpt: async lines => ({ binding: "same", text: lines.map(l => l.text).join("\n") }),
      turn: async input => { inputs.push(input); return final("helper findings"); }
    } });
    f.config.parentPage = vi.fn(async () => ({ end: 0, lines: [{ kind: "task" as const, text: "private native task" }] }));
    const first = await f.service.start("parent-a", { requestId: "first", objective: "check outline" });
    await f.service.wait("parent-a", first.id);
    const child = await executeExternalAgentCommand(f.service, "parent-a", "start", { requestId: "nested", objective: "check labels",
      contextPolicy: "rolling" }, new AbortController().signal, async () => {}, first.id) as { id: string };
    expect((await f.service.wait("parent-a", child.id)).state).toBe("complete");
    expect(f.config.parentPage).not.toHaveBeenCalled();
    expect(inputs[1]!.messages.find(m => m.content.includes("Shared parent context"))?.content).toContain("check outline");
    expect(inputs[1]!.messages.some(m => m.content.includes("private native task"))).toBe(false);
  });
  it.each([["rolling", "5678"], ["truncate-middle", "1…78"]] as const)("fits shared context using %s after a provider refusal", async (contextPolicy, expected) => {
    const attempts: string[][] = [];
    const f = await fixture({ model: {
      parentExcerpt: async () => ({ binding: "connection", text: "12345678" }),
      turn: async input => {
        attempts.push(input.messages.filter(m => m.role === "user").map(m => m.content));
        if (attempts.length === 1) throw new agentProtocol.ExternalAgentContextOverflow();
        return final();
      }
    } });
    f.config.parentPage = async () => ({ end: 1, lines: [] });
    const run = await f.service.start("parent-a", { requestId: "fit", objective: "original objective", contextPolicy });
    expect((await f.service.wait("parent-a", run.id)).state).toBe("complete");
    expect(attempts).toEqual([
      [expect.stringContaining("12345678"), "original objective"],
      [expect.stringContaining(expected), "original objective"]
    ]);
    expect(f.execute).not.toHaveBeenCalled();
  });
  it("reads no parent history by default, bounds opt-in context at spawn, and never replays a changed snapshot", async () => {
    const inputs: ExternalAgentModelTurnInput[] = [];
    let parentText = "original parent context";
    const f = await fixture({ model: {
      parentExcerpt: async lines => ({ binding: "device/model", text: lines.map(l => l.text).join("") }),
      turn: async input => { inputs.push(input); return final(); }
    } });
    const pages = f.config.parentPage = vi.fn(async (_owner: string, end?: number) => ({
      end: end ?? 7, lines: end === undefined ? [] : [{ kind: "task" as const, text: parentText }]
    }));
    const bare = await f.service.start("parent-a", { requestId: "bare", objective: "summarize" });
    await f.service.wait("parent-a", bare.id); expect(pages).not.toHaveBeenCalled();
    expect(inputs[0]!.messages.filter(m => m.role === "user").map(m => m.content)).toEqual(["summarize"]);
    const started = await f.service.start("parent-a", { requestId: "opt-in", objective: "review", contextPolicy: "rolling" });
    await f.service.wait("parent-a", started.id);
    expect(pages).toHaveBeenCalledWith("parent-a", 7);
    expect(inputs[1]!.messages.some(m => m.role === "user" && m.content.includes(parentText))).toBe(true);
    expect(JSON.stringify(await f.service.history("parent-a", started.id))).not.toContain(parentText);
    parentText = "replacement private material";
    await f.service.send("parent-a", started.id, { requestId: "again", text: "continue" });
    await f.service.wait("parent-a", started.id);
    expect(inputs[2]!.messages.some(m => m.content.includes(parentText))).toBe(false);
    await expect(f.service.start("parent-a", { requestId: "opt-in", objective: "review", contextPolicy: "truncate-middle" })).rejects.toThrow(/reused/);
  });
  it("stops the exact active helper even when its launch crosses the stop queue", async () => {
    const f = await fixture(), saving = deferred<void>(), release = deferred<void>(), checkedStop = deferred<void>();
    let count = 0;
    f.config.uuid = () => `synthetic-${++count}`;
    vi.mocked(f.config.admitWrite).mockImplementationOnce(async () => { saving.resolve(); await release.promise; });
    vi.mocked(f.model.turn).mockImplementation((_input, signal) => abortable(new Promise<never>(() => {}), signal));
    const starting = f.service.start("parent-a", { requestId: "start-held", objective: "Fixture goal" });
    await saving.promise;
    const stopping = f.service.cancel("parent-a", "external-synthetic-1", async () => { checkedStop.resolve(); });
    await checkedStop.promise;
    release.resolve();
    await starting;
    expect((await stopping).state).toBe("cancelled");
    expect(f.service.activeCount("parent-a")).toBe(0);
  });

  it("rolls the oldest completed exchange out of model context after an exact context-limit rejection", async () => {
    const ContextOverflow = (agentProtocol as unknown as { ExternalAgentContextOverflow?: new () => Error }).ExternalAgentContextOverflow;
    const f = await fixture();
    const prompts: string[][] = [];
    vi.mocked(f.model.turn).mockImplementation(async input => {
      prompts.push(input.messages.slice(1).map(message => message.content));
      if (prompts.at(-1)?.includes("too old") && prompts.at(-1)?.includes("new task"))
        throw ContextOverflow ? new ContextOverflow() : new Error("Helper context does not fit");
      return final("reply");
    });
    const started = await f.service.start("parent-a", { requestId: "first", objective: "too old" });
    await state(f.service, started.id, "complete");
    await f.service.send("parent-a", started.id, { requestId: "second", text: "new task" });
    await state(f.service, started.id, "complete");
    expect(prompts).toEqual([["too old"], ["too old", "reply", "new task"], ["new task"]]);
    await f.service.send("parent-a", started.id, { requestId: "third", text: "follow up" });
    await state(f.service, started.id, "complete");
    expect(prompts.at(-1)).toEqual(["new task", "reply", "follow up"]);
    expect((await f.service.history("parent-a", started.id)).messages[0]?.content).toBe("too old");
  });
  it("can create, discover and use a newly approved model tool in the same agent task", async () => {
    const f = await fixture(), inputs: ExternalAgentModelTurnInput[] = [];
    const permissions: ToolPermissionRecord[] = ["agent.fork", "model-tools"].map(toolId => ({ toolId, label: toolId, level: "auto", updatedAt: time }));
    const descriptions: ToolDescription[] = [{ id: "model-tools", label: "Build tools", actions: ["publish"], source: "builtin", actionInputSchemas: { publish: { type: "object" } } }];
    f.config.authority = async owner => externalAgentExecutionAuthority(owner, { agentForkEnabled: true, agentMaxConcurrent: 2 }, permissions);
    const execute = vi.fn<Parameters<typeof externalAgentToolGateway>[1]["execute"]>(async (invocation, _trace, _id, _origin, context) => {
      if (invocation.toolId === "model-tools") {
        permissions.push({ toolId: "model-tool.created", label: "Created tool", level: "ask", updatedAt: time });
        descriptions.push({ id: "model-tool.created", label: "Created tool", actions: ["run"], source: "external", actionInputSchemas: { run: { type: "object" } } });
        await context?.originAuthority?.assertCurrent(); // Publishing commonly adds permission before installing the tool.
      }
      const needsApproval = invocation.toolId === "model-tool.created" && !invocation.approvalToken;
      if (invocation.approvalToken) expect(invocation.approvalToken).toBe("human-issued-token");
      return { id: "receipt", toolId: invocation.toolId, action: invocation.action, startedAt: time,
        state: needsApproval ? "approval-required" : "complete", ...(needsApproval ? { approvalToken: "human-issued-token" } : { output: { completed: true } }) };
    });
    f.config.tools = externalAgentToolGateway({ describeTools: async brainId => ({ brainId, tools: structuredClone(descriptions) }),
      listToolPermissions: async () => structuredClone(permissions) }, { execute });
    const calls: ExternalAgentToolCall[] = [
      { id: "create", toolId: "tools", action: "execute", arguments: { toolId: "model-tools", action: "publish", arguments: {} } },
      { id: "discover-new", toolId: "tools", action: "discover", arguments: { toolId: "model-tool.created" } },
      { id: "run-new", toolId: "tools", action: "execute", arguments: { toolId: "model-tool.created", action: "run", arguments: {} } }
    ];
    vi.mocked(f.model.turn).mockImplementation(async input => {
      inputs.push(input);
      const next = calls[inputs.length - 1];
      return next ? { text: "Working through the permissioned tools", toolCalls: [next] } : final("Done with the approved tool");
    });
    const started = await f.service.start("parent-a", { requestId: "create-and-use", objective: "Create a tool and use it" });
    await state(f.service, started.id, "waiting-approval");
    expect((await f.service.history("parent-a", started.id)).tools).toMatchObject([
      { state: "complete", invocation: { toolId: "model-tools" } },
      { state: "complete", result: { output: [expect.objectContaining({ id: "model-tool.created", permission: "ask" })] } },
      { state: "approval-required", invocation: { toolId: "model-tool.created" } }
    ]);
    expect(inputs.flatMap(input => input.messages).some(message => message.content.includes("human-issued-token"))).toBe(false);
    await f.service.approve("parent-a", started.id, "human-issued-token");
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete", turns: 4 });
    expect(execute).toHaveBeenCalledTimes(3);
    expect(inputs[0]!.messages[0]!.content).toContain("weight editing");
    expect(inputs[0]!.messages[0]!.content).not.toContain("cannot merge or edit");
  });
  it("does not impose a hidden 16-tool limit on default agent tasks", async () => {
    const f = await fixture();
    vi.mocked(f.model.turn).mockResolvedValueOnce({ text: "Inspecting the requested files", toolCalls: Array.from({ length: 20 }, (_, index) => call(`call-${index}`)) })
      .mockResolvedValue(final("All requested checks finished"));
    const started = await f.service.start("parent-a", { requestId: "no-hidden-limit", objective: "Inspect all twenty files" });
    await f.service.wait("parent-a", started.id);
    expect((await f.service.history("parent-a", started.id)).state).toBe("complete");
    expect(f.execute).toHaveBeenCalledTimes(20);
  });
  it("retains gateway calls unchanged beside their checked actual invocation in events and saved history", async () => {
    const f = await fixture(), inputs: ExternalAgentModelTurnInput[] = [];
    const invocation = { brainId: "parent-a", toolId: "system.files", action: "write", arguments: { path: "/allowed/note.md", content: "new" } };
    const outer: ExternalAgentToolCall = { id: "gateway-call", toolId: "tools", action: "execute", arguments: { toolId: invocation.toolId, action: invocation.action, arguments: invocation.arguments } };
    f.discover.mockResolvedValue([{ toolId: "tools", action: "execute", inputSchema: { type: "object" } }]);
    vi.mocked(f.model.turn).mockImplementation(async input => { inputs.push(input); return inputs.length === 1 ? { text: "Editing", toolCalls: [outer] } : final("Edited"); });
    f.execute.mockResolvedValue({ invocation, result: { id: "actual-write", toolId: invocation.toolId, action: invocation.action, state: "complete", startedAt: time, output: { written: true } } });
    const observed: unknown[] = []; f.service.subscribe(event => { if (event.tool?.result) observed.push(event.tool); });
    const started = await f.service.start("parent-a", { requestId: "gateway-display", objective: "Edit note" }); await f.service.wait("parent-a", started.id);
    const history = await f.service.history("parent-a", started.id);
    expect(required(history.tools)).toMatchObject({ call: outer, invocation, result: { toolId: "system.files", action: "write" } });
    expect(observed).toEqual(expect.arrayContaining([expect.objectContaining({ call: outer, invocation })]));
    expect(required(inputs, 1).messages).toEqual(expect.arrayContaining([expect.objectContaining({ role: "assistant", toolCalls: [outer] }), expect.objectContaining({ role: "tool", toolCallId: outer.id })]));
    expect(f.execute).toHaveBeenCalledOnce();
  });

  it("rejects stored resolved invocations with a foreign parent, mismatched receipt or approval authority", async () => {
    const f = await fixture(); let turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? { text: "Reading", toolCalls: [call()] } : final());
    const started = await f.service.start("parent-a", { requestId: "resolved-history", objective: "Read" }); await f.service.wait("parent-a", started.id);
    const saved = await f.service.history("parent-a", started.id), invocation = required(saved.tools).invocation!;
    expect(invocation).toMatchObject({ brainId: "parent-a", toolId: "files", action: "read" });
    const path = join(f.root, "parent-a", "external-agents", `${started.id}.json`);
    for (const invalid of [{ ...invocation, brainId: "parent-b" }, { ...invocation, action: "write" }, { ...invocation, approvalToken: "not-authority" }]) {
      const record = JSON.parse(JSON.stringify(saved)) as ExternalAgentHistory; required(record.tools).invocation = invalid;
      await writeFile(path, JSON.stringify({ record, sha256: createHash("sha256").update(canonical(record)).digest("hex") }));
      await expect(f.service.history("parent-a", started.id)).rejects.toThrow(/parent|authority|matching actual receipt/);
    }
    expect(f.execute).toHaveBeenCalledOnce();
  });

  it("runs a real structured model/tool/result loop bound to the exact parent and messages only", async () => {
    const f = await fixture(); const inputs: ExternalAgentModelTurnInput[] = [];
    vi.mocked(f.model.turn).mockImplementation(async (input, _signal, delta) => {
      inputs.push(input);
      if (inputs.length === 1) { await delta?.("Reading"); return { text: "Reading the note.", toolCalls: [call()] }; }
      return final("The note says hello.");
    });
    const events: string[] = []; const unsubscribe = f.service.subscribe(event => { if (event.delta) events.push(event.delta); });
    const started = await f.service.start("parent-a", { requestId: "start-1", objective: "Read my note" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete", lastText: "The note says hello.", kind: "external", mergePolicy: "messages-only", automaticLearning: false, turns: 2 });
    expect(f.execute).toHaveBeenCalledOnce();
    expect(required(f.execute.mock.calls)[0]).toMatchObject({ brainId: "parent-a", agentId: started.id, call: call() });
    expect(required(inputs, 1).messages).toEqual(expect.arrayContaining([expect.objectContaining({ role: "tool", toolCallId: "read-1", content: expect.stringContaining("file contents") })]));
    const history = await f.service.history("parent-a", started.id);
    expect(history.tools).toMatchObject([{ state: "complete", result: { state: "complete" } }]);
    expect(events).toEqual(["Reading"]); unsubscribe();
    const runAdmission = f.acquire.mock.calls.find(([request]) => request.purpose === "run");
    expect(runAdmission?.[0]).toMatchObject({ kind: "api", localModelBytes: 0, brainId: "parent-a" });
    expect(runAdmission?.[0].hostBytes).toBeLessThan(1024 * 1024);
  });

  it("uses the configured external concurrency limit and never invokes a native fork", async () => {
    const wait = deferred<ExternalAgentModelTurnResult>();
    const f = await fixture({ cap: 1, model: { turn: vi.fn((_input, signal) => abortable(wait.promise, signal)) } });
    const first = await f.service.start("parent-a", { requestId: "first", objective: "Wait" });
    await vi.waitFor(() => expect(f.model.turn).toHaveBeenCalledOnce());
    await expect(f.service.start("parent-a", { requestId: "second", objective: "Another" })).rejects.toThrow("concurrent-agent limit");
    expect(f.service.activeCount("parent-a")).toBe(1);
    expect(await f.service.cancel("parent-a", first.id)).toMatchObject({ state: "cancelled" });
    expect(f.service.activeCount("parent-a")).toBe(0);
    f.authority.enabled = false;
    await expect(f.service.start("parent-a", { requestId: "off", objective: "No" })).rejects.toThrow("disabled");
    expect(f.openModel).toHaveBeenCalledOnce();
  });

  it("fails closed for unknown local model memory but charges known local residency, not a brain copy", async () => {
    const unknown = await fixture({ model: { kind: "local", provider: "ollama", localResidentBytes: null } });
    const first = await unknown.service.start("parent-a", { requestId: "local-unknown", objective: "Hello" });
    expect(await unknown.service.wait("parent-a", first.id)).toMatchObject({ state: "failed", error: expect.stringContaining("memory is unknown") });
    expect(unknown.model.turn).not.toHaveBeenCalled();
    expect(unknown.acquire.mock.calls.some(([request]) => request.purpose === "run")).toBe(false);
    const known = await fixture({ model: { kind: "local", provider: "ollama", localResidentBytes: 123_456 } });
    const second = await known.service.start("parent-a", { requestId: "local-known", objective: "Hello" });
    await known.service.wait("parent-a", second.id);
    expect(known.acquire.mock.calls.find(([request]) => request.purpose === "run")?.[0]).toMatchObject({ localModelBytes: 123_456, kind: "local" });
  });

  it("waits for the exact actual inner invocation approval and never sends its token to the model", async () => {
    const f = await fixture(); let turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? { text: "Requesting read.", toolCalls: [call()] } : final("Read complete"));
    f.execute.mockImplementation(async request => {
      const invocation = { brainId: request.brainId, toolId: "filesystem", action: "read_text", arguments: { path: "/allowed/notes.md" } };
      return { invocation, result: { id: "actual-execution", toolId: invocation.toolId, action: invocation.action, startedAt: time,
        ...(request.approval ? { state: "complete" as const, finishedAt: time, output: { text: "approved text" } }
          : { state: "approval-required" as const, approvalToken: "issued-token", approvalExpiresAt: "2026-11-15T11:00:00.000Z" }) } };
    });
    const started = await f.service.start("parent-a", { requestId: "approval-run", objective: "Read" });
    await state(f.service, started.id, "waiting-approval");
    expect((await f.service.history("parent-a", started.id)).pendingApproval?.invocation).toMatchObject({ toolId: "filesystem", action: "read_text" });
    await expect(f.service.approve("parent-a", started.id, "wrong-token")).rejects.toThrow("no matching");
    expect(f.execute).toHaveBeenCalledOnce();
    await f.service.approve("parent-a", started.id, "issued-token");
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete" });
    expect(required(f.execute.mock.calls, 1)[0].approval).toMatchObject({ token: "issued-token", invocation: { brainId: "parent-a", toolId: "filesystem", action: "read_text", arguments: { path: "/allowed/notes.md" } } });
    expect(JSON.stringify(required(vi.mocked(f.model.turn).mock.calls, 1)[0])).not.toContain("issued-token");
    await expect(f.service.approve("parent-a", started.id, "issued-token")).rejects.toThrow("no matching");
  });

  it("cancels an approval wait without approving or repeating its tool", async () => {
    const f = await fixture(); vi.mocked(f.model.turn).mockResolvedValue({ text: "Need permission", toolCalls: [call()] });
    f.execute.mockImplementation(async request => ({ invocation: { brainId: request.brainId, toolId: "files", action: "read", arguments: request.call.arguments },
      result: { id: "pending", toolId: "files", action: "read", state: "approval-required", startedAt: time, approvalToken: "token" } }));
    const started = await f.service.start("parent-a", { requestId: "cancel-approval", objective: "Read" });
    await state(f.service, started.id, "waiting-approval");
    expect(await f.service.cancel("parent-a", started.id)).toMatchObject({ state: "cancelled" });
    expect(f.execute).toHaveBeenCalledOnce();
    expect((await f.service.history("parent-a", started.id)).pendingApproval).toBeUndefined();
  });

  it("rejects a tool not offered by the host and duplicate ids before dispatching any effect", async () => {
    const f = await fixture(); vi.mocked(f.model.turn).mockResolvedValue({ text: "No", toolCalls: [{ ...call(), toolId: "hidden" }] });
    const first = await f.service.start("parent-a", { requestId: "unoffered", objective: "Try" });
    expect(await f.service.wait("parent-a", first.id)).toMatchObject({ state: "failed", error: expect.stringContaining("not offered") });
    expect(f.execute).not.toHaveBeenCalled();
    vi.mocked(f.model.turn).mockResolvedValue({ text: "No", toolCalls: [call(), call()] });
    const second = await f.service.start("parent-a", { requestId: "duplicate", objective: "Try" });
    expect(await f.service.wait("parent-a", second.id)).toMatchObject({ state: "failed", error: expect.stringContaining("repeated") });
    expect(f.execute).not.toHaveBeenCalled();
  });

  it("checks current parent authority after delayed discovery before starting a model turn", async () => {
    const f = await fixture(); const ready = deferred<void>();
    f.discover.mockImplementation(async () => { await ready.promise; return []; });
    const started = await f.service.start("parent-a", { requestId: "revoke", objective: "Try" });
    await vi.waitFor(() => expect(f.discover).toHaveBeenCalledOnce());
    f.authority.revision = "revoked"; ready.resolve();
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "failed", error: expect.stringContaining("permissions or settings changed") });
    expect(f.model.turn).not.toHaveBeenCalled(); expect(f.execute).not.toHaveBeenCalled();
  });

  it("retains a real returned effect receipt even when authority changes during the effect", async () => {
    const f = await fixture(); vi.mocked(f.model.turn).mockResolvedValue({ text: "Read", toolCalls: [call()] });
    f.execute.mockImplementation(async request => { f.authority.revision = "changed"; return {
      invocation: { brainId: request.brainId, toolId: "files", action: "read", arguments: request.call.arguments },
      result: { id: "actual", toolId: "files", action: "read", state: "complete", startedAt: time, output: { actual: true } }
    }; });
    const started = await f.service.start("parent-a", { requestId: "effect-revoke", objective: "Read" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "failed" });
    expect((await f.service.history("parent-a", started.id)).tools).toMatchObject([{ state: "complete", result: { output: { actual: true } } }]);
    expect(f.model.turn).toHaveBeenCalledOnce();
  });

  it("steers an in-flight provider request without dispatching its stale tool proposals", async () => {
    const f = await fixture(); const first = deferred<ExternalAgentModelTurnResult>(); let turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async (_input, signal) => ++turns === 1 ? abortable(first.promise, signal) : final("New direction"));
    const started = await f.service.start("parent-a", { requestId: "start-steer", objective: "Old direction" });
    await vi.waitFor(() => expect(f.model.turn).toHaveBeenCalledOnce());
    await f.service.steer("parent-a", started.id, { requestId: "steer-1", text: "New direction" });
    first.resolve({ text: "Stale", toolCalls: [call()] });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete", lastText: "New direction" });
    expect(f.execute).not.toHaveBeenCalled();
    expect(required(vi.mocked(f.model.turn).mock.calls, 1)[0].messages).toEqual(expect.arrayContaining([expect.objectContaining({ role: "user", content: "New direction" })]));
  });

  it("queues a normal message for the next model step rather than losing it at completion", async () => {
    const f = await fixture(); const first = deferred<ExternalAgentModelTurnResult>(); let turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? first.promise : final("Second answer"));
    const started = await f.service.start("parent-a", { requestId: "queued-send", objective: "First" });
    await vi.waitFor(() => expect(f.model.turn).toHaveBeenCalledOnce());
    await f.service.send("parent-a", started.id, { requestId: "send-1", text: "Second" });
    first.resolve(final("First answer"));
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete", lastText: "Second answer", turns: 2 });
    expect(required(vi.mocked(f.model.turn).mock.calls, 1)[0].messages).toEqual(expect.arrayContaining([expect.objectContaining({ content: "Second", role: "user" })]));
  });

  it("supersedes an undispatched approval and the rest of its proposal batch when steered", async () => {
    const f = await fixture(); let turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? { text: "Two reads", toolCalls: [call("first"), call("second")] } : final("Following the replacement direction"));
    f.execute.mockImplementation(async request => ({ invocation: { brainId: request.brainId, toolId: "files", action: "read", arguments: request.call.arguments },
      result: { id: "pending-steer", toolId: "files", action: "read", state: "approval-required", startedAt: time, approvalToken: "old-token" } }));
    const started = await f.service.start("parent-a", { requestId: "steer-approval", objective: "Read twice" });
    await state(f.service, started.id, "waiting-approval");
    await f.service.steer("parent-a", started.id, { requestId: "instead", text: "Do not read either file." });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete", lastText: "Following the replacement direction" });
    expect(f.execute).toHaveBeenCalledOnce();
    const history = await f.service.history("parent-a", started.id);
    expect(history.tools).toHaveLength(2);
    expect(history.tools.every(event => event.state === "failed" && event.error?.includes("not dispatched"))).toBe(true);
    await expect(f.service.approve("parent-a", started.id, "old-token")).rejects.toThrow("no matching");
  });

  it("revalidates proposal generation after a nested permission await before effect dispatch", async () => {
    const f = await fixture(); const gate = deferred<void>(); let turns = 0, effects = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? { text: "Read", toolCalls: [call()] } : final("Steered safely"));
    f.execute.mockImplementation(async (request, _signal, assertCurrent) => {
      await gate.promise; await assertCurrent(); effects++;
      return { invocation: { brainId: request.brainId, toolId: "files", action: "read", arguments: request.call.arguments },
        result: { id: "should-not-run", toolId: "files", action: "read", state: "complete", startedAt: time } };
    });
    const started = await f.service.start("parent-a", { requestId: "await-steer", objective: "Read" });
    await vi.waitFor(() => expect(f.execute).toHaveBeenCalledOnce());
    await f.service.steer("parent-a", started.id, { requestId: "cancel-proposal", text: "Do something else." });
    gate.resolve();
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete", lastText: "Steered safely" });
    expect(effects).toBe(0);
  });

  it("yields at the visible tool-step budget and continues undispatched calls without replaying prior effects", async () => {
    const f = await fixture({ steps: 2 }); let turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? { text: "Three reads", toolCalls: [call("one"), call("two"), call("three")] } : final("All done"));
    const started = await f.service.start("parent-a", { requestId: "budget", objective: "Three reads" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "waiting", detail: expect.stringContaining("2 tool steps") });
    expect(f.execute).toHaveBeenCalledTimes(2);
    expect((await f.service.history("parent-a", started.id)).pendingCalls?.calls).toMatchObject([{ id: "three" }]);
    await f.service.continue("parent-a", started.id, { requestId: "continue-1" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete", lastText: "All done" });
    expect(f.execute.mock.calls.map(([request]) => request.call.id)).toEqual(["one", "two", "three"]);
    expect((await f.service.history("parent-a", started.id)).pendingCalls).toBeUndefined();
  });

  it("does not mark provider truncation as a completed task", async () => {
    const f = await fixture(); vi.mocked(f.model.turn).mockResolvedValue({ text: "Unfinished", toolCalls: [], finishReason: "max_tokens" });
    const started = await f.service.start("parent-a", { requestId: "truncated", objective: "Long" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "waiting", detail: expect.stringContaining("response was incomplete") });
  });

  it("deduplicates exact start/send requests and rejects reused ids with altered work", async () => {
    const f = await fixture(); const input = { requestId: "idempotent", objective: "Same" };
    const started = await f.service.start("parent-a", input); await f.service.wait("parent-a", started.id);
    expect((await f.service.start("parent-a", input)).id).toBe(started.id);
    expect(f.model.turn).toHaveBeenCalledOnce();
    await expect(f.service.start("parent-a", { ...input, objective: "Different" })).rejects.toThrow("reused");
    const send = { requestId: "idempotent-send", text: "Follow up" };
    await f.service.send("parent-a", started.id, send); await f.service.wait("parent-a", started.id);
    await f.service.send("parent-a", started.id, send);
    expect(f.model.turn).toHaveBeenCalledTimes(2);
    await expect(f.service.send("parent-a", started.id, { ...send, text: "Altered" })).rejects.toThrow("reused");
  });

  it("isolates identical session ids and approval tokens from another parent brain", async () => {
    const f = await fixture(); const started = await f.service.start("parent-a", { requestId: "owned", objective: "Private" });
    await f.service.wait("parent-a", started.id);
    await expect(f.service.history("parent-b", started.id)).rejects.toMatchObject({ code: "ENOENT" });
    await expect(f.service.approve("parent-b", started.id, "anything")).rejects.toThrow("no matching");
    expect(await f.service.list("parent-b")).toEqual([]);
  });

  it("retires interrupted durable work on restart without repeating a provider or tool effect", async () => {
    const f = await fixture(); const started = await f.service.start("parent-a", { requestId: "before-restart", objective: "Read" });
    await f.service.wait("parent-a", started.id); await f.service.close();
    const path = join(f.root, "parent-a", "external-agents", `${started.id}.json`);
    const wrapper = JSON.parse(await readFile(path, "utf8")) as { record: ExternalAgentHistory };
    const record = wrapper.record, proposed = call("interrupted-call");
    record.state = "waiting-tool";
    record.messages.push({ id: "interrupted-message", turnId: "interrupted-turn", role: "assistant", content: "Reading", toolCalls: [proposed], createdAt: time });
    record.tools.push({ id: "interrupted-event", turnId: "interrupted-turn", call: proposed, state: "requested", startedAt: time });
    record.pendingCalls = { turnId: "interrupted-turn", calls: [proposed] };
    await writeFile(path, JSON.stringify({ record, sha256: createHash("sha256").update(canonical(record)).digest("hex") }));
    const restarted = new ExternalAgentService(f.config); services.push(restarted);
    expect(required(await restarted.list("parent-a"))).toMatchObject({ state: "interrupted", error: expect.stringContaining("No provider or tool request was replayed") });
    expect(f.model.turn).toHaveBeenCalledOnce(); expect(f.execute).not.toHaveBeenCalled();
    const history = await restarted.history("parent-a", started.id);
    expect(history.pendingCalls).toBeUndefined();
    expect(required(history.tools)).toMatchObject({ state: "interrupted" });
    expect(history.messages).toEqual(expect.arrayContaining([expect.objectContaining({ role: "tool", toolCallId: "interrupted-call", content: expect.stringContaining("interrupted") })]));
    await restarted.continue("parent-a", started.id, { requestId: "explicit-continue" });
    await restarted.wait("parent-a", started.id);
    expect(f.execute).not.toHaveBeenCalled();
  });

  it("detects durable history tampering before using its context", async () => {
    const f = await fixture(); const started = await f.service.start("parent-a", { requestId: "checksum", objective: "Original" });
    await f.service.wait("parent-a", started.id);
    const path = join(f.root, "parent-a", "external-agents", `${started.id}.json`);
    const wrapper = JSON.parse(await readFile(path, "utf8")) as { record: ExternalAgentHistory; sha256: string };
    wrapper.record.objective = "Tampered"; await writeFile(path, JSON.stringify(wrapper));
    await expect(f.service.history("parent-a", started.id)).rejects.toThrow("checksum");
    expect(f.model.turn).toHaveBeenCalledOnce();
  });

  it("joins local model cleanup before releasing RCC or its occupied slot", async () => {
    const response = deferred<ExternalAgentModelTurnResult>(), close = deferred<void>();
    const f = await fixture({ cap: 1, model: { turn: vi.fn((_input, signal) => abortable(response.promise, signal)), close: vi.fn(() => close.promise) } });
    const released = vi.fn(async () => {});
    f.acquire.mockImplementation(async () => ({ check: vi.fn(async () => {}), release: released }));
    const started = await f.service.start("parent-a", { requestId: "join-cleanup", objective: "Wait" });
    await vi.waitFor(() => expect(f.model.turn).toHaveBeenCalledOnce());
    const cancelling = f.service.cancel("parent-a", started.id);
    await vi.waitFor(() => expect(f.model.close).toHaveBeenCalledOnce());
    expect(released).not.toHaveBeenCalled(); expect(f.service.activeCount("parent-a")).toBe(1);
    close.resolve(); await cancelling;
    expect(released).toHaveBeenCalledOnce(); expect(f.service.activeCount("parent-a")).toBe(0);
  });

  it("does not lose a message arriving while the previous run is closing its model", async () => {
    const gate = deferred<void>(); const close = vi.fn<ExternalAgentModelSession["close"]>().mockImplementationOnce(() => gate.promise).mockResolvedValue(undefined);
    const f = await fixture({ model: { close } }); let turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => final(++turns === 1 ? "First finished" : "Follow-up finished"));
    const started = await f.service.start("parent-a", { requestId: "finishing-start", objective: "First" });
    await vi.waitFor(() => expect(close).toHaveBeenCalledOnce());
    let delivered = false;
    const sending = f.service.send("parent-a", started.id, { requestId: "finishing-send", text: "Follow up" }).then(value => { delivered = true; return value; });
    await new Promise(resolve => setTimeout(resolve, 10));
    expect(delivered).toBe(false);
    gate.resolve(); await sending;
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete", lastText: "Follow-up finished", turns: 2 });
    expect(required(vi.mocked(f.model.turn).mock.calls, 1)[0].messages).toEqual(expect.arrayContaining([expect.objectContaining({ role: "user", content: "Follow up" })]));
  });

  it("retains its slot on unconfirmed cleanup and can retry that same cleanup without rerunning the model", async () => {
    const close = vi.fn<ExternalAgentModelSession["close"]>().mockRejectedValueOnce(new Error("not stopped")).mockResolvedValue(undefined);
    const f = await fixture({ cap: 1, model: { close } });
    const started = await f.service.start("parent-a", { requestId: "cleanup-failure", objective: "Hello" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "failed", error: expect.stringContaining("cleanup could not be confirmed") });
    expect(f.service.activeCount("parent-a")).toBe(1);
    await expect(f.service.send("parent-a", started.id, { requestId: "too-soon", text: "Again" })).rejects.toThrow("cleanup is unconfirmed");
    await f.service.cancel("parent-a", started.id);
    expect(f.service.activeCount("parent-a")).toBe(0); expect(f.model.turn).toHaveBeenCalledOnce(); expect(close).toHaveBeenCalledTimes(2);
  });

  it("treats a thrown tool call as an unconfirmed outcome, not success or an automatic retry", async () => {
    const f = await fixture(); vi.mocked(f.model.turn).mockResolvedValue({ text: "Read", toolCalls: [call()] });
    f.execute.mockRejectedValue(new Error("connection lost after dispatch"));
    const started = await f.service.start("parent-a", { requestId: "unknown-effect", objective: "Read" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "interrupted" });
    const history = await f.service.history("parent-a", started.id);
    expect(required(history.tools)).toMatchObject({ state: "interrupted", error: expect.stringContaining("not confirmed") });
    expect(f.execute).toHaveBeenCalledOnce(); expect(f.model.turn).toHaveBeenCalledOnce();
    expect(history.pendingCalls).toBeUndefined();
    vi.mocked(f.model.turn).mockResolvedValue(final("The previous effect needs inspection, not repetition."));
    await f.service.continue("parent-a", started.id, { requestId: "review-unknown" });
    await f.service.wait("parent-a", started.id);
    expect(f.execute).toHaveBeenCalledOnce();
  });

  it("rejects an approval receipt whose actual parent invocation changes", async () => {
    const f = await fixture(); vi.mocked(f.model.turn).mockResolvedValue({ text: "Read", toolCalls: [call()] });
    f.execute.mockImplementation(async request => {
      const invocation = { brainId: request.approval ? "parent-b" : request.brainId, toolId: "files", action: "read", arguments: request.call.arguments };
      const result: ExternalAgentToolOutcome["result"] = { id: "approval", toolId: "files", action: "read", state: request.approval ? "complete" : "approval-required", startedAt: time, approvalToken: "fixed" };
      return { invocation, result };
    });
    const started = await f.service.start("parent-a", { requestId: "wrong-owner", objective: "Read" });
    await state(f.service, started.id, "waiting-approval");
    await f.service.approve("parent-a", started.id, "fixed");
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "interrupted", error: expect.stringContaining("changed its parent") });
  });

  it("yields on typed RCC pressure and resumes only after an explicit continuation", async () => {
    const f = await fixture({ model: { kind: "local", provider: "ollama", localResidentBytes: 1234, resourceKey: "opaque-model-identity" } });
    let blocked = true;
    f.acquire.mockImplementation(async request => {
      if (request.purpose === "run" && blocked) { const error = new Error("Allocate more RCC or reduce other work."); error.name = "ExternalAgentResourcePressure"; throw error; }
      return { check: vi.fn(async () => {}), release: vi.fn(async () => {}) };
    });
    const started = await f.service.start("parent-a", { requestId: "resource-pause", objective: "Hello" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "waiting", detail: expect.stringContaining("Allocate more RCC") });
    expect(f.model.turn).not.toHaveBeenCalled();
    expect(f.acquire.mock.calls.find(([request]) => request.purpose === "run")?.[0]).toMatchObject({ modelKey: "opaque-model-identity", localModelBytes: 1234 });
    blocked = false;
    await f.service.continue("parent-a", started.id, { requestId: "resource-continue" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "complete" });
    expect(f.model.turn).toHaveBeenCalledOnce();
  });

  it("does not replay a confirmed effect if saving its receipt temporarily fails", async () => {
    const f = await fixture(); let failWrite = false, turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? { text: "Read", toolCalls: [call()] } : final("Review retained result"));
    vi.mocked(f.config.admitWrite).mockImplementation(async () => { if (failWrite) { failWrite = false; throw new Error("temporary receipt storage pressure"); } });
    f.execute.mockImplementation(async request => {
      failWrite = true;
      return { invocation: { brainId: request.brainId, toolId: "files", action: "read", arguments: request.call.arguments },
        result: { id: "confirmed", toolId: "files", action: "read", state: "complete", startedAt: time, output: { actual: true } } };
    });
    const started = await f.service.start("parent-a", { requestId: "receipt-failure", objective: "Read" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "failed" });
    const history = await f.service.history("parent-a", started.id);
    expect(required(history.tools)).toMatchObject({ state: "complete", result: { output: { actual: true } } });
    expect(history.pendingCalls).toBeUndefined();
    await f.service.continue("parent-a", started.id, { requestId: "receipt-review" }); await f.service.wait("parent-a", started.id);
    expect(f.execute).toHaveBeenCalledOnce();
  });

  it("invalidates a start still awaiting authority when its parent closes", async () => {
    const f = await fixture(); const gate = deferred<void>(), entered = deferred<void>();
    f.config.authority = async id => { entered.resolve(); await gate.promise; return { ...f.authority, brainId: id }; };
    const starting = f.service.start("parent-a", { requestId: "close-race", objective: "Must not start late" });
    void starting.catch(() => undefined);
    await entered.promise;
    const closing = f.service.closeOwner("parent-a");
    gate.resolve();
    await expect(starting).rejects.toThrow(/closing|lifetime changed/);
    await closing;
    expect(f.openModel).not.toHaveBeenCalled(); expect(f.execute).not.toHaveBeenCalled();
    expect(f.service.activeCount("parent-a")).toBe(0);
  });

  it("round-trips opaque provider signatures without making them invocation arguments", async () => {
    const f = await fixture(); let turns = 0;
    const signed = { ...call(), providerMetadata: { thoughtSignature: "opaque-gemini-signature" } };
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? { text: "Read", toolCalls: [signed] } : final("Done"));
    const started = await f.service.start("parent-a", { requestId: "signed", objective: "Read" });
    await f.service.wait("parent-a", started.id);
    expect(required((await f.service.history("parent-a", started.id)).tools).call.providerMetadata).toEqual(signed.providerMetadata);
    expect(required(vi.mocked(f.model.turn).mock.calls, 1)[0].messages).toEqual(expect.arrayContaining([expect.objectContaining({ role: "assistant", toolCalls: [signed] })]));
    expect(required(f.execute.mock.calls)[0].call.arguments).toEqual({ path: "notes.md" });
    expect(required((await f.service.history("parent-a", started.id)).tools).result).not.toHaveProperty("providerMetadata");
  });

  it("never dispatches apparently valid calls from an incomplete provider response", async () => {
    const f = await fixture(); let turns = 0;
    vi.mocked(f.model.turn).mockImplementation(async () => ++turns === 1 ? { text: "Partial plan", toolCalls: [call()], complete: false, finishReason: "max_tokens" } : final("No partial action was run"));
    const started = await f.service.start("parent-a", { requestId: "partial-calls", objective: "Read" });
    expect(await f.service.wait("parent-a", started.id)).toMatchObject({ state: "waiting" });
    const history = await f.service.history("parent-a", started.id);
    expect(history.pendingCalls).toBeUndefined(); expect(history.tools).toEqual([]);
    expect(required(history.incompleteProposals ?? []).toolCalls).toEqual([call()]);
    expect(f.execute).not.toHaveBeenCalled();
    await f.service.continue("parent-a", started.id, { requestId: "complete-only" }); await f.service.wait("parent-a", started.id);
    expect(f.execute).not.toHaveBeenCalled();
    expect(required(vi.mocked(f.model.turn).mock.calls, 1)[0].messages.some(message => message.toolCalls?.length)).toBe(false);
  });
});
