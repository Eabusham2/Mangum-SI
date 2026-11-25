/** Inert Clock/tool/process snapshots only. No providers, OS probes or brains. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { TriggerWatchService, triggerAppObservation, triggerCursorArguments, triggerToolObservation, type TriggerWatchOptions } from "../src/main/triggerWatchService";
import { validateTriggerWatchSpec, type TriggerObservation, type TriggerWatchRuntime, type TriggerSource } from "../src/shared/triggers";
import type { ScheduleRecord, ClockWorkspaceEvent } from "../src/shared/clock";
import type { ToolExecutionResult, ToolInvocation } from "../src/shared/types";
import type { RunningApplication, SystemAppsSnapshot } from "../src/shared/systemApps";

const live: TriggerWatchService[] = [];
afterEach(async () => { for (const service of live.splice(0)) await service.close(); });
const at = "2026-11-18T12:00:00.000Z", permission = "a".repeat(64);
const source: Extract<TriggerSource, { kind: "tool" }> = { kind: "tool", toolId: "fixture.read", action: "snapshot", arguments: {}, everyMs: 1000, retrySafe: true };
function record(id = "watch-one", brainId = "brain-one", selected: TriggerSource = source): ScheduleRecord {
  return { id, brainId, label: "Fixture source", revision: 1, kind: "event", state: "active", delivery: "notify", task: "", timeZone: "UTC",
    loadWhenDue: false, eventKey: `trigger.${id}`, missedPolicy: "coalesce", nextIndex: 0, authorizationRevision: permission,
    createdAt: at, updatedAt: at, trigger: validateTriggerWatchSpec({ version: 1, source: selected }) };
}
type Status = Pick<TriggerWatchRuntime, "status" | "lastCheckAt" | "nextCheckAt" | "error">;
class FakeClock {
  readonly rows = new Map<string, ScheduleRecord>();
  readonly listeners = new Set<(event: ClockWorkspaceEvent) => void>();
  count = 0;
  constructor(rows: ScheduleRecord[]) { for (const row of rows) this.rows.set(row.id, structuredClone(row)); }
  emit(brainId: string): void { for (const listener of this.listeners) listener({ brainId, type: "changed", at }); }
  subscribe = (listener: (event: ClockWorkspaceEvent) => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  watchRecords = vi.fn(async (brainId: string) => structuredClone([...this.rows.values()].filter(row => row.brainId === brainId)));
  beginWatchPoll = vi.fn(async (_brain: string, id: string, revision: number) => {
    const row = this.rows.get(id)!;
    if (row.state !== "active" || row.pendingPaused || row.revision !== revision || row.watchRuntime?.pollAttempt) return { claimed: false, observationId: "", reason: "not-current" };
    const observationId = `poll-${++this.count}`;
    row.watchRuntime = { ...row.watchRuntime, pollAttempt: { observationId, sessionId: "host", startedAt: at, state: "polling" } };
    return { claimed: true, observationId };
  });
  acceptWatchObservation = vi.fn(async (_brain: string, id: string, revision: number, observation: TriggerObservation) => {
    const row = this.rows.get(id)!;
    if (row.revision !== revision || row.state !== "active" || row.watchRuntime?.pollAttempt?.observationId !== observation.observationId) return { accepted: false, duplicate: false, occurrencesCreated: 0 };
    row.watchRuntime = { ...row.watchRuntime, initialized: true, sourceRevision: observation.sourceRevision, checkpoint: structuredClone(observation.checkpoint) };
    delete row.watchRuntime.pollAttempt;
    return { accepted: true, duplicate: false, occurrencesCreated: 0, checkpoint: observation.checkpoint };
  });
  releaseWatchPoll = vi.fn(async (_brain: string, id: string, revision: number, observationId: string) => {
    const row = this.rows.get(id)!;
    if (row.revision !== revision || row.watchRuntime?.pollAttempt?.observationId !== observationId) return false;
    delete row.watchRuntime.pollAttempt; return true;
  });
  updateWatchStatus = vi.fn(async (brainId: string, id: string, revision: number, status: Status) => {
    const row = this.rows.get(id)!;
    if (row.revision !== revision) return false;
    row.watchRuntime = { ...row.watchRuntime, ...structuredClone(status) };
    if (["approval-required", "review-required"].includes(status.status?.state ?? "")) { row.state = "paused"; row.pendingPaused = true; }
    this.emit(brainId); return true;
  });
  execute = vi.fn(async () => ({ duplicate: false, occurrencesCreated: 0 }));
}
type Execute = TriggerWatchOptions["tools"]["execute"];
type Context = NonNullable<Parameters<Execute>[4]>;
function result(invocation: ToolInvocation, patch: Partial<ToolExecutionResult> = {}): ToolExecutionResult {
  return { id: "tool-result", toolId: invocation.toolId, action: invocation.action, state: "complete", dispatchStarted: true, startedAt: at, output: { value: 1 }, ...patch };
}
function fixture(rows = [record()]) {
  let now = Date.parse(at), sourceRevision = "source-one", enabled = true, policyRevision = permission, admission = true;
  const clock = new FakeClock(rows), errors: Array<{ error: Error; brainId: string }> = [];
  let handler = async (invocation: ToolInvocation, _context: Context): Promise<ToolExecutionResult> => result(invocation);
  const execute = vi.fn<Execute>(async (...args) => { const context = args[4]!; await context.originAuthority!.assertCurrent(); return handler(args[0], context); });
  const tools = { execute, cancelAndWait: vi.fn(async () => undefined), invalidateApproval: vi.fn() } as unknown as TriggerWatchOptions["tools"];
  const options: TriggerWatchOptions = { clock: clock as unknown as TriggerWatchOptions["clock"], tools,
    sourceRevision: vi.fn(async () => sourceRevision), authority: vi.fn(async () => ({ enabled, revision: policyRevision })),
    admissionOpen: () => admission, checkResources: vi.fn(async () => undefined), now: () => new Date(now), onError: (error, brainId) => errors.push({ error, brainId }) };
  const watcher = new TriggerWatchService(options); live.push(watcher);
  return { clock, tools, options, watcher, errors, advance: (ms: number) => { now += ms; }, handler: (next: typeof handler) => { handler = next; },
    identity: (value: string) => { sourceRevision = value; }, enabled: (value: boolean) => { enabled = value; },
    permission: (value: string) => { policyRevision = value; }, admission: (value: boolean) => { admission = value; },
    async run() { await watcher.tick(); await watcher.settle(); await Promise.resolve(); },
    async resume(id = rows[0]!.id) { const row = clock.rows.get(id)!; row.revision++; row.state = "active"; row.pendingPaused = false; row.watchRuntime = {}; clock.emit(row.brainId); await watcher.recover([row.brainId]); }
  };
}
const app = (id: string, path = "/opt/Editor"): RunningApplication => ({ id, pid: Number(id.replace(/\D/g, "")) || 1, name: "Editor", path, startedAt: at });
const snapshot = (applications: RunningApplication[]): SystemAppsSnapshot => ({ scope: "running-processes", observedAt: at, applications, processResidentRequired: true });

describe("host watch decoding and cursor boundaries", () => {
  it("decodes only authored result paths and raw items, preserving cursor arguments and distinct fallback array IDs", () => {
    const selected: typeof source = { ...source, arguments: { paging: { after: null }, unchanged: "keep" }, resultPath: ["content", 0, "text"], parseJson: true,
      itemsPath: ["events"], idPath: ["id"], cursor: { inputPath: ["paging", "after"], outputPath: ["next"] } };
    const observed = triggerToolObservation(selected, { content: [{ text: JSON.stringify({ events: [{ id: "mail-1", subject: "receipt" }], next: "cursor-1" }) }] }, undefined);
    expect(observed.events).toEqual([{ id: "mail-1", data: { id: "mail-1", subject: "receipt" } }]);
    expect(observed.checkpoint).toEqual({ cursor: "cursor-1" });
    expect(triggerCursorArguments(selected.arguments, selected.cursor!.inputPath, "cursor-1")).toEqual({ paging: { after: "cursor-1" }, unchanged: "keep" });
    expect(selected.arguments).toEqual({ paging: { after: null }, unchanged: "keep" });
    const fallback = triggerToolObservation(source, [{ value: 1 }, { value: 2 }], undefined);
    expect(new Set(fallback.events.map(event => event.id)).size).toBe(2);
    expect(triggerToolObservation(source, { value: 2 }, undefined).events[0]!.id).toBe("value");
    expect(triggerToolObservation(selected, { content: [{ text: JSON.stringify({ events: [] }) }] }, observed.checkpoint).checkpoint).toEqual({});
    expect(() => triggerCursorArguments({ paging: 1 }, ["paging", "after"], "cursor")).toThrow(/scalar/);
    expect(() => triggerCursorArguments({}, ["__proto__", "polluted"], true)).toThrow(/Unsafe/);
  });

  it("builds process-birth/exit deltas and compares executable paths exactly", () => {
    const selected = { kind: "app" as const, everyMs: 1000, event: "opened" as const, match: { name: "editor", path: "/opt/Editor" } };
    const first = triggerAppObservation(selected, snapshot([app("pid-1"), app("pid-9", "/opt/editor")]), undefined);
    expect(first.events.map(event => event.id)).toEqual(["pid-1"]);
    const next = triggerAppObservation(selected, snapshot([app("pid-1"), app("pid-2")]), first.checkpoint);
    expect(next.events.map(event => event.id)).toEqual(["pid-2"]);
    const closed = triggerAppObservation({ ...selected, event: "closed" }, snapshot([app("pid-2")]), first.checkpoint);
    expect(closed.events).toEqual([{ id: "pid-1", data: { ...app("pid-1"), running: false, event: "closed", observedAt: at } }]);
  });
});

describe("inert host watcher ownership and lifecycle", () => {
  it("keeps polling independent of a loaded brain and commits decoded checkpoints before the next call", async () => {
    const selected: typeof source = { ...source, arguments: { after: "initial" }, itemsPath: ["events"], idPath: ["id"], cursor: { inputPath: ["after"], outputPath: ["next"] } };
    const f = fixture([record("watch-one", "brain-one", selected)]); let calls = 0;
    f.handler(async invocation => result(invocation, { output: { events: [{ id: `mail-${++calls}`, raw: true }], next: `cursor-${calls}` } }));
    await f.watcher.recover(["brain-one"]); await f.run();
    expect(f.tools.execute).toHaveBeenCalledTimes(1);
    expect(f.clock.acceptWatchObservation.mock.calls[0]![3].events[0]!.data).toEqual({ id: "mail-1", raw: true });
    f.advance(1001); await f.run();
    expect(f.tools.execute).toHaveBeenCalledTimes(2);
    expect(vi.mocked(f.tools.execute).mock.calls[1]![0].arguments).toEqual({ after: "cursor-1" });
    expect(f.clock.rows.get("watch-one")!.watchRuntime?.checkpoint).toEqual({ cursor: "cursor-2" });
    expect(f.errors).toEqual([]);
  });

  it("invalidates an approval bearer, pauses without recurring asks, and permits explicit resume", async () => {
    const f = fixture(); f.handler(async invocation => result(invocation, { state: "approval-required", dispatchStarted: undefined, approvalToken: "inert-bearer" }));
    await f.watcher.recover(["brain-one"]); await f.run();
    expect(f.tools.invalidateApproval).toHaveBeenCalledWith("brain-one", "inert-bearer");
    expect(f.clock.rows.get("watch-one")!.state).toBe("paused");
    f.advance(60000); await f.run(); await f.run();
    expect(f.tools.execute).toHaveBeenCalledTimes(1);
    f.handler(async invocation => result(invocation)); await f.resume(); await f.run();
    expect(f.tools.execute).toHaveBeenCalledTimes(2);
  });

  it.each([true, false])("retries dispatched failures only when source retrySafe=%s", async retrySafe => {
    const f = fixture([record("watch-one", "brain-one", { ...source, retrySafe })]);
    f.handler(async invocation => result(invocation, { state: "failed", error: "uncertain source outcome" }));
    await f.watcher.recover(["brain-one"]); await f.run();
    const row = f.clock.rows.get("watch-one")!;
    expect(row.state).toBe(retrySafe ? "active" : "paused");
    expect(row.watchRuntime?.pollAttempt === undefined).toBe(retrySafe);
    f.advance(5001); await f.run();
    expect(f.tools.execute).toHaveBeenCalledTimes(retrySafe ? 2 : 1);
  });

  it("pauses source-identity and permission revisions before issuing another tool call", async () => {
    const f = fixture(); await f.watcher.recover(["brain-one"]); await f.run();
    f.identity("new-account-or-schema"); f.advance(1001); await f.run();
    expect(f.tools.execute).toHaveBeenCalledTimes(1);
    expect(f.clock.rows.get("watch-one")!.watchRuntime?.status?.state).toBe("review-required");
    await f.resume(); f.permission("b".repeat(64)); await f.run();
    expect(f.tools.execute).toHaveBeenCalledTimes(1);
    expect(f.clock.rows.get("watch-one")!.state).toBe("paused");
  });

  it("releases safe cancelled source work and joins its request before shutdown completes", async () => {
    const f = fixture(); let entered = false;
    f.handler(async (_invocation, context) => new Promise((_resolve, reject) => {
      entered = true; context.originAuthority!.signal.addEventListener("abort", () => reject(new Error("inert source aborted")), { once: true });
    }));
    await f.watcher.recover(["brain-one"]); await f.watcher.tick();
    await vi.waitFor(() => expect(entered).toBe(true));
    await f.watcher.checkpointBeforeQuit();
    expect(f.tools.cancelAndWait).toHaveBeenCalled();
    expect(f.clock.rows.get("watch-one")!.watchRuntime?.pollAttempt).toBeUndefined();
    expect(f.clock.rows.get("watch-one")!.state).toBe("active");
    f.advance(60000); await f.run(); expect(f.tools.execute).toHaveBeenCalledTimes(1);
  });

  it("backs off malformed cursor arguments without issuing a source or rereading future owners", async () => {
    const row = record("watch-one", "brain-one", { ...source, arguments: { paging: 7 }, cursor: { inputPath: ["paging", "after"], outputPath: ["next"] } });
    row.watchRuntime = { checkpoint: { cursor: "next" } };
    const f = fixture([row]); await f.watcher.recover(["brain-one"]); await f.run();
    expect(f.tools.execute).not.toHaveBeenCalled(); expect(f.clock.rows.get(row.id)!.watchRuntime?.error).toMatch(/scalar/);
    const reads = f.clock.watchRecords.mock.calls.length;
    for (let index = 0; index < 10; index++) { f.advance(100); await f.watcher.tick(); }
    expect(f.clock.watchRecords).toHaveBeenCalledTimes(reads);
    expect(f.errors).toEqual([]);
  });

  it("isolates a failing owner and backs it off while another owner completes normally", async () => {
    const f = fixture([record("watch-a", "brain-a"), record("watch-b", "brain-b")]);
    const authority = f.options.authority;
    f.options.authority = vi.fn(async brainId => { if (brainId === "brain-a") throw new Error("owner resource measurement unavailable"); return authority(brainId); });
    await f.watcher.recover(["brain-a", "brain-b"]); await f.run();
    expect(vi.mocked(f.tools.execute).mock.calls.map(call => call[0].brainId)).toEqual(["brain-b"]);
    expect(f.errors).toHaveLength(1); expect(f.errors[0]!.brainId).toBe("brain-a");
    for (let index = 0; index < 10; index++) { f.advance(100); await f.watcher.tick(); }
    expect(f.errors).toHaveLength(1);
  });

  it("retries an initial temporary metadata failure after backoff without an unrelated event", async () => {
    const f = fixture();
    f.clock.watchRecords.mockRejectedValueOnce(new Error("temporary metadata admission"));
    await f.watcher.recover(["brain-one"]);
    expect(f.errors).toHaveLength(1);
    for (let index = 0; index < 10; index++) { f.advance(100); await f.watcher.tick(); }
    expect(f.clock.watchRecords).toHaveBeenCalledTimes(1);
    f.advance(5001); await f.run();
    expect(f.tools.execute).toHaveBeenCalledTimes(1);
  });

  it("backs off disabled schedule authority instead of inspecting it every host tick", async () => {
    const f = fixture(); f.enabled(false); await f.watcher.recover(["brain-one"]); await f.run();
    for (let index = 0; index < 10; index++) { f.advance(100); await f.watcher.tick(); }
    expect(f.options.authority).toHaveBeenCalledTimes(1);
    expect(f.clock.watchRecords).toHaveBeenCalledTimes(1);
    f.enabled(true); f.advance(5001); await f.run(); expect(f.tools.execute).toHaveBeenCalledTimes(1);
  });

  it("prunes an owner whose last watch disappeared without continuing metadata scans", async () => {
    const f = fixture(); await f.watcher.recover(["brain-one"]); f.clock.rows.clear();
    await f.run(); const reads = f.clock.watchRecords.mock.calls.length;
    for (let index = 0; index < 10; index++) { f.advance(100); await f.watcher.tick(); }
    expect(f.clock.watchRecords).toHaveBeenCalledTimes(reads); expect(f.tools.execute).not.toHaveBeenCalled();
  });

  it("does not reopen metadata for an owner whose only watch is already active", async () => {
    const f = fixture(); let entered = false;
    f.handler(async (_call, context) => new Promise((_resolve, reject) => {
      entered = true; context.originAuthority!.signal.addEventListener("abort", () => reject(new Error("stopped")), { once: true });
    }));
    await f.watcher.recover(["brain-one"]); await f.watcher.tick(); await vi.waitFor(() => expect(entered).toBe(true));
    const reads = f.clock.watchRecords.mock.calls.length;
    for (let index = 0; index < 10; index++) { f.advance(100); await f.watcher.tick(); }
    expect(f.clock.watchRecords).toHaveBeenCalledTimes(reads);
    await f.watcher.checkpointBeforeQuit();
  });

  it("aborts and joins a retired revision without allowing its late status to pause a replacement", async () => {
    const f = fixture(); let entered = false;
    f.handler(async (_call, context) => new Promise((_resolve, reject) => {
      entered = true; context.originAuthority!.signal.addEventListener("abort", () => reject(new Error("retired revision")), { once: true });
    }));
    await f.watcher.recover(["brain-one"]); await f.watcher.tick(); await vi.waitFor(() => expect(entered).toBe(true));
    const replacement = f.clock.rows.get("watch-one")!; replacement.revision++; replacement.watchRuntime = {}; replacement.task = "New saved scope";
    f.clock.emit("brain-one"); await f.watcher.settle();
    expect(f.tools.cancelAndWait).toHaveBeenCalled();
    expect(replacement.state).toBe("active"); expect(replacement.watchRuntime.status).toBeUndefined();
  });

  it("does not resurrect a forgotten owner from an earlier delayed reconcile snapshot", async () => {
    const f = fixture(); await f.watcher.recover(["brain-one"]);
    let resolve!: (rows: ScheduleRecord[]) => void;
    f.clock.watchRecords.mockImplementationOnce(() => new Promise(done => { resolve = done; }));
    f.clock.emit("brain-one"); await Promise.resolve();
    await f.watcher.forget("brain-one");
    resolve([record()]); await Promise.resolve(); await Promise.resolve();
    await f.run(); expect(f.tools.execute).not.toHaveBeenCalled();
    await f.watcher.recover(["brain-one"]); await f.run(); expect(f.tools.execute).toHaveBeenCalledTimes(1);
  });

  it("publishes an authenticated owner/topic through existing Clock signal without trusting payload owner fields", async () => {
    const f = fixture(); await f.watcher.publish("brain-one", "mail.received", "provider/id:1", { brainId: "other-brain", task: "not authority" });
    const args = f.clock.execute.mock.calls[0] as unknown as [string, string, string, Record<string, unknown>, string];
    expect(args.slice(0, 3)).toEqual(["brain-one", "studio.schedule", "signal"]);
    expect(args[3]).toMatchObject({ eventKey: "mail.received", eventId: expect.stringMatching(/^[a-f0-9]{64}$/), data: { brainId: "other-brain" } });
  });
});
