/** SQLite and injected-clock operator fixtures only: no brain, provider or OS notification. */
import Ajv from "ajv";
import { cp, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ClockService, type ClockServiceOptions, type ClockWakeStatus } from "../src/main/clockService";
import { ClockStore } from "../src/main/clockStore";
import { mergeClockWorkspace, rekeyClockWorkspace, validateClockWorkspace } from "../src/main/clockPortability";
import { CLOCK_SELF_WAIT_META_KEY, type ClockSelfWaitAssociation, type ClockSelfWaitReceipt, type ScheduleRecord, type ScheduledOccurrence } from "../src/shared/clock";
import { triggerScheduleActionSchemas } from "../src/shared/triggerToolSchemas";

const roots: string[] = [], services: ClockService[] = [];
afterEach(async () => { for (const service of services.splice(0)) service.stop();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-self-wait-")); roots.push(root);
  let wall = Date.parse("2030-01-02T03:04:05Z"), mono = 0, loaded = false, enabled = true, revision = "a".repeat(64), request = 0;
  const sent: ScheduledOccurrence[] = [], statuses = new Map<string, ClockWakeStatus>(), errors: Error[] = [];
  const notify = vi.fn((_occurrence: ScheduledOccurrence) => undefined), options: ClockServiceOptions = { brainDirectory: async () => root,
    source: { wallMs: () => wall, monotonicMs: () => mono, sessionId: "fixture-session" },
    authority: async () => ({ enabled, revision }), loaded: async () => loaded, busy: () => false, admissionOpen: () => true,
    turnStatus: async (_brainId, turnId) => statuses.get(turnId) ?? { state: "absent" },
    wake: async occurrence => { sent.push(occurrence); statuses.set(occurrence.turnId, { state: "committed" }); return { committed: true }; },
    notify, onError: error => errors.push(error) };
  const service = new ClockService(options); services.push(service);
  const listener = vi.fn(async (_brainId: string, _summary: unknown, _turnId?: string) => {
    // A second connection can take a write transaction: publication committed
    // and released its SQLite connection before requesting a neural yield.
    const store = await ClockStore.open(root, "brain-one");
    try { store.transaction(() => { expect(store.db.prepare("SELECT value FROM meta WHERE key=?").get(CLOCK_SELF_WAIT_META_KEY)).toBeDefined(); }); }
    finally { store.close(); }
  });
  service.setSelfWaitListener(listener);
  const execute = (action: string, args: Record<string, unknown>, requestId = `request-${++request}`, turnId = "origin-turn") =>
    service.execute("brain-one", "studio.schedule", action, args, requestId, undefined, { chatTurnId: turnId });
  return { root, service, options, sent, notify, listener, errors, execute,
    advance(ms: number) { wall += ms; mono += ms; }, wall(ms: number) { wall += ms; },
    loaded(value: boolean) { loaded = value; }, enabled(value: boolean) { enabled = value; }, permission(value: string) { revision = value.repeat(64); },
    async tick() { await service.tick(); await service.settle("brain-one"); expect(errors).toEqual([]); },
    async marker() { const store = await ClockStore.open(root, "brain-one"); try {
      const value = store.db.prepare("SELECT value FROM meta WHERE key=?").get(CLOCK_SELF_WAIT_META_KEY)?.value;
      return value === undefined ? undefined : JSON.parse(String(value)) as ClockSelfWaitAssociation;
    } finally { store.close(); } }
  };
}
const watch = () => ({ label: "Selected build", trigger: { version: 1, source: { kind: "event", topic: "build.finished" } },
  delivery: "wake", task: "Continue the selected build review", pauseSelf: true, statusText: "the selected build finishes" });

describe("durable quiet self-waits", () => {
  it("projects unresolved source-read errors instead of pretending the trigger is checking successfully", async () => {
    const f = await fixture(), receipt = await f.execute("watch", watch()) as ClockSelfWaitReceipt;
    await f.service.updateWatchStatus("brain-one", receipt.scheduleId, receipt.selfWait.scheduleRevision,
      { error: "Source access is Off", status: { state: "waiting", detail: "Source access is Off" } });
    expect((await f.service.snapshot("brain-one")).selfWait).toMatchObject({ state: "blocked", detail: "Source access is Off" });
    expect(f.service.isSelfWaiting("brain-one")).toBe(true);
  });
  it("publishes an exact association before its listener, and never re-parks a retired command", async () => {
    const f = await fixture(), receipt = await f.execute("wait", { delayMs: 1000, task: "Continue review" }, "same-request") as ClockSelfWaitReceipt;
    expect(receipt).toMatchObject({ format: "omni-self-wait", selfWait: { brainId: "brain-one", kind: "timer", state: "waiting", remainingMs: 1000 } });
    expect(receipt.selfWait.id).toMatch(/^[a-f0-9]{64}$/);
    expect(f.listener).toHaveBeenCalledExactlyOnceWith("brain-one", receipt.selfWait, "origin-turn");
    expect(await f.marker()).toMatchObject({ id: receipt.selfWait.id, scheduleId: receipt.scheduleId, expectedNextIndex: 0, originTurnId: "origin-turn" });
    expect(f.service.isSelfWaiting("brain-one")).toBe(true);
    await f.service.clearSelfWait("brain-one");
    expect(f.service.isSelfWaiting("brain-one")).toBe(false);
    expect(await f.execute("wait", { delayMs: 1000, task: "Continue review" }, "same-request"))
      .toEqual({ format: "omni-self-wait-retired", waitId: receipt.selfWait.id, scheduleId: receipt.scheduleId });
    expect(f.listener).toHaveBeenCalledTimes(1);
    f.loaded(true); f.advance(2000); await f.tick(); expect(f.sent).toHaveLength(0); expect(f.notify).not.toHaveBeenCalled();
  });

  it("preserves a committed association across a listener failure and retries its same identity", async () => {
    const f = await fixture(); f.listener.mockRejectedValueOnce(new Error("Neural yield acknowledgement unavailable"));
    await expect(f.execute("wait", { delayMs: 1000, task: "Continue review" }, "retained-request")).rejects.toThrow(/acknowledgement/);
    const saved = await f.marker(); expect(saved).toBeDefined(); expect(f.service.isSelfWaiting("brain-one")).toBe(true);
    const retried = await f.execute("wait", { delayMs: 1000, task: "Continue review" }, "retained-request") as ClockSelfWaitReceipt;
    expect(retried.selfWait.id).toBe(saved?.id); expect(f.listener).toHaveBeenCalledTimes(2);
    expect((await f.service.schedules("brain-one")).entries).toHaveLength(1);
  });

  it("fails resource admission before replacing an existing wait or notifying its listener", async () => {
    const f = await fixture(), previous = await f.execute("wait", { delayMs: 1000, task: "Original task" }) as ClockSelfWaitReceipt;
    f.options.checkResources = async () => { throw new Error("RCC headroom is unavailable"); };
    await expect(f.execute("wait", { delayMs: 2000, task: "New task" })).rejects.toThrow(/RCC headroom/);
    expect(await f.marker()).toMatchObject({ id: previous.selfWait.id });
    expect(f.listener).toHaveBeenCalledTimes(1); expect((await f.service.schedules("brain-one")).entries).toHaveLength(1);
  });

  it.each(["wait", "watch", "watch-update"])("fences an in-flight %s when newer human input arrives before publication", async action => {
    const f = await fixture();
    const existing = action === "watch-update" ? await f.execute("watch", { ...watch(), pauseSelf: false }) as ScheduleRecord : undefined;
    const args: Record<string, unknown> = action === "wait" ? { delayMs: 1000, task: "Old direction" }
      : action === "watch" ? watch() : { scheduleId: existing!.id, expectedRevision: existing!.revision,
        pauseSelf: true, statusText: "the chosen build finishes" };
    const epoch = f.service.getSelfWaitEpoch("brain-one");
    let release!: () => void, admitted!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const admission = new Promise<void>(resolve => { admitted = resolve; });
    f.options.checkResources = async () => { admitted(); await gate; };
    const old = f.service.execute("brain-one", "studio.schedule", action, args, "old-in-flight", undefined,
      { chatTurnId: "old-turn", selfWaitEpoch: epoch });
    await admission;
    const clearing = f.service.clearSelfWait("brain-one");
    // Epoch changes synchronously, not after the first filesystem await.
    expect(f.service.getSelfWaitEpoch("brain-one")).toBe(epoch + 1);
    await clearing; release();
    const superseded = { format: "omni-self-wait-superseded", reason: "newer-human-direction" };
    expect(await old).toEqual(superseded);
    expect(await f.marker()).toBeUndefined(); expect(f.listener).not.toHaveBeenCalled();
    const beforeFresh = (await f.service.schedules("brain-one")).entries;
    expect(beforeFresh).toHaveLength(existing ? 1 : 0);
    if (existing) expect(beforeFresh[0]?.revision).toBe(existing.revision);
    // A replay of the original request remains inert even with a new epoch.
    const freshEpoch = f.service.getSelfWaitEpoch("brain-one");
    expect(await f.service.execute("brain-one", "studio.schedule", action, args, "old-in-flight", undefined,
      { chatTurnId: "new-turn", selfWaitEpoch: freshEpoch })).toEqual(superseded);
    expect(f.listener).not.toHaveBeenCalled();
    const fresh = await f.service.execute("brain-one", "studio.schedule", action, args, "new-direction", undefined,
      { chatTurnId: "new-turn", selfWaitEpoch: freshEpoch }) as ClockSelfWaitReceipt;
    expect(fresh.format).toBe("omni-self-wait"); expect(f.service.isSelfWaiting("brain-one")).toBe(true);
    expect(f.listener).toHaveBeenCalledExactlyOnceWith("brain-one", fresh.selfWait, "new-turn");
  });

  it("does not re-park from a cached real receipt while foreground clearing is still awaiting storage", async () => {
    const f = await fixture(), epoch = f.service.getSelfWaitEpoch("brain-one");
    const args = { delayMs: 1000, task: "Old direction" };
    await f.execute("wait", args, "already-published");
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    let first = true;
    f.options.brainDirectory = async () => { if (first) { first = false; await gate; } return f.root; };
    const clearing = f.service.clearSelfWait("brain-one");
    expect(f.service.getSelfWaitEpoch("brain-one")).toBe(epoch + 1);
    expect(await f.service.execute("brain-one", "studio.schedule", "wait", args, "already-published", undefined,
      { chatTurnId: "old-turn", selfWaitEpoch: epoch }))
      .toEqual({ format: "omni-self-wait-superseded", reason: "newer-human-direction" });
    expect(f.listener).toHaveBeenCalledTimes(1);
    release(); await clearing;
    expect(await f.marker()).toBeUndefined(); expect(f.service.isSelfWaiting("brain-one")).toBe(false);
  });

  it("uses monotonic remaining time, retains a due wait behind Load, and wakes quietly once", async () => {
    const f = await fixture(), receipt = await f.execute("wait", { delayMs: 1000, task: "Continue review" }) as ClockSelfWaitReceipt;
    f.advance(250); f.wall(-3600000);
    expect((await f.service.snapshot("brain-one")).selfWait).toMatchObject({ id: receipt.selfWait.id, remainingMs: 750 });
    f.advance(750); await f.tick();
    expect((await f.service.schedules("brain-one")).entries[0]?.state).toBe("finished");
    expect((await f.service.snapshot("brain-one")).selfWait).toMatchObject({ state: "blocked", waitingFor: "load", remainingMs: 0 });
    expect(f.service.isSelfWaiting("brain-one")).toBe(true); expect(f.notify).not.toHaveBeenCalled();
    f.loaded(true); await f.tick(); await f.tick();
    expect(f.sent).toHaveLength(1); expect(f.sent[0]?.selfWaitId).toBe(receipt.selfWait.id);
    expect((await f.service.snapshot("brain-one")).selfWait).toBeUndefined(); expect(f.service.isSelfWaiting("brain-one")).toBe(false);
    expect(f.notify).not.toHaveBeenCalled();
  });

  it("keeps optional-idle parking through outward dispatch until its terminal receipt", async () => {
    const f = await fixture(); f.loaded(true);
    let finish!: () => void;
    const completion = new Promise<{ committed: true }>(resolve => { finish = () => resolve({ committed: true }); });
    const started = vi.fn((_occurrence: ScheduledOccurrence) => completion);
    f.options.wake = started;
    await f.execute("wait", { delayMs: 1, task: "Continue review" }); f.advance(1); await f.service.tick();
    await vi.waitFor(() => expect(started).toHaveBeenCalledTimes(1));
    expect((await f.service.snapshot("brain-one")).selfWait?.state).toBe("continuing");
    expect(f.service.isSelfWaiting("brain-one")).toBe(true); expect(f.notify).not.toHaveBeenCalled();
    finish(); await f.service.settle("brain-one");
    expect((await f.service.snapshot("brain-one")).selfWait).toBeUndefined();
    expect(f.service.isSelfWaiting("brain-one")).toBe(false);
  });

  it("keeps ordinary reminders independent and cancels only an obsolete timed self-wait", async () => {
    const f = await fixture(); f.loaded(true);
    await f.execute("create", { label: "Ordinary reminder", kind: "timer", delayMs: 1000, delivery: "wake", task: "Ordinary task" });
    const old = await f.execute("wait", { delayMs: 1000, task: "Obsolete task" }) as ClockSelfWaitReceipt;
    const current = await f.execute("wait", { delayMs: 2000, task: "Current task" }) as ClockSelfWaitReceipt;
    expect(current.selfWait.id).not.toBe(old.selfWait.id);
    expect((await f.service.schedules("brain-one")).entries.find(row => row.id === old.scheduleId)?.state).toBe("cancelled");
    f.advance(1000); await f.tick(); f.advance(1000); await f.tick(); await f.tick();
    expect(f.sent.map(row => row.input).sort()).toEqual(["Current task", "Ordinary task"]);
    expect(f.notify).toHaveBeenCalledTimes(1); expect(f.notify.mock.calls[0]?.[0].label).toBe("Ordinary reminder");
  });

  it("binds a trigger self-pause to its first matching index without permanently silencing the watch", async () => {
    const f = await fixture(), receipt = await f.execute("watch", watch()) as ClockSelfWaitReceipt;
    expect(receipt.selfWait).toMatchObject({ kind: "trigger", state: "waiting", statusText: "the selected build finishes" });
    await f.execute("signal", { eventKey: "build.finished", eventId: "first", data: { build: 1 } }); await f.tick();
    expect((await f.service.snapshot("brain-one")).selfWait).toMatchObject({ state: "blocked", waitingFor: "load" });
    f.loaded(true); await f.tick();
    expect(f.sent[0]?.selfWaitId).toBe(receipt.selfWait.id); expect(f.notify).not.toHaveBeenCalled();
    expect((await f.service.snapshot("brain-one")).selfWait).toBeUndefined();
    await f.execute("signal", { eventKey: "build.finished", eventId: "second", data: { build: 2 } }); await f.tick();
    expect(f.sent).toHaveLength(2); expect(f.sent[1]?.selfWaitId).toBeUndefined(); expect(f.notify).toHaveBeenCalledTimes(1);
    expect((await f.service.schedules("brain-one")).entries[0]?.state).toBe("active");
    expect((await f.service.snapshot("brain-one")).selfWait).toBeUndefined();
  });

  it("preserves quiet ownership through pause/resume/edit revisions and releases it on cancel", async () => {
    const f = await fixture(), receipt = await f.execute("watch", watch()) as ClockSelfWaitReceipt;
    const paused = await f.execute("pause", { scheduleId: receipt.scheduleId }) as ScheduleRecord;
    expect((await f.service.snapshot("brain-one")).selfWait).toMatchObject({ id: receipt.selfWait.id, state: "blocked", waitingFor: "review", scheduleRevision: paused.revision });
    const resumed = await f.execute("resume", { scheduleId: receipt.scheduleId }) as ScheduleRecord;
    const edited = await f.execute("edit", { scheduleId: receipt.scheduleId, expectedRevision: resumed.revision, label: "Updated build" }) as ScheduleRecord;
    expect(await f.marker()).toMatchObject({ id: receipt.selfWait.id, scheduleRevision: edited.revision, expectedNextIndex: 0 });
    f.loaded(true); await f.execute("signal", { eventKey: "build.finished", eventId: "after-edit" }); await f.tick();
    expect(f.sent[0]?.selfWaitId).toBe(receipt.selfWait.id); expect(f.notify).not.toHaveBeenCalled();
    await f.execute("cancel", { scheduleId: receipt.scheduleId });
    expect(await f.marker()).toBeUndefined(); expect(f.service.isSelfWaiting("brain-one")).toBe(false);
  });

  it("can release a trigger self-pause without disabling the underlying watch", async () => {
    const f = await fixture(), receipt = await f.execute("watch", watch()) as ClockSelfWaitReceipt;
    const updated = await f.execute("watch-update", { scheduleId: receipt.scheduleId, expectedRevision: 1, pauseSelf: false }) as ScheduleRecord;
    expect(updated.state).toBe("active"); expect(await f.marker()).toBeUndefined();
    f.loaded(true); await f.execute("signal", { eventKey: "build.finished", eventId: "still-watching" }); await f.tick();
    expect(f.sent).toHaveLength(1); expect(f.notify).toHaveBeenCalledTimes(1);
  });

  it("releases a wait explicitly converted into an ordinary notification without cancelling that reminder", async () => {
    const f = await fixture(), receipt = await f.execute("wait", { delayMs: 1000, task: "Continue review" }) as ClockSelfWaitReceipt;
    const edited = await f.execute("edit", { scheduleId: receipt.scheduleId, expectedRevision: 1, delivery: "notify" }) as ScheduleRecord;
    expect(edited.state).toBe("active"); expect(await f.marker()).toBeUndefined();
    expect(f.service.isSelfWaiting("brain-one")).toBe(false);
    f.advance(1000); await f.tick(); expect(f.sent).toHaveLength(0); expect(f.notify).toHaveBeenCalledTimes(1);
  });

  it("projects disabled access truthfully and lets foreground input release its saved wait", async () => {
    const f = await fixture();
    await f.execute("wait", { delayMs: 1000, task: "Continue review" }); f.enabled(false);
    expect((await f.service.snapshot("brain-one")).selfWait).toMatchObject({ state: "blocked", waitingFor: "permission" });
    f.advance(1000); await f.tick(); expect(f.sent).toHaveLength(0); expect(f.notify).not.toHaveBeenCalled();
    await f.service.clearSelfWait("brain-one"); expect((await f.service.snapshot("brain-one")).selfWait).toBeUndefined();
    expect(f.service.isSelfWaiting("brain-one")).toBe(false);
  });

  it("restores live cache after restart but copies and merged associations stay dormant", async () => {
    const f = await fixture(); await f.execute("wait", { delayMs: 1000, task: "Continue review" });
    const restored = new ClockService(f.options); services.push(restored); await restored.recover(["brain-one"]);
    expect(restored.isSelfWaiting("brain-one")).toBe(true); expect((await restored.snapshot("brain-one")).selfWait?.state).toBe("waiting");
    const copied = await mkdtemp(join(tmpdir(), "omni-self-wait-copy-")); roots.push(copied); await cp(f.root, copied, { recursive: true });
    await rekeyClockWorkspace(copied, "brain-one", "brain-copy"); await validateClockWorkspace(copied, "brain-copy");
    const copyService = new ClockService({ ...f.options, brainDirectory: async () => copied }); services.push(copyService);
    await copyService.recover(["brain-copy"]); expect(copyService.isSelfWaiting("brain-copy")).toBe(false);
    expect((await copyService.snapshot("brain-copy")).selfWait).toBeUndefined();
    const merged = await mkdtemp(join(tmpdir(), "omni-self-wait-merge-")); roots.push(merged);
    await mergeClockWorkspace(f.root, merged, "brain-one", "parent-one"); await validateClockWorkspace(merged, "brain-one");
    const store = await ClockStore.open(merged, "brain-one"); try {
      const rows = store.db.prepare("SELECT value FROM meta WHERE key LIKE 'inheritedSelfWait.%'").all();
      expect(rows).toHaveLength(1); expect(JSON.parse(String(rows[0]?.value))).toMatchObject({ dormant: true });
    } finally { store.close(); }
  });

  it("validates typed wait/trigger-pause operands and rejects missing authored conditions", async () => {
    const schemas = triggerScheduleActionSchemas(), ajv = new Ajv({ strict: false });
    const waitSchema = ajv.compile(schemas.wait!), watchSchema = ajv.compile(schemas.watch!);
    expect(waitSchema({ delayMs: 1000, task: "Continue review" })).toBe(true);
    expect(waitSchema({ delayMs: 0, task: "Continue review" })).toBe(false);
    expect(waitSchema({ delayMs: 1000, task: "" })).toBe(false);
    expect(watchSchema(watch())).toBe(true);
    expect(watchSchema({ ...watch(), statusText: undefined })).toBe(false);
    expect(watchSchema({ ...watch(), delivery: "notify" })).toBe(false);
    const f = await fixture();
    await expect(f.execute("watch", { ...watch(), statusText: "" })).rejects.toThrow(/resume this brain/);
    expect((await f.service.schedules("brain-one")).entries).toHaveLength(0);
    expect(f.listener).not.toHaveBeenCalled(); expect(f.service.isSelfWaiting("brain-one")).toBe(false);
  });
});
