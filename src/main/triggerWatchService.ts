import { createHash } from "node:crypto";
import type { ClockService } from "./clockService";
import type { ScheduleRecord } from "../shared/clock";
import type { ToolExecutor } from "./toolExecutor";
import type { ToolInvocation, ToolExecutionResult } from "../shared/types";
import type { RunningApplication, SystemAppsSnapshot } from "../shared/systemApps";
import { triggerCanonical, triggerJson, triggerPathValue, type TriggerJson, type TriggerPath, type TriggerSource } from "../shared/triggers";

const hash = (value: unknown): string => createHash("sha256").update(triggerCanonical(value)).digest("hex");
const errorText = (error: unknown): string => (error instanceof Error ? error.message : String(error)).split(/\r?\n/, 1)[0]!.slice(0, 500);
type PolledSource = Exclude<TriggerSource, { kind: "event" }>;
type Clock = Pick<ClockService, "watchRecords" | "beginWatchPoll" | "acceptWatchObservation" | "releaseWatchPoll" | "updateWatchStatus" | "execute" | "subscribe">;

export interface TriggerWatchOptions {
  clock: Clock;
  tools: Pick<ToolExecutor, "execute" | "cancelAndWait" | "invalidateApproval">;
  /** Metadata-only current tool/schema/account/permission identity. Never a token. */
  sourceRevision(brainId: string, invocation: ToolInvocation): Promise<string>;
  authority(brainId: string): Promise<{ enabled: boolean; revision: string }>;
  admissionOpen(): boolean;
  checkResources(brainId: string, bytes: number, purpose: string): Promise<void>;
  now?: () => Date;
  onError?(error: Error, brainId: string): void;
}

interface LivePoll {
  row: ScheduleRecord;
  controller: AbortController;
  requestId?: string;
  observationId?: string;
  promise: Promise<void>;
}

/** Insert a provider cursor only into the saved authored argument path. */
export function triggerCursorArguments(argumentsValue: Record<string, TriggerJson>, path: TriggerPath, cursor: TriggerJson): Record<string, TriggerJson> {
  const value = triggerJson(argumentsValue) as Record<string, TriggerJson>;
  if (!path.length) throw new Error("A cursor argument needs a field path, not a replacement invocation.");
  let current: TriggerJson = value;
  for (let index = 0; index < path.length; index++) {
    const key = path[index]!;
    if (["__proto__", "prototype", "constructor"].includes(String(key))) throw new Error("Unsafe cursor field.");
    if (current === null || typeof current !== "object") throw new Error("Cursor argument traverses a scalar value.");
    if (Array.isArray(current) && (typeof key !== "number" || key > current.length)) throw new Error("Cursor argument cannot create a sparse array.");
    if (index === path.length - 1) { (current as Record<string | number, TriggerJson>)[key] = triggerJson(cursor); break; }
    if (!Object.hasOwn(current, key)) (current as Record<string | number, TriggerJson>)[key] = typeof path[index + 1] === "number" ? [] : Object.create(null);
    current = (current as Record<string | number, TriggerJson>)[key]!;
  }
  return value;
}

export function triggerToolObservation(source: Extract<TriggerSource, { kind: "tool" }>, output: unknown, checkpoint: TriggerJson | undefined) {
  let root: unknown = triggerPathValue(output, source.resultPath ?? []);
  if (source.parseJson) {
    if (typeof root !== "string") throw new Error("This source's selected result is not JSON text.");
    root = JSON.parse(root);
  }
  root = triggerJson(root);
  const selected = source.itemsPath === undefined ? root : triggerPathValue(root, source.itemsPath);
  if (selected === undefined) throw new Error("The selected source item path is absent; its cursor was not advanced.");
  const items = Array.isArray(selected) ? selected : [selected];
  const events = items.map(item => {
    const data = triggerJson(item), identity = source.idPath === undefined ? undefined : triggerPathValue(data, source.idPath);
    if (source.idPath !== undefined && !(typeof identity === "string" && identity.length || typeof identity === "number" && Number.isFinite(identity)))
      throw new Error("A selected source item has no stable ID at its authored path.");
    return { id: identity === undefined ? Array.isArray(selected) ? hash(data) : "value" : String(identity), data };
  });
  const next = source.cursor ? triggerPathValue(root, source.cursor.outputPath) : undefined;
  const previous = checkpoint !== null && typeof checkpoint === "object" && !Array.isArray(checkpoint) ? { ...checkpoint } : {};
  if (source.cursor) { if (next === undefined) delete previous.cursor; else previous.cursor = triggerJson(next); }
  return { events, checkpoint: triggerJson(previous) };
}

export function triggerAppObservation(source: Extract<TriggerSource, { kind: "app" }>, snapshot: SystemAppsSnapshot, checkpoint: TriggerJson | undefined) {
  if (snapshot.scope !== "running-processes" || !Array.isArray(snapshot.applications)) throw new Error("App watch needs a real process-metadata snapshot.");
  const name = source.match.name?.toLowerCase(), path = source.match.path;
  const applications = snapshot.applications.filter(app => (!name || app.name.toLowerCase() === name)
    && (!path || app.path === path));
  const previous = checkpoint !== null && typeof checkpoint === "object" && !Array.isArray(checkpoint)
    && Array.isArray(checkpoint.applications) ? checkpoint.applications as unknown as RunningApplication[] : [];
  const prior = new Map(previous.map(app => [app.id, app])), present = new Set(applications.map(app => app.id));
  // First full snapshot includes running apps so fireInitially can be explicit;
  // Clock suppresses their first batch by default. Later batches are deltas.
  const events = (source.event === "closed" ? previous.filter(app => !present.has(app.id))
    : checkpoint === undefined || checkpoint === null ? applications : applications.filter(app => !prior.has(app.id)))
    .map(app => ({ id: app.id, data: triggerJson({ ...app, running: source.event !== "closed", event: source.event ?? "opened",
      observedAt: snapshot.observedAt }) }));
  return { events, checkpoint: triggerJson({ applications }) };
}

/** Host-owned detection; neural Unload is not the lifetime of a saved watch. */
export class TriggerWatchService {
  private readonly brains = new Set<string>();
  private readonly active = new Map<string, LivePoll>();
  private readonly next = new Map<string, number>();
  private readonly retryAfter = new Map<string, number>();
  private readonly ownerEpoch = new Map<string, number>();
  private timer?: NodeJS.Timeout;
  private scanning = false;
  private stopped = false;
  private readonly unsubscribe: () => void;
  constructor(private readonly options: TriggerWatchOptions) {
    this.unsubscribe = options.clock.subscribe(event => { void this.reconcile(event.brainId); });
  }
  private now(): Date { return this.options.now?.() ?? new Date(); }
  private key(brainId: string, id: string): string { return JSON.stringify([brainId, id]); }
  private definition(row: ScheduleRecord): string {
    return hash({ id: row.id, brainId: row.brainId, revision: row.revision, authorizationRevision: row.authorizationRevision,
      trigger: row.trigger ?? null, task: row.task, delivery: row.delivery, loadWhenDue: row.loadWhenDue, automation: row.automation ?? null });
  }
  private eligible(row: ScheduleRecord): boolean { return row.trigger !== undefined && row.state === "active" && !row.pendingPaused; }
  private report(error: unknown, brainId: string): void {
    const now = this.now().getTime();
    if ((this.retryAfter.get(brainId) ?? 0) <= now) this.options.onError?.(error instanceof Error ? error : new Error(String(error)), brainId);
    this.retryAfter.set(brainId, now + 5000);
  }
  async recover(brainIds: readonly string[]): Promise<void> { for (const id of brainIds) await this.reconcile(id); }
  start(): void {
    this.stopped = false;
    if (!this.timer) { this.timer = setInterval(() => { void this.tick(); }, 100); this.timer.unref(); }
    void this.tick();
  }
  private async reconcile(brainId: string): Promise<void> {
    const epoch = this.ownerEpoch.get(brainId) ?? 0;
    try {
      const rows = await this.options.clock.watchRecords(brainId);
      if (this.stopped || epoch !== (this.ownerEpoch.get(brainId) ?? 0)) return;
      const polled = rows.filter(row => this.eligible(row) && row.trigger!.source.kind !== "event");
      if (polled.length) this.brains.add(brainId);
      else this.brains.delete(brainId);
      this.retryAfter.delete(brainId);
      const byId = new Map(rows.map(row => [row.id, row]));
      for (const value of this.active.values()) if (value.row.brainId === brainId) {
        const current = byId.get(value.row.id);
        if (!current || !this.eligible(current) || this.definition(current) !== this.definition(value.row)) {
          value.controller.abort(new Error("The saved watch revision retired."));
          if (value.requestId) await this.options.tools.cancelAndWait(brainId, value.requestId);
        }
      }
      const keys = new Set(polled.map(row => this.key(brainId, row.id)));
      for (const key of this.next.keys()) if (JSON.parse(key)[0] === brainId && !keys.has(key)) this.next.delete(key);
      for (const row of polled) if (!this.active.has(this.key(brainId, row.id))) {
        const due = row.watchRuntime?.nextCheckAt ? Date.parse(row.watchRuntime.nextCheckAt) : 0;
        this.next.set(this.key(brainId, row.id), Number.isFinite(due) ? due : 0);
      }
    } catch (error) {
      if (!this.stopped && epoch === (this.ownerEpoch.get(brainId) ?? 0)) {
        // A temporary RCC/read failure at startup must not lose registration.
        this.brains.add(brainId); this.report(error, brainId);
      }
    }
  }
  async tick(): Promise<void> {
    if (this.scanning || this.stopped || !this.options.admissionOpen()) return;
    this.scanning = true;
    try {
      for (const brainId of this.brains) {
        if (this.stopped || !this.options.admissionOpen()) break;
        const now = this.now().getTime();
        if ((this.retryAfter.get(brainId) ?? 0) > now) continue;
        const due = [...this.next].filter(([key]) => JSON.parse(key)[0] === brainId);
        // Saved-watch changes reconcile this cache. A minute-long watch must
        // not reopen its database and inspect permissions ten times a second.
        if (due.length && due.every(([key, at]) => this.active.has(key) || at > now)) continue;
        const epoch = this.ownerEpoch.get(brainId) ?? 0;
        try {
          const authority = await this.options.authority(brainId);
          if (!authority.enabled) { this.retryAfter.set(brainId, now + 5000); continue; }
          const rows = await this.options.clock.watchRecords(brainId);
          if (this.stopped || epoch !== (this.ownerEpoch.get(brainId) ?? 0) || !this.brains.has(brainId) || !this.options.admissionOpen()) continue;
          if (!rows.some(row => this.eligible(row) && row.trigger!.source.kind !== "event")) { this.brains.delete(brainId); continue; }
          for (const row of rows) {
            if (!this.eligible(row) || row.trigger!.source.kind === "event") continue;
            if (authority.revision !== row.authorizationRevision) {
              await this.options.clock.updateWatchStatus(brainId, row.id, row.revision, { status: { state: "review-required",
                at: this.now().toISOString(), detail: "Schedule access changed. Resume this saved watch under current access." } });
              continue;
            }
            const key = this.key(brainId, row.id);
            if (this.active.has(key) || (this.next.get(key) ?? Date.parse(row.watchRuntime?.nextCheckAt ?? "1970-01-01Z")) > this.now().getTime()) continue;
            const value: LivePoll = { row, controller: new AbortController(), promise: Promise.resolve() };
            this.active.set(key, value);
            value.promise = this.poll(value).catch(error => {
              this.report(error, brainId);
            }).finally(() => { if (this.active.get(key) === value) this.active.delete(key); });
          }
        } catch (error) { this.report(error, brainId); }
      }
    } catch (error) { this.options.onError?.(error instanceof Error ? error : new Error(String(error)), "host-triggers"); }
    finally { this.scanning = false; }
  }
  private sourceCall(row: ScheduleRecord, source: PolledSource): ToolInvocation {
    if (source.kind === "app") return { brainId: row.brainId, toolId: "system.apps", action: "list", arguments: {} };
    let args = triggerJson(source.arguments) as Record<string, TriggerJson>;
    const checkpoint = row.watchRuntime?.checkpoint;
    if (source.cursor && checkpoint !== null && typeof checkpoint === "object" && !Array.isArray(checkpoint)
        && Object.hasOwn(checkpoint, "cursor")) args = triggerCursorArguments(args, source.cursor.inputPath, checkpoint.cursor!);
    return { brainId: row.brainId, toolId: source.toolId, action: source.action, arguments: args };
  }
  private async poll(value: LivePoll): Promise<void> {
    const row = value.row, source = row.trigger!.source as PolledSource, signal = value.controller.signal;
    const key = this.key(row.brainId, row.id), definition = this.definition(row);
    let called = false, result: ToolExecutionResult | undefined, claimOwned = false;
    let failed = false;
    try {
      const call = this.sourceCall(row, source);
      signal.throwIfAborted();
      await this.options.checkResources(row.brainId, Buffer.byteLength(triggerCanonical(call.arguments)) * 12 + 65536, "start saved event-source observation");
      signal.throwIfAborted();
      const sourceRevision = await this.options.sourceRevision(row.brainId, call);
      signal.throwIfAborted();
      if (row.watchRuntime?.sourceRevision && row.watchRuntime.sourceRevision !== sourceRevision) {
        await this.options.clock.updateWatchStatus(row.brainId, row.id, row.revision, {
          status: { state: "review-required", at: this.now().toISOString(), detail: "Source account, schema or access changed. Resume or update this watch to rebind it." } }); return;
      }
      const claim = await this.options.clock.beginWatchPoll(row.brainId, row.id, row.revision);
      if (!claim.claimed) return;
      value.observationId = claim.observationId; claimOwned = true;
      value.requestId = hash(["trigger-source", row.brainId, row.id, claim.observationId]);
      const assertCurrent = async () => {
        signal.throwIfAborted();
        if (this.stopped || !this.options.admissionOpen()) throw new Error("Trigger monitoring is at its shutdown boundary.");
        const authority = await this.options.authority(row.brainId);
        const current = (await this.options.clock.watchRecords(row.brainId)).find(candidate => candidate.id === row.id);
        if (!authority.enabled || authority.revision !== row.authorizationRevision || !current || !this.eligible(current)
            || this.definition(current) !== definition || current.watchRuntime?.pollAttempt?.observationId !== claim.observationId
            || await this.options.sourceRevision(row.brainId, call) !== sourceRevision) throw new Error("The exact saved source authority changed.");
        signal.throwIfAborted();
      };
      await assertCurrent(); called = true;
      result = await this.options.tools.execute(call, undefined, value.requestId, async () => undefined,
        { actionEventId: value.requestId, originAuthority: { revision: hash([definition, sourceRevision]), signal, assertCurrent } });
      if (result.state === "approval-required") {
        if (result.approvalToken) this.options.tools.invalidateApproval(row.brainId, result.approvalToken);
        await this.options.clock.releaseWatchPoll(row.brainId, row.id, row.revision, claim.observationId); claimOwned = false;
        await this.options.clock.updateWatchStatus(row.brainId, row.id, row.revision, { status: {
          state: "approval-required", at: this.now().toISOString(), detail: `Background source ${call.toolId}.${call.action} needs access. Set its existing permission to Auto/Full, then resume the watch.` } });
        // No background approval bearer is exposed, persisted or self-approved.
        return;
      }
      if (result.state !== "complete") throw new Error(result.error ?? "The source tool did not return a completed observation.");
      await assertCurrent();
      const bytes = Buffer.byteLength(triggerCanonical(result.output ?? null));
      await this.options.checkResources(row.brainId, bytes * 16 + 65536, "interpret completed event source data");
      const observed = source.kind === "app"
        ? triggerAppObservation(source, result.output as SystemAppsSnapshot, row.watchRuntime?.checkpoint)
        : triggerToolObservation(source, result.output ?? null, row.watchRuntime?.checkpoint);
      await assertCurrent();
      const receipt = await this.options.clock.acceptWatchObservation(row.brainId, row.id, row.revision,
        { ...observed, sourceRevision, observationId: claim.observationId });
      if (receipt.accepted) claimOwned = false;
    } catch (error) {
      failed = true;
      if (claimOwned && value.observationId && (source.kind === "app" || source.retrySafe === true || !called
          || (result !== undefined && result.dispatchStarted !== true))) {
        await this.options.clock.releaseWatchPoll(row.brainId, row.id, row.revision, value.observationId).catch(() => false); claimOwned = false;
      }
      await this.options.clock.updateWatchStatus(row.brainId, row.id, row.revision, {
        error: errorText(error), status: { state: claimOwned ? "review-required" : "waiting", at: this.now().toISOString(),
          detail: claimOwned ? "Source attempt may have run without a durable observation. Review before resuming; it will not be replayed." : errorText(error) } });
    } finally {
      const due = Math.min(8_640_000_000_000_000, this.now().getTime() + Math.max(source.everyMs,
        result?.state === "approval-required" ? 30000 : failed ? 5000 : 0));
      const updated = await this.options.clock.updateWatchStatus(row.brainId, row.id, row.revision,
        { lastCheckAt: this.now().toISOString(), nextCheckAt: new Date(due).toISOString() });
      if (updated) this.next.set(key, due);
    }
  }
  /** Authenticated Main/plugin publishers supply a saved topic, never a brain from payload. */
  async publish(brainId: string, topic: string, eventId: string, data: TriggerJson): Promise<unknown> {
    if (this.stopped || !this.options.admissionOpen()) throw new Error("Trigger event admission is closed.");
    const id = hash([topic, eventId]);
    return this.options.clock.execute(brainId, "studio.schedule", "signal", { eventKey: topic, eventId: id, data }, id);
  }
  async permissionChanged(brainId: string): Promise<void> { await this.cancelBrain(brainId); }
  async forget(brainId: string): Promise<void> {
    this.ownerEpoch.set(brainId, (this.ownerEpoch.get(brainId) ?? 0) + 1);
    await this.cancelBrain(brainId);
    this.ownerEpoch.set(brainId, (this.ownerEpoch.get(brainId) ?? 0) + 1);
    this.brains.delete(brainId); this.retryAfter.delete(brainId);
    for (const key of this.next.keys()) if (JSON.parse(key)[0] === brainId) this.next.delete(key);
  }
  async cancelBrain(brainId: string): Promise<void> {
    const values = [...this.active.values()].filter(value => value.row.brainId === brainId);
    for (const value of values) value.controller.abort(new Error("Host source observation authority retired."));
    await Promise.all(values.map(async value => { if (value.requestId) await this.options.tools.cancelAndWait(brainId, value.requestId); await value.promise; }));
  }
  async settle(): Promise<void> { await Promise.all([...this.active.values()].map(value => value.promise)); }
  async checkpointBeforeQuit(): Promise<void> {
    this.stopped = true; if (this.timer) clearInterval(this.timer); this.timer = undefined;
    for (const value of this.active.values()) value.controller.abort(new Error("Host trigger monitor is shutting down."));
    await Promise.all([...this.active.values()].map(async value => {
      if (value.requestId) await this.options.tools.cancelAndWait(value.row.brainId, value.requestId);
      await value.promise;
    }));
  }
  resumeAdmissions(): void { this.start(); }
  async close(): Promise<void> { await this.checkpointBeforeQuit(); this.unsubscribe(); }
}
