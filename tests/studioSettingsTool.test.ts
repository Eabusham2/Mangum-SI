/** Inert host approval/settings fixtures only. No brain/model, OS or provider runs. */
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ToolExecutor } from "../src/main/toolExecutor";
import { StudioSettingsService, studioSettingsReviewFingerprint, type StudioSettingsContext } from "../src/main/studioSettingsService";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import type { BrainDocument, ToolInvocation, ToolPermissionLevel } from "../src/shared/types";
import { declaredStudioSettingsCapabilityPack } from "../src/main/studioSettingsCapabilityPack";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";
import { DEFAULT_CONFIG } from "../src/shared/types";

const brainId = "inert-settings-owner", at = "2026-11-15T00:00:00Z";
const schema = { type: "object", required: ["expectedRevision", "palette"], additionalProperties: false,
  properties: { expectedRevision: { type: "integer" }, palette: { enum: ["violet", "graphite"] } } };
const call = (): ToolInvocation => ({ brainId, toolId: "studio.configure", action: "change",
  arguments: { operation: "interface.update", arguments: { expectedRevision: 1, palette: "graphite" } } });
const deferred = <T>() => { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; };

describe("permissioned model app settings through the real executor", () => {
  let root: string, executor: ToolExecutor, registry: StudioSettingsService;
  let level: ToolPermissionLevel, permissionRevision: number, revision: number, palette: string;
  let changed: ((event: { brainId: string; toolId: string }) => void) | undefined;
  let prepare: ReturnType<typeof vi.fn>, apply: ReturnType<typeof vi.fn>;
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "omni-settings-contract-")); await mkdir(join(root, brainId));
    level = "auto"; permissionRevision = revision = 1; palette = "violet";
    const service = { repository: { brainDirectory: () => join(root, brainId) },
      listToolPermissions: vi.fn(async () => [{ toolId: "studio.configure", label: "Omni interface settings", level, revision: permissionRevision, updatedAt: at }]),
      onToolPermissionChanged: (listener: typeof changed) => { changed = listener; },
      authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined)
    } as unknown as BrainService;
    executor = new ToolExecutor(service, {} as RuntimeJobManager);
    vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    registry = new StudioSettingsService();
    prepare = vi.fn(async () => ({ revision, palette }));
    apply = vi.fn(async (context: StudioSettingsContext) => {
      await context.requireCurrent(); palette = "graphite"; revision++;
      // A successful write does not invalidate its own prepared-state fingerprint.
      await context.requireCurrent(); return { revision, palette };
    });
    registry.register({ id: "interface.update", label: "Update interface settings", scope: "installation", mutates: true,
      inputSchema: schema, prepare: context => prepare(context), execute: context => apply(context) });
    registry.register({ id: "interface.get", label: "Read interface settings", scope: "installation", mutates: false,
      inputSchema: { type: "object", additionalProperties: false }, execute: async () => ({ revision, palette }) });
    executor.setStudioSettingsService(registry);
  });
  afterEach(async () => { executor.cancel(brainId); await rm(root, { recursive: true, force: true }); });
  const setPolicy = (next: ToolPermissionLevel) => { level = next; permissionRevision++; changed?.({ brainId, toolId: "studio.configure" }); };

  it("does not inherit the old automatic read-only inspector grant", async () => {
    setPolicy("off");
    expect(await executor.execute(call())).toMatchObject({ state: "failed", error: expect.stringContaining("disabled") });
    expect(prepare).not.toHaveBeenCalled(); expect(apply).not.toHaveBeenCalled();
    expect(await executor.execute({ brainId, toolId: "studio.settings", action: "open-permissions", arguments: {} }))
      .toMatchObject({ state: "complete", output: { grantsChanged: false } });
  });
  it("applies ordinary allowed changes once and emits metadata only after the actual effect", async () => {
    const observed: unknown[] = []; registry.onChanged(event => observed.push({ event, palette }));
    expect(await executor.execute(call())).toMatchObject({ state: "complete", output: { revision: 2, palette: "graphite" } });
    expect(apply).toHaveBeenCalledTimes(1);
    expect(observed).toEqual([{ event: { brainId, operation: "interface.update", scope: "installation", sequence: 1 }, palette: "graphite" }]);
  });
  it("opens an exact app screen and shows app notices only through the current settings permission", async () => {
    const { registerStudioInterfaceOperations } = await import("../src/main/studioInterfaceOperations");
    const heard: unknown[] = [];
    registerStudioInterfaceOperations(registry, command => { heard.push(command); return true; });
    const open = { ...call(), arguments: { operation: "interface.open", arguments: { destination: "connected-apps" } } };
    setPolicy("off");
    expect(await executor.execute(open)).toMatchObject({ state: "failed" });
    expect(heard).toEqual([]);
    setPolicy("ask");
    const review = await executor.execute(open);
    expect(review.state).toBe("approval-required");
    expect(heard).toEqual([]);
    expect(await executor.execute({ ...open, approvalToken: review.approvalToken })).toMatchObject({
      state: "complete", output: { requested: true, destination: "connected-apps", settingsChanged: false }
    });
    expect(heard).toEqual([{ kind: "open", brainId, destination: "connected-apps" }]);
    setPolicy("auto");
    expect(await executor.execute({ ...open, arguments: { operation: "interface.open", arguments: { destination: "https://example.invalid/", brainId: "other" } } })).toMatchObject({ state: "failed" });
    expect(heard).toHaveLength(1);
    expect(await executor.execute({ ...open, arguments: { operation: "interface.notify", arguments: { text: "Review the new connection" } } }))
      .toMatchObject({ state: "complete", output: { requested: true, settingsChanged: false } });
    expect(heard.at(-1)).toEqual({ kind: "notice", brainId, text: "Review the new connection" });
  });
  it("uses exact human approval under Ask and never executes a stale reviewed target", async () => {
    setPolicy("ask");
    const pending = await executor.execute(call());
    expect(pending).toMatchObject({ state: "approval-required", output: { kind: "omni-settings-review", brainId,
      operation: "interface.update", current: { revision: 1, palette: "violet" } } });
    expect(apply).not.toHaveBeenCalled();
    revision++;
    expect(await executor.execute({ ...call(), approvalToken: pending.approvalToken })).toMatchObject({ state: "approval-required" });
    expect(apply).not.toHaveBeenCalled();
  });
  it.each(["auto", "full"] as const)("requires a fresh exact human review for code/access mutations under %s", async policy => {
    setPolicy(policy);
    registry.register({ id: "plugins.enable", label: "Enable exact plugin", mutates: true, requiresHumanReview: true,
      inputSchema: { type: "object", additionalProperties: false }, prepare: async () => ({ source: "exact immutable source" }), execute: context => apply(context) });
    const invocation = { ...call(), arguments: { operation: "plugins.enable", arguments: {} } };
    const pending = await executor.execute(invocation);
    expect(pending).toMatchObject({ state: "approval-required", output: { requiresHumanReview: true } }); expect(apply).not.toHaveBeenCalled();
    expect(await executor.execute({ ...invocation, approvalToken: pending.approvalToken })).toMatchObject({ state: "complete" });
    expect(apply).toHaveBeenCalledTimes(1);
    expect(await executor.execute({ ...invocation, approvalToken: pending.approvalToken })).toMatchObject({ state: "approval-required" });
  });
  it("rejects forged owners, inspector-to-writer calls, extra authority and unregistered operations", async () => {
    for (const invocation of [
      { ...call(), action: "inspect" }, { ...call(), arguments: { ...call().arguments, requiresHumanReview: false } },
      { ...call(), arguments: { operation: "interface.update", arguments: { expectedRevision: 1, palette: "graphite", brainId: "other" } } },
      { ...call(), arguments: { operation: "ipc.execute-anything", arguments: {} } }
    ]) expect(await executor.execute(invocation)).toMatchObject({ state: "failed" });
    expect(apply).not.toHaveBeenCalled();
    expect(await executor.execute({ ...call(), action: "inspect", arguments: { operation: "interface.get" } }))
      .toMatchObject({ state: "complete", output: { revision: 1, palette: "violet" } });
  });
  it("rechecks permission after slow review preparation without writing", async () => {
    const started = deferred<void>(), release = deferred<void>();
    prepare.mockImplementation(async () => { started.resolve(); await release.promise; return { revision, palette }; });
    const result = executor.execute(call()); await started.promise; setPolicy("off"); release.resolve();
    expect(await result).toMatchObject({ state: "failed" }); expect(apply).not.toHaveBeenCalled();
  });
  it("does not claim queued work changed settings and retains a failed observer's actual saved result", async () => {
    const events: unknown[] = []; registry.onChanged(event => events.push(event));
    apply.mockResolvedValueOnce({ format: "omni-chat-resource-operation", state: "queued", id: "pending" });
    expect(await executor.execute(call())).toMatchObject({ state: "complete", output: { state: "queued" } }); expect(events).toEqual([]);
    registry.onChanged(() => { throw new Error("untrusted display listener"); });
    expect(await executor.execute(call())).toMatchObject({ state: "complete", output: { palette: "graphite" } });
    expect(events).toHaveLength(1);
  });
  it("does not emit a settings-changed notice for a refused resource plan", async () => {
    const events = vi.fn(); registry.onChanged(events);
    apply.mockResolvedValueOnce({ allowed: false, applied: false, blockers: ["Needs more selected RAM"] });
    expect(await executor.execute(call())).toMatchObject({ state: "complete", output: { allowed: false, applied: false } });
    expect(events).not.toHaveBeenCalled();
  });
  it("waits on real tool completion without cancelling the effect and supports aborting just the waiter", async () => {
    const started = deferred<void>(), release = deferred<void>();
    apply.mockImplementation(async () => { started.resolve(); await release.promise; return { stored: true }; });
    const work = executor.execute(call()); await started.promise;
    const controller = new AbortController(), waiting = executor.waitForSettled(brainId, controller.signal);
    controller.abort(new Error("only stop waiting")); await expect(waiting).rejects.toThrow("only stop waiting");
    release.resolve(); expect(await work).toMatchObject({ state: "complete" });
  });
});

describe("settings discovery and declared capability", () => {
  it("adds a distinct default-Ask permission and excludes it from neural capabilities when Off", () => {
    expect(DEFAULT_TOOL_PERMISSIONS.find(value => value.toolId === "studio.configure")).toMatchObject({ label: "Omni interface settings", level: "ask" });
    const service = { externalToolSchemas: new Map() } as unknown as BrainService;
    const schemas = BrainService.prototype.neuralToolSchemas.call(service, { config: DEFAULT_CONFIG, toolPermissions: [
      { toolId: "studio.configure", label: "Settings", level: "off", updatedAt: at }
    ] } as BrainDocument);
    expect(schemas.some(value => value.id === "studio.configure")).toBe(false);
    expect(schemas.find(value => value.id === "studio.settings")).toMatchObject({ grant: "auto", actions: ["inspect-access", "open-permissions"] });
    expect(initialCapabilityCurriculumPacks().some(value => value.id === declaredStudioSettingsCapabilityPack().id)).toBe(true);
  });
  it("uses a canonical revision-bound review fingerprint", () => {
    const review = { kind: "omni-settings-review" as const, brainId, operation: "interface.update", label: "Settings", registryRevision: 1,
      requiresHumanReview: false, requested: { second: 2, first: 1 }, current: { revision: 1 } };
    expect(studioSettingsReviewFingerprint(review)).toBe(studioSettingsReviewFingerprint({ ...review, requested: { first: 1, second: 2 } }));
    expect(studioSettingsReviewFingerprint(review)).not.toBe(studioSettingsReviewFingerprint({ ...review, current: { revision: 2 } }));
  });
});
