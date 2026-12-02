/** Metadata/documents, inert planner and real writer/receipt queues only.
 * No brain/model constructors, native worker, training, provider or plugin code. */
import { mkdtemp, readFile, rm, writeFile, mkdir } from "node:fs/promises";
import { EventEmitter } from "node:events";
import { chromium } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainSettingsBridge } from "../src/main/brainSettingsBridge";
import { ChatWorkspaceControlService } from "../src/main/chatWorkspaceControlService";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { InstanceLifecycleController } from "../src/main/instanceLifecycleController";
import { MobileGateway } from "../src/main/mobileGateway";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import { assertResourceConfiguration, resourceConfigurationHash, type ResourceConfigurationGuard } from "../src/main/resourceConfigurationGuard";
import { DEFAULT_CONFIG, type BrainConfig, type BrainDocument, type BrainSummary, type WorkingMemoryPlanRequest, type WorkingMemoryResourcePlan } from "../src/shared/types";
import type { ChatResourceOperation } from "../src/shared/chatWorkspaceControls";
import type { AgentForkService } from "../src/main/agentForkService";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";

function deferred() { let resolve!: () => void; const promise = new Promise<void>(done => { resolve = done; }); return { promise, resolve }; }
const roots: string[] = [], controls: ChatWorkspaceControlService[] = [], releases: Array<() => void> = [];
afterEach(async () => { for (const release of releases.splice(0)) release(); await Promise.all(controls.splice(0).map(value => value.close()));
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-settings-bridge-")); roots.push(root);
  const docs = new Map(["one", "peer"].map(id => [id, { schemaVersion: 1, id, name: id, createdAt: "2026-11-18T00:00:00Z", updatedAt: "2026-11-18T00:00:00Z",
    readiness: { state: "ready", startedAt: "2026-11-18T00:00:00Z" }, lineage: { rootId: id, generation: 0 }, concepts: {}, synapses: {}, ideas: [], workingMemory: [],
    liquidState: { values: [], timeConstants: [], lastUpdatedAt: "2026-11-18T00:00:00Z" }, messages: [], traces: [], trainingSources: [],
    counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 },
    config: { ...structuredClone(DEFAULT_CONFIG), name: id, idleCognition: false, contextWindowTokens: 4096, workingMemoryMode: "manual", systemRamMode: "manual", systemRamSharePercent: 50,
      deviceResources: { version: 1, allocations: [], storageDirectories: ["/already-selected/private-drive"], allowStorageSpill: true, autoIncreaseStorage: false } }
  } as BrainDocument]));
  const committed: BrainConfig[] = [];
  const commit = async (id: string, config: BrainConfig) => { docs.get(id)!.config = structuredClone(config); docs.get(id)!.name = config.name; committed.push(structuredClone(config)); return structuredClone(docs.get(id)!); };
  const repository = Object.assign(Object.create(BrainRepository.prototype), {
    root, initialize: vi.fn(async () => undefined), get: vi.fn(async (id: string) => structuredClone(docs.get(id)!)),
    list: vi.fn(async () => [...docs.values()]), prepareConfig: vi.fn((config: BrainConfig) => structuredClone(config)),
    save: vi.fn(async (brain: BrainDocument) => commit(brain.id, brain.config)), updateConfigUnlocked: vi.fn(commit),
    migrateIndependentActiveMode: vi.fn(async () => { throw new Error("No installation-wide migration is allowed in this fixture"); })
  }) as BrainRepository;
  const forbidden = vi.fn(async () => { throw new Error("No native lifecycle operation permitted"); });
  const lifecycle = new InstanceLifecycleController(root, { inspect: forbidden, fit: forbidden, load: forbidden, suspend: forbidden });
  let resourceAllowed = true, current = true;
  const plan = vi.fn(async (request: WorkingMemoryPlanRequest) => ({ schemaVersion: 1, mode: request.mode, allowed: resourceAllowed,
    blockers: resourceAllowed ? [] : ["Selected allocation does not fit"], warnings: [],
    context: { selectedTokens: Number(request.requestedContextTokens ?? 8192), evidence: { contextOffloadBudgetBytes: 0 } },
    resources: { configuredMemorySpillBytes: 0, storagePoolMode: request.storagePoolMode ?? "auto", sharedStoragePoolBytes: Number(request.storagePoolBytes ?? 0) },
    offload: { residentMemoryItems: 64, estimatedSlowdownPercent: 0, benchmark: { storageBytesPerSecond: 1 } },
    deviceResources: { budgets: [{ deviceId: "ram:system", kind: "ram" }, { deviceId: "gpu:one", kind: "gpu" }, { deviceId: "storage:one", kind: "storage" }] }
  } as unknown as WorkingMemoryResourcePlan));
  const nativeConfig = vi.fn(async () => undefined), nativeState = vi.fn(async () => ({ learnedRuntimeResident: false }));
  const service = Object.assign(Object.create(BrainService.prototype), { repository, instanceLifecycle: lifecycle, planWorkingMemory: plan,
    requireRuntimeAdmissionOpen: vi.fn(), pausedChatLearning: new Set(), chatSlowLearningTimers: new Map(), chatSlowLearning: new Set(),
    engine: { cancelBackgroundRequest: vi.fn(() => false), request: nativeConfig, tryRequest: nativeConfig },
    updateChatParameterLearningRuntime: vi.fn(), selectCompletedActionLearningOwner: vi.fn(),
    inspectNativeInstance: nativeState,
    chatOutputBudgetRecovery: vi.fn(() => undefined), checkpointAgentRamWaits: new Map(), liveChatTurns: new Map(),
    updateConfig: vi.fn(async (id: string, config: BrainConfig, guard?: ResourceConfigurationGuard) => withBrainWrite(repository, id, async () => {
      await assertResourceConfiguration(docs.get(id)!.config, guard); await guard?.applying?.(); await assertResourceConfiguration(docs.get(id)!.config, guard);
      return commit(id, config);
    }, guard?.signal)), startFullMerge: forbidden, fullMergeStatus: forbidden
  }) as BrainService;
  const source = new AbortController(), authority: HostActionOriginAuthority = { revision: "current-setting-policy", signal: source.signal,
    assertCurrent: vi.fn(async () => { if (!current) throw new Error("Authority revoked"); }) };
  const quiescent = deferred(); quiescent.resolve();
  const applied = vi.fn(), workspace = new ChatWorkspaceControlService(join(root, "receipts"), repository, service, forbidden, Date.now,
    { waitForQuiescent: vi.fn(async () => quiescent.promise), onSettingsApplied: applied }); controls.push(workspace);
  const forks = { rootFor: vi.fn((id: string) => id), check: vi.fn(async () => undefined) } as unknown as Pick<AgentForkService, "rootFor" | "check">;
  const cancelOptional = vi.fn(async () => undefined), bridge = new BrainSettingsBridge({ repository, service, workspaceControls: workspace, agentForks: forks, cancelOptionalCycle: cancelOptional });
  const expected = () => resourceConfigurationHash(docs.get("one")!.config);
  const execute = (operation: string, args: unknown = {}) => bridge.execute("one", operation, args, "request", source.signal, authority);
  async function holdWriter() { const gate = deferred(), ready = deferred(); releases.push(gate.resolve);
    const done = withBrainWrite(repository, "one", async () => { ready.resolve(); await gate.promise; }); await ready.promise; return { release: gate.resolve, done }; }
  async function finish(receipt: ChatResourceOperation) { await vi.waitFor(async () => expect(["applied", "failed", "cancelled"]).toContain((await workspace.resourceStatus("one", receipt.id)).state)); return workspace.resourceStatus("one", receipt.id); }
  return { root, docs, repository, service, workspace, bridge, source, authority, forks, cancelOptional, plan, applied, committed, lifecycle, forbidden, expected, execute, holdWriter, finish, nativeConfig, nativeState,
    revoke: () => { current = false; }, deny: () => { resourceAllowed = false; } };
}

async function companionFixture(f: Awaited<ReturnType<typeof fixture>>) {
  const gateway = new MobileGateway({ root: f.root, list: async () => [{ id: "one", name: "Settings fixture" } as BrainSummary], get: id => f.repository.get(id, false) },
    { ingestPaths: f.forbidden }, Object.assign(new EventEmitter(), { sendMobileTurn: f.forbidden, cancel: () => 0 }));
  gateway.attachBrainSettings(f.bridge);
  const pairing = await gateway.startPairing({ allowLan: false });
  const host = `http://127.0.0.1:${pairing.port}`;
  const { token, device } = await (await fetch(host + "/v1/pair", { method: "POST",
    headers: { "content-type": "application/json", connection: "close" },
    body: JSON.stringify({ code: pairing.code, deviceName: "Temporary settings fixture" }) })).json();
  const request = (body?: unknown, brainId = "one", authorized = true, route = "settings") => fetch(`${host}/v1/brains/${brainId}/${route}`, {
    method: body === undefined ? "GET" : "POST", headers: { connection: "close", "content-type": "application/json",
      ...(authorized ? { authorization: `Bearer ${token}` } : {}) },
    ...(body === undefined ? {} : { body: JSON.stringify(body) })
  });
  return { gateway, request, device, host };
}

it("projects saved agent-family policy without refreshing the family and applies edits only after exact local approval", async () => {
  const f = await fixture();
  const doc = f.docs.get("one")!, peer = f.docs.get("peer")!;
  doc.config = { ...doc.config, agentForkEnabled: true, agentMaxConcurrent: 4, agentBranchOverrideEnabled: true };
  peer.lineage = { rootId: "one", parentId: "one", generation: 1 };
  const { gateway, request } = await companionFixture(f);
  const reviews: string[] = [];
  let decision: "approve" | "decline" | "change-config" = "approve";
  gateway.attachCompanionAccess({
    brain: { toolPermissionPresentation: async () => ({ revision: 1, records: [] }), setToolPermission: f.forbidden },
    plugins: { list: async () => [], package: f.forbidden, instance: f.forbidden, activate: f.forbidden,
      setEnabled: f.forbidden, setInstanceAccess: f.forbidden, installReviewedDraft: f.forbidden },
    agentFamily: {
      inspectCompanionAgentFamily: brainId => f.bridge.inspectCompanionAgentFamily(brainId),
      applyCompanionAgentFamily: (...args) => f.bridge.applyCompanionAgentFamily(...args)
    },
    approve: async ({ detail }) => {
      reviews.push(detail);
      if (decision === "change-config") doc.config = { ...doc.config, description: "Newer local change" };
      return decision !== "decline";
    }
  });
  const access = (body?: unknown, brainId = "one", authorized = true) => request(body, brainId, authorized, "access");
  const read = async () => (await (await access()).json()).agentFamily;
  try {
    expect((await access(undefined, "one", false)).status).toBe(401);
    const first = await read();
    expect(first).toMatchObject({ policyRevision: expect.stringMatching(/^[a-f0-9]{64}$/), configSha256: f.expected(),
      enabled: true, maximum: 4, branchOverrideEnabled: true });
    expect((await (await access(undefined, "peer")).json()).agentFamily).toBeUndefined();
    expect(f.forks.check).not.toHaveBeenCalled();
    expect(f.committed).toHaveLength(0);
    const selection = { kind: "agent-family-policy", confirmed: true, policyRevision: first.policyRevision, configSha256: first.configSha256 };
    const lower = { ...selection, action: "lower-limit", maximum: 2 };
    for (const bad of [{ ...lower, confirmed: false }, { ...lower, branchOverrideEnabled: false }, { ...lower, maximum: 0 },
      { ...selection, action: "enable" }, { ...selection, action: "disable", maximum: 2 }]) {
      expect((await access(bad)).status).toBe(400);
    }
    expect((await access({ ...lower, maximum: 5 })).status).toBe(409);
    expect((await access(lower, "peer")).status).toBe(409);
    expect(reviews).toHaveLength(0);

    decision = "change-config";
    expect((await access(lower)).status).toBe(409);
    expect(doc.config).toMatchObject({ description: "Newer local change", agentMaxConcurrent: 4 });
    expect(reviews[0]).toContain("Maximum concurrent agents: 4 → 2");
    expect(f.committed).toHaveLength(0);
    expect(f.forks.check).not.toHaveBeenCalled();

    decision = "approve";
    const reviewed = await read();
    const other = structuredClone(peer.config), before = structuredClone(doc.config);
    const response = await access({ ...lower, configSha256: reviewed.configSha256 });
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ schemaVersion: 1, brainId: "one", state: "applied" });
    expect(doc.config).toEqual({ ...before, agentMaxConcurrent: 2 });
    expect(peer.config).toEqual(other);
    expect(f.forks.check).toHaveBeenCalledExactlyOnceWith("one");
    expect((await access({ ...lower, configSha256: f.expected(), maximum: 1 })).status).toBe(409);

    const current = await read();
    const disable = { ...selection, action: "disable", policyRevision: current.policyRevision, configSha256: current.configSha256 };
    const disabled = await access(disable);
    expect(disabled.status).toBe(200);
    expect(await disabled.json()).toMatchObject({ state: "applied" });
    expect(reviews.at(-1)).toContain("Agent forking: On → Off");
    expect(doc.config).toEqual({ ...before, agentForkEnabled: false, agentMaxConcurrent: 2 });
    const after = await read();
    expect(after).toMatchObject({ enabled: false, maximum: 2, branchOverrideEnabled: true });
    const configure = { ...selection, action: "configure", configSha256: after.configSha256, policyRevision: after.policyRevision,
      enabled: true, maximum: 6, branchOverrideEnabled: false };
    for (const bad of [{ ...configure, branchOverrideEnabled: "false" }, { ...configure, maximum: Number.MAX_SAFE_INTEGER + 1 },
      { ...configure, enabled: null }, { ...configure, toolPermission: "allow" }]) {
      expect((await access(bad)).status).toBe(400);
    }
    const beforeConfigureReviews = reviews.length;
    expect((await access(configure, "one", false)).status).toBe(401);
    expect((await access(configure, "peer")).status).toBe(409);
    expect((await access({ ...configure, enabled: false, maximum: 2, branchOverrideEnabled: true })).status).toBe(409);
    expect(reviews).toHaveLength(beforeConfigureReviews);
    const changed = await access(configure);
    expect(changed.status).toBe(200);
    expect(await changed.json()).toMatchObject({ state: "applied" });
    expect(first.canConfigure).toBe(true);
    expect(reviews.at(-1)).toContain("Agent forking: Off → On");
    expect(reviews.at(-1)).toContain("Maximum concurrent agents: 2 → 6");
    expect(reviews.at(-1)).toContain("Best Work branch override: On → Off");
    expect(doc.config).toEqual({ ...before, agentForkEnabled: true, agentMaxConcurrent: 6, agentBranchOverrideEnabled: false });
    expect(peer.config).toEqual(other);
    expect((await access(configure)).status).toBe(409);
    decision = "decline";
    const saved = await read();
    const declined = await access({ ...configure, configSha256: saved.configSha256, policyRevision: saved.policyRevision, maximum: 1 });
    expect(declined.status).toBe(200);
    expect(await declined.json()).toMatchObject({ state: "declined" });
    expect(doc.config.agentMaxConcurrent).toBe(6);
    expect(f.committed).toHaveLength(3);
    expect(f.forbidden).not.toHaveBeenCalled();
  } finally { await gateway.stop(); }
});

describe("paired one-brain settings", () => {
  it("keeps learning on for every saved brain and refuses an old companion's off request", async () => {
    const f = await fixture();
    const doc = f.docs.get("one")!;
    doc.config = { ...doc.config, architectureChoice: "basic", onlineLearning: false };
    const view = await f.bridge.inspectCompanion("one");
    expect(view).toMatchObject({ onlineLearning: true });
    await expect(f.bridge.applyCompanion("one", { setting: "onlineLearning", value: false,
      configSha256: view.configSha256 }, "old-client-disable", f.authority)).rejects.toThrow(/always on/);
    expect(f.committed).toEqual([]);
    await expect(f.bridge.inspectCompanion("peer")).resolves.toHaveProperty("onlineLearning", true);
  });
  it("publishes only safe reviewed choices and rejects unconfirmed, foreign and stale mutations", async () => {
    const f = await fixture(), { gateway, request } = await companionFixture(f);
    try {
      expect((await request(undefined, "one", false)).status).toBe(401);
      const opened = await request();
      expect(opened.status).toBe(200);
      const review = await opened.json();
      expect(review).toEqual({ schemaVersion: 1, brainId: "one", configSha256: f.expected(), onlineLearning: true,
        activeMode: false, bestWorkEnabled: false, bestWorkExplorationBranches: 16, autoLoad: false, autoLoadRevision: 0 });
      const change = { brainId: "one", configSha256: review.configSha256, confirmed: true, setting: "activeMode", value: true };
      for (const invalid of [{ ...change, confirmed: false }, { ...change, setting: "toolPermissions" }, { ...change, patch: { idleCognition: true } },
        { ...change, setting: "deviceResources", value: "/private-drive" }, { ...change, setting: "bestWorkExplorationBranches", value: 17 }])
        expect((await request(invalid)).status).toBe(400);
      expect((await request(change, "peer")).status).toBe(400);
      expect(f.committed).toHaveLength(0);
      const saved = await request(change);
      expect(saved.status).toBe(200);
      expect(await saved.json()).toMatchObject({ brainId: "one", activeMode: true, onlineLearning: true });
      expect((await request({ ...change, value: false })).status).toBe(409);
      expect(f.docs.get("peer")!.config.onlineLearning).toBe(true);
      expect(f.docs.get("one")!.config.onlineLearning).toBe(true);
    } finally { await gateway.stop(); }
  });

  it("updates Active mode, Best Work and exact Auto-load without loading or replanning resources", async () => {
    const f = await fixture(), { gateway, request } = await companionFixture(f);
    try {
      const before = structuredClone(f.docs.get("one")!.config);
      const change = async (setting: string, value: boolean | number, autoLoadRevision?: number) => {
        const response = await request({ brainId: "one", configSha256: f.expected(), confirmed: true, setting, value,
          ...(autoLoadRevision === undefined ? {} : { autoLoadRevision }) });
        expect(response.status).toBe(200);
        return response.json();
      };
      expect(await change("activeMode", true)).toMatchObject({ activeMode: true });
      expect(await change("bestWorkEnabled", true)).toMatchObject({ bestWorkEnabled: true });
      expect(await change("bestWorkExplorationBranches", 3)).toMatchObject({ bestWorkExplorationBranches: 3 });
      expect(await change("autoLoad", true, 0)).toMatchObject({ autoLoad: true, autoLoadRevision: 1 });
      expect((await request({ brainId: "one", configSha256: f.expected(), confirmed: true, setting: "autoLoad", value: false, autoLoadRevision: 0 })).status).toBe(409);
      expect(f.docs.get("one")!.config).toEqual({ ...before, idleCognition: true, bestWorkEnabled: true, bestWorkExplorationBranches: 3 });
      expect(f.docs.get("peer")!.config).toMatchObject({ idleCognition: false, bestWorkEnabled: false, bestWorkExplorationBranches: 16 });
      expect(f.service.updateConfig).not.toHaveBeenCalled();
      expect(f.plan).not.toHaveBeenCalled();
      expect(f.forbidden).not.toHaveBeenCalled();
    } finally { await gateway.stop(); }
  });

  it("does not commit a reviewed mutation after the request loses its native pairing while waiting for the writer", async () => {
    const f = await fixture(), { gateway, request, device } = await companionFixture(f), held = await f.holdWriter();
    try {
      const entered = deferred(), original = f.service.setBestWorkPreference.bind(f.service);
      f.service.setBestWorkPreference = async (...args: Parameters<BrainService["setBestWorkPreference"]>) => { entered.resolve(); return original(...args); };
      const pending = request({ brainId: "one", configSha256: f.expected(), confirmed: true, setting: "bestWorkEnabled", value: true });
      await Promise.race([entered.promise, pending.then(response => { throw new Error(`Expected an admitted settings write, got HTTP ${response.status}`); })]);
      await gateway.revoke(device.id);
      held.release(); await held.done;
      expect((await pending).status).toBe(409);
      expect(f.docs.get("one")!.config.bestWorkEnabled).toBe(false);
      expect(f.committed).toHaveLength(0);
    } finally { held.release(); await gateway.stop(); }
  });

  it("sends only the warm worker's selected Best Work preference and restores it if pairing ends before the document commit", async () => {
    const f = await fixture(), { gateway, request, device } = await companionFixture(f), entered = deferred(), replied = deferred();
    try {
      vi.spyOn(f.lifecycle, "isLoaded").mockReturnValue(true);
      f.nativeState.mockResolvedValue({ learnedRuntimeResident: true });
      f.nativeConfig.mockImplementationOnce(async () => { entered.resolve(); await replied.promise; });
      const pending = request({ brainId: "one", configSha256: f.expected(), confirmed: true, setting: "bestWorkExplorationBranches", value: 3 });
      await Promise.race([entered.promise, pending.then(response => { throw new Error(`Expected the guarded Worker request, got HTTP ${response.status}`); })]);
      expect(f.nativeConfig).toHaveBeenNthCalledWith(1, "update_config", {
        brainId: "one", storagePath: join(f.root, "one"), config: { bestWorkExplorationBranches: 3 }
      }, 300_000);
      await gateway.revoke(device.id);
      replied.resolve();
      expect((await pending).status).toBe(409);
      expect(f.committed).toHaveLength(0);
      expect(f.nativeConfig).toHaveBeenNthCalledWith(2, "update_config", {
        brainId: "one", storagePath: join(f.root, "one"), config: { bestWorkExplorationBranches: 16 }
      }, 300_000);
    } finally { replied.resolve(); await gateway.stop(); }
  });

  it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("pairs in Chromium and requires confirmation before an actual settings write", async () => {
    const f = await fixture(), { gateway, host } = await companionFixture(f);
    const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
    try {
      const pairing = await gateway.startPairing({ allowLan: false });
      const page = await browser.newPage(); page.setDefaultTimeout(3000);
      await page.goto(host + "/companion/");
      await page.locator("#pair-code").fill(pairing.code);
      await page.locator("#pair button[type=submit]").click();
      await page.locator("#brains").waitFor({ state: "visible" });
      await page.getByText("Brain settings", { exact: true }).click();
      await page.getByRole("button", { name: "Review brain settings" }).click();
      const change = page.getByRole("button", { name: "Enable Active mode" });
      await change.waitFor();
      expect(await page.getByRole("button", { name: /background learning/i }).count()).toBe(0);
      page.once("dialog", dialog => void dialog.dismiss());
      await change.click();
      expect(f.committed).toHaveLength(0);
      page.once("dialog", dialog => void dialog.accept());
      await change.click();
      await page.getByRole("button", { name: "Disable Active mode" }).waitFor();
      expect(f.docs.get("one")!.config.idleCognition).toBe(true);
    } finally { await browser.close(); await gateway.stop(); }
  }, 15_000);
});

describe("queued one-brain configuration adapters", () => {
  it("describes real editable operations and inspects metadata without paths, Load or peer reads", async () => {
    const f = await fixture(), result = await f.execute("brain.inspect");
    expect(result).toMatchObject({ brainId: "one", expectedConfigSha256: f.expected(), autoLoad: { enabled: false, revision: 0 }, modelLoadedByAction: false });
    expect(JSON.stringify(result)).not.toContain("/already-selected/private-drive"); expect(f.forbidden).not.toHaveBeenCalled();
    expect(f.repository.get).not.toHaveBeenCalledWith("peer", expect.anything());
    expect(f.bridge.operations().filter(value => value.requiresHumanReview).map(value => value.id)).toEqual(["brain.active-mode", "brain.auto-load", "brain.agents"]);
  });
  it("returns queued while its native writer is busy, then changes only the reviewed brain", async () => {
    const f = await fixture(), hold = await f.holdWriter();
    const receipt = await f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch: { name: "Reviewed title", bestWorkEnabled: true } }) as ChatResourceOperation;
    expect(receipt.state).toBe("queued"); expect(f.committed).toHaveLength(0); expect(f.applied).not.toHaveBeenCalled();
    hold.release(); await hold.done;
    expect(await f.finish(receipt)).toMatchObject({ state: "applied", settingOperation: "brain.configure" });
    expect(f.docs.get("one")!.config.name).toBe("Reviewed title"); expect(f.docs.get("peer")!.config.name).toBe("peer");
    expect(f.applied).toHaveBeenCalledTimes(1); expect(f.forbidden).not.toHaveBeenCalled();
  });
  it.each(["stale", "revoked", "cancelled"] as const)("does not overwrite at the guarded boundary after %s", async cause => {
    const f = await fixture(), hold = await f.holdWriter();
    const receipt = await f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch: { description: "Reviewed description" } }) as ChatResourceOperation;
    if (cause === "stale") f.docs.get("one")!.config.name = "Newer human choice";
    if (cause === "revoked") f.revoke();
    if (cause === "cancelled") await f.execute("brain.operation-cancel", { operationId: receipt.id });
    hold.release(); await hold.done;
    expect((await f.finish(receipt)).state).toBe(cause === "cancelled" ? "cancelled" : "failed");
    expect(f.committed).toHaveLength(0); expect(f.applied).not.toHaveBeenCalled();
  });
  it("preflights storage/accelerator allocations without inventing paths or changing geometry", async () => {
    const f = await fixture();
    const receipt = await f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch: { storagePoolMode: "manual", storagePoolBytes: 4096,
      deviceResources: { allocations: [{ deviceId: "storage:one", enabled: true, mode: "manual", percent: 50, autoIncrease: false }] } } }) as ChatResourceOperation;
    expect((await f.finish(receipt)).state).toBe("applied");
    expect(f.docs.get("one")!.config).toMatchObject({ storagePoolMode: "manual", storagePoolBytes: 4096, contextWindowTokens: 4096,
      deviceResources: { storageDirectories: ["/already-selected/private-drive"] } });
    expect(f.plan.mock.calls[0]![0]).toMatchObject({ requestedContextTokens: "4096", storagePoolBytes: "4096" });
  });
  it("returns a blocked preflight without queuing or changing allocations", async () => {
    const f = await fixture(); f.deny();
    expect(await f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch: { contextWindowTokens: 8192 } })).toMatchObject({ allowed: false, state: "blocked", applied: false });
    expect(f.committed).toHaveLength(0); expect(f.applied).not.toHaveBeenCalled();
  });
  it("rejects immutable/derived/private fields, new paths and contradictory resource choices", async () => {
    const f = await fixture();
    for (const patch of [{ nativeArchitecture: {} }, { architectureChoice: "basic" }, { runtime: "other" }, { workingMemorySlots: 1 }, { memoryResidentItems: 1 },
      { onlineLearning: false }, { idleCognition: true }, { agentForkEnabled: true }, { personalized: false },
      { deviceResources: { storageDirectories: ["/unselected/path"] } }, { contextWindowTokens: 8192, workingMemoryMode: "auto" },
      { systemRamMode: "manual", systemRamSharePercent: 60, deviceResources: { allocations: [{ deviceId: "ram:system", enabled: true, mode: "manual", percent: 70, autoIncrease: false }] } }])
      await expect(f.execute("brain.configure", { expectedConfigSha256: f.expected(), patch })).rejects.toThrow();
    expect(f.committed).toHaveLength(0);
  });
  it("keeps the legacy settings call from disabling learning or cancelling its work", async () => {
    const f = await fixture();
    await expect(f.service.setOnlineLearning("one", false)).rejects.toThrow(/always on/);
    expect(f.docs.get("one")!.config.onlineLearning).toBe(true);
    expect(f.service.engine.cancelBackgroundRequest).not.toHaveBeenCalled();
  });
  it("uses guarded owner-only Active mode and agent setters, not broad updateConfig", async () => {
    const f = await fixture(); f.docs.get("one")!.config.idleCognition = true;
    const active = await f.execute("brain.active-mode", { expectedConfigSha256: f.expected(), enabled: false }) as ChatResourceOperation;
    expect((await f.finish(active)).state).toBe("applied"); expect(f.cancelOptional).toHaveBeenCalledExactlyOnceWith("one");
    const inspected = await f.execute("brain.inspect") as { agents: { revision: string } };
    const agents = await f.execute("brain.agents", { expectedConfigSha256: f.expected(), expectedRevision: inspected.agents.revision,
      settings: { agentForkEnabled: true, agentMaxConcurrent: 3, agentBranchOverrideEnabled: false } }) as ChatResourceOperation;
    expect((await f.finish(agents)).state).toBe("applied"); expect(f.docs.get("one")!.config.agentMaxConcurrent).toBe(3);
    expect(f.repository.migrateIndependentActiveMode).not.toHaveBeenCalled(); expect(f.service.updateConfig).not.toHaveBeenCalled();
  });
  it("never alters a different main brain through a child-agent request", async () => {
    const f = await fixture(); vi.mocked(f.forks.rootFor).mockReturnValue("peer");
    const inspected = await f.execute("brain.inspect") as { agents: { revision: string } };
    await expect(f.execute("brain.agents", { expectedConfigSha256: f.expected(), expectedRevision: inspected.agents.revision,
      settings: { agentForkEnabled: true, agentMaxConcurrent: 1, agentBranchOverrideEnabled: false } })).rejects.toThrow("main brain");
    expect(f.committed).toHaveLength(0);
  });
  it("uses a persisted auto-load revision without Load, and rejects a stale ABA toggle", async () => {
    const f = await fixture();
    const receipt = await f.execute("brain.auto-load", { expectedConfigSha256: f.expected(), enabled: true, expectedAutoLoadRevision: 0 }) as ChatResourceOperation;
    expect((await f.finish(receipt)).state).toBe("applied");
    expect(await f.lifecycle.autoLoadPreferences("one")).toMatchObject({ enabled: true, revision: 1 });
    await f.lifecycle.setAutoLoad("one", false); await f.lifecycle.setAutoLoad("one", true);
    await expect(f.execute("brain.auto-load", { expectedConfigSha256: f.expected(), enabled: false, expectedAutoLoadRevision: 1 })).rejects.toThrow("changed");
    expect(await f.lifecycle.autoLoadPreferences("one")).toMatchObject({ enabled: true, revision: 3 }); expect(f.forbidden).not.toHaveBeenCalled();
  });
  it("upgrades legacy auto-load metadata while preserving its choice and checks guarded writes", async () => {
    const f = await fixture(), directory = join(f.root, ".instance-lifecycle"); await mkdir(directory);
    await writeFile(join(directory, "one.json"), JSON.stringify({ version: 1, brainId: "one", autoLoad: true }));
    expect(await f.lifecycle.autoLoadPreferences("one")).toMatchObject({ enabled: true, revision: 0 });
    const source = new AbortController(); source.abort();
    await expect(f.lifecycle.setAutoLoad("one", false, { expectedRevision: 0, signal: source.signal, assertCurrent: async () => undefined })).rejects.toThrow();
    expect(JSON.parse(await readFile(join(directory, "one.json"), "utf8")).autoLoad).toBe(true);
  });
  it("defers a public-result API until quiescence, releasing the writer before its own lock", async () => {
    const f = await fixture(), gate = deferred(), ready = vi.fn(async () => gate.promise), applied = vi.fn(() => { throw new Error("UI hook failure is not a failed mutation"); });
    releases.push(gate.resolve);
    const queue = new ChatWorkspaceControlService(join(f.root, "deferred"), f.repository, f.service, f.forbidden, Date.now,
      { waitForQuiescent: ready, onSettingsApplied: applied }); controls.push(queue);
    const effect = vi.fn(async (guard: ResourceConfigurationGuard) => withBrainWrite(f.repository, "one", async () => {
      await assertResourceConfiguration(f.docs.get("one")!.config, guard); await guard.applying?.(); return { configured: true, authorityGranted: false };
    }, guard.signal));
    const receipt = await queue.queueDeferredSettingsOperation("one", { expectedConfigSha256: f.expected(), settingOperation: "plugins.backend.configure" }, f.source.signal, f.authority, effect);
    expect(receipt.state).toBe("queued"); expect(effect).not.toHaveBeenCalled(); gate.resolve();
    await vi.waitFor(async () => expect((await queue.resourceStatus("one", receipt.id)).state).toBe("applied"));
    expect(await queue.resourceStatus("one", receipt.id)).toMatchObject({ result: { configured: true, authorityGranted: false } });
    expect(effect).toHaveBeenCalledTimes(1); expect(applied).toHaveBeenCalledTimes(1);
  });
});
