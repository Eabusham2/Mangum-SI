import type { BrainRepository } from "./brainRepository";
import type { BrainService } from "./brainService";
import type { AgentForkService } from "./agentForkService";
import type { ChatWorkspaceControlService } from "./chatWorkspaceControlService";
import type { BrainConfig, BrainDocument, WorkingMemoryPlanRequest } from "../shared/types";
import type { DeviceResourceSettings } from "../shared/deviceResources";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import { DEFAULT_DEVICE_RESOURCE_SETTINGS } from "../shared/deviceResources";
import { reviewedResourceEnvelope } from "../shared/resourceEnvelope";
import { agentForkPolicy, requireAgentForkSettingsUpdate } from "./agentForkPolicy";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";
import { assertResourceConfiguration, resourceConfigurationHash, type ResourceConfigurationGuard } from "./resourceConfigurationGuard";
import { withBrainWrite } from "./brainWriteCoordinator";
import { reviewedAgentFamilySettings, type MobileAgentFamilyChange, type MobileAgentFamilySnapshot, type MobileAgentFamilySource,
  type MobileBrainSettingChange, type MobileBrainSettingsSnapshot } from "./mobileBrainSettings";
import type { ChatResourceOperation } from "../shared/chatWorkspaceControls";
import { isSideChatForkId } from "../shared/sideChat";

export interface BrainSettingsOperationDescriptor {
  id: string; label: string; mutates: boolean; requiresHumanReview: boolean; inputSchema: Record<string, unknown>;
}
export interface BrainSettingsBridgeDependencies {
  repository: BrainRepository;
  service: Pick<BrainService, "planWorkingMemory" | "updateConfig" | "setOnlineLearning" | "setBestWorkPreference" | "instanceAutoLoadPreferences" | "setInstanceAutoLoad" | "requireRuntimeAdmissionOpen">;
  workspaceControls: Pick<ChatWorkspaceControlService, "queueSettingsOperation" | "resourceStatus" | "cancelSettingsOperation" | "settleSettingsOperation">;
  agentForks?: Pick<AgentForkService, "rootFor" | "check">;
  cancelOptionalCycle?(brainId: string): Promise<unknown>;
}
const HASH = /^[a-f0-9]{64}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const EDITABLE = ["name", "description", "bestWorkEnabled", "bestWorkExplorationBranches", "learningRate", "traceDetail", "retainSourceText",
  "systemRamMode", "systemRamSharePercent", "workingMemoryMode", "contextWindowTokens", "storagePoolMode", "storagePoolBytes", "deviceResources"] as const;
const RESOURCE_FIELDS = new Set(["systemRamMode", "systemRamSharePercent", "workingMemoryMode", "contextWindowTokens", "storagePoolMode", "storagePoolBytes", "deviceResources"]);
const object = (properties: Record<string, unknown>, required = Object.keys(properties)): Record<string, unknown> => ({ type: "object", additionalProperties: false, properties, required });
const bool = { type: "boolean" }, hash = { type: "string", pattern: "^[a-f0-9]{64}$" }, identity = { type: "string", minLength: 1, maxLength: 128 };
const allocation = object({ deviceId: identity, enabled: bool, mode: { type: "string", enum: ["auto", "manual"] }, percent: { type: "number", minimum: 0, maximum: 100 }, autoIncrease: bool });
const regional = object({ version: { const: 1 }, enabled: bool, mode: { const: "manual" }, routes: { type: "array", items: object({
  regionId: identity, deviceId: identity, executionMode: { enum: ["native", "packed-cpu-tile-fallback"] }, acknowledgePackedCpuFallback: { const: true }
}, ["regionId", "deviceId", "executionMode"]) } });
const patchSchema = object({ name: { type: "string", minLength: 1 }, description: { type: "string" }, bestWorkEnabled: bool,
  bestWorkExplorationBranches: { type: "integer", minimum: 1, maximum: 16 }, learningRate: { type: "number", exclusiveMinimum: 0 },
  traceDetail: { enum: ["summary", "standard", "research"] }, retainSourceText: bool,
  systemRamMode: { enum: ["auto", "manual"] }, systemRamSharePercent: { type: "number", minimum: 30, maximum: 100 },
  workingMemoryMode: { enum: ["auto", "extended", "manual"] }, contextWindowTokens: { type: "integer", minimum: 8 },
  storagePoolMode: { enum: ["auto", "manual"] }, storagePoolBytes: { type: "integer", minimum: 0 },
  deviceResources: object({ version: { const: 1 }, allocations: { type: "array", items: allocation }, allowStorageSpill: bool,
    autoIncreaseStorage: bool, regionalExecution: regional }, [])
}, []);
function fields(value: unknown, allowed: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || ![Object.prototype, null].includes(Object.getPrototypeOf(value)) ||
      Reflect.ownKeys(value).some(key => typeof key !== "string" || !allowed.includes(key))) throw new Error("Use only the declared brain settings fields.");
  return value as Record<string, unknown>;
}
function expected(value: unknown): string { if (typeof value !== "string" || !HASH.test(value)) throw new Error("Inspect the current brain settings before changing them."); return value; }
function ownedId(value: unknown): string { if (typeof value !== "string" || !ID.test(value)) throw new Error("Invalid brain settings operation identity."); return value; }

/** Host settings only. The bridge never creates/loads a brain, reads arbitrary
 * host paths, edits private BrainDocument state or grants any tool authority. */
export class BrainSettingsBridge {
  constructor(private readonly dependencies: BrainSettingsBridgeDependencies) {}

  /** Project the document the gateway already read. Never refresh a live family from GET. */
  inspectCompanionAgentFamily(brain: MobileAgentFamilySource): MobileAgentFamilySnapshot | undefined {
    if (!brain.config || brain.readiness?.state !== "ready" || brain.lineage?.rootId !== brain.id ||
        brain.lineage.parentId || isSideChatForkId(brain.id) || this.dependencies.agentForks?.rootFor(brain.id) !== brain.id) return;
    const { revision, settings } = agentForkPolicy(brain.config);
    return { policyRevision: revision, configSha256: resourceConfigurationHash(brain.config), enabled: settings.agentForkEnabled,
      maximum: settings.agentMaxConcurrent, branchOverrideEnabled: settings.agentBranchOverrideEnabled };
  }

  async applyCompanionAgentFamily(brainId: string, change: MobileAgentFamilyChange, authority: HostActionOriginAuthority): Promise<void> {
    ownedId(brainId);
    const { repository, workspaceControls, agentForks } = this.dependencies;
    const assertCurrent = async () => {
      authority.signal.throwIfAborted(); await authority.assertCurrent(); authority.signal.throwIfAborted();
      if (agentForks?.rootFor(brainId) !== brainId) throw new Error("The main agent family owner changed.");
    };
    await assertCurrent();
    const brain = await repository.get(brainId, false);
    const settings = brain.id === brainId && reviewedAgentFamilySettings(this.inspectCompanionAgentFamily(brain), change);
    if (!settings) throw new Error("The exact agent policy or main brain changed.");
    const receipt = await this.execute(brainId, "brain.agents", { expectedConfigSha256: change.configSha256,
      expectedRevision: change.policyRevision, settings }, authority.revision, authority.signal, { ...authority, assertCurrent }) as ChatResourceOperation;
    const saved = await workspaceControls.settleSettingsOperation(brainId, receipt.id);
    await assertCurrent();
    if (saved.state !== "applied" || saved.error || saved.appliedConfigSha256 !== saved.reviewedConfigSha256)
      throw new Error("Studio did not confirm the exact agent policy change.");
  }

  async inspectCompanion(brainId: string): Promise<MobileBrainSettingsSnapshot> {
    ownedId(brainId);
    if (isSideChatForkId(brainId)) throw new Error("A temporary side chat has no companion settings.");
    const { repository, service } = this.dependencies;
    const brain = await repository.get(brainId, false);
    if (brain.id !== brainId || brain.readiness.state !== "ready") throw new Error("No ready selected brain.");
    const { config } = brain, autoLoad = await service.instanceAutoLoadPreferences(brainId);
    if (autoLoad.brainId !== brainId) throw new Error("The Auto-load preference has a different owner.");
    return { schemaVersion: 1, brainId, configSha256: resourceConfigurationHash(config), onlineLearning: true,
      activeMode: config.idleCognition, bestWorkEnabled: config.bestWorkEnabled ?? false,
      bestWorkExplorationBranches: config.bestWorkExplorationBranches ?? 16, autoLoad: autoLoad.enabled, autoLoadRevision: autoLoad.revision };
  }

  async applyCompanion(brainId: string, change: MobileBrainSettingChange, requestId: string,
    authority: HostActionOriginAuthority): Promise<MobileBrainSettingsSnapshot> {
    const { repository, service, workspaceControls } = this.dependencies;
    const assertCurrent = async () => {
      authority.signal.throwIfAborted(); await authority.assertCurrent(); authority.signal.throwIfAborted();
      service.requireRuntimeAdmissionOpen();
    };
    const currentAuthority = { ...authority, assertCurrent };
    await assertCurrent();
    const before = await this.inspectCompanion(brainId), expectedConfigSha256 = change.configSha256;
    if (before.configSha256 !== expectedConfigSha256 || change.setting === "autoLoad" && before.autoLoadRevision !== change.autoLoadRevision)
      throw new Error("The selected settings changed. Review them again.");
    const { setting, value } = change;
    if (setting === "onlineLearning" && value === false) throw new Error("Chat learning is always on for saved brains.");
    let receipt: ChatResourceOperation;
    if (change.setting === "bestWorkEnabled" || change.setting === "bestWorkExplorationBranches") {
      const brain = await repository.get(brainId, false);
      if (resourceConfigurationHash(brain.config) !== expectedConfigSha256) throw new Error("The selected settings changed.");
      const patch = change.setting === "bestWorkEnabled" ? { bestWorkEnabled: change.value } : { bestWorkExplorationBranches: change.value };
      receipt = await workspaceControls.queueSettingsOperation(brainId, { expectedConfigSha256,
        reviewedConfigSha256: resourceConfigurationHash({ ...brain.config, ...patch }), settingOperation: "brain.configure" },
      authority.signal, currentAuthority, guard => service.setBestWorkPreference(brainId, patch, guard));
    } else {
      const operation = setting === "onlineLearning" ? "brain.online-learning" : setting === "activeMode" ? "brain.active-mode" : "brain.auto-load";
      receipt = await this.execute(brainId, operation, { expectedConfigSha256, enabled: value,
        ...(change.setting === "autoLoad" ? { expectedAutoLoadRevision: change.autoLoadRevision } : {}) }, requestId, authority.signal, currentAuthority) as ChatResourceOperation;
    }
    const saved = await workspaceControls.settleSettingsOperation(brainId, receipt.id);
    await assertCurrent();
    if (saved.state !== "applied" || saved.error || saved.appliedConfigSha256 !== saved.reviewedConfigSha256)
      throw new Error("Studio did not confirm the exact settings change.");
    const result = await this.inspectCompanion(brainId);
    await assertCurrent();
    if (result.configSha256 !== saved.appliedConfigSha256 || result[setting] !== value ||
        change.setting === "autoLoad" && result.autoLoadRevision !== change.autoLoadRevision + 1)
      throw new Error("The saved settings changed. Review the current selection.");
    return result;
  }

  operations(): BrainSettingsOperationDescriptor[] {
    const change = (extra: Record<string, unknown>) => object({ expectedConfigSha256: hash, ...extra });
    return [
      { id: "brain.inspect", label: "Inspect this brain's settings", mutates: false, requiresHumanReview: false, inputSchema: object({}) },
      { id: "brain.configure", label: "Change this brain's configuration", mutates: true, requiresHumanReview: false, inputSchema: change({ patch: patchSchema }) },
      { id: "brain.online-learning", label: "Set background learning", mutates: true, requiresHumanReview: false, inputSchema: change({ enabled: bool }) },
      { id: "brain.active-mode", label: "Set Active mode", mutates: true, requiresHumanReview: true, inputSchema: change({ enabled: bool }) },
      { id: "brain.auto-load", label: "Set automatic loading", mutates: true, requiresHumanReview: true, inputSchema: change({ enabled: bool, expectedAutoLoadRevision: { type: "integer", minimum: 0 } }) },
      { id: "brain.agents", label: "Set agent forking policy", mutates: true, requiresHumanReview: true, inputSchema: change({ expectedRevision: hash,
        settings: object({ agentForkEnabled: bool, agentMaxConcurrent: { type: "integer", minimum: 1 }, agentBranchOverrideEnabled: bool }) }) },
      { id: "brain.operation-status", label: "Read queued settings result", mutates: false, requiresHumanReview: false, inputSchema: object({ operationId: identity }) },
      { id: "brain.operation-cancel", label: "Stop a queued settings change", mutates: true, requiresHumanReview: false, inputSchema: object({ operationId: identity }) }
    ];
  }
  private patch(current: BrainConfig, raw: unknown): { patch: Record<string, unknown>; config: BrainConfig } {
    const patch = fields(raw, EDITABLE);
    if (!Object.keys(patch).length) throw new Error("Choose at least one editable brain setting.");
    for (const key of ["name", "description"] as const) if (patch[key] !== undefined && (typeof patch[key] !== "string" || (patch[key] as string).includes("\0") || key === "name" && !(patch[key] as string).trim())) throw new Error(`Invalid ${key}.`);
    for (const key of ["bestWorkEnabled", "retainSourceText"] as const) if (patch[key] !== undefined && typeof patch[key] !== "boolean") throw new Error(`Invalid ${key}.`);
    if (patch.bestWorkExplorationBranches !== undefined && (!Number.isSafeInteger(patch.bestWorkExplorationBranches) || Number(patch.bestWorkExplorationBranches) < 1 || Number(patch.bestWorkExplorationBranches) > 16)) throw new Error("Best Work uses 1–16 extra candidates.");
    if (patch.learningRate !== undefined && (typeof patch.learningRate !== "number" || !Number.isFinite(patch.learningRate) || patch.learningRate <= 0)) throw new Error("Learning rate must be finite and positive.");
    for (const [key, values] of [["traceDetail", ["summary", "standard", "research"]], ["systemRamMode", ["auto", "manual"]],
      ["workingMemoryMode", ["auto", "extended", "manual"]], ["storagePoolMode", ["auto", "manual"]]] as const)
      if (patch[key] !== undefined && !(values as readonly unknown[]).includes(patch[key])) throw new Error(`Invalid ${key}.`);
    for (const key of ["contextWindowTokens", "storagePoolBytes"] as const) if (patch[key] !== undefined && (!Number.isSafeInteger(patch[key]) || Number(patch[key]) < (key === "contextWindowTokens" ? 8 : 0))) throw new Error(`Invalid ${key}.`);
    if (patch.systemRamSharePercent !== undefined && (typeof patch.systemRamSharePercent !== "number" || !Number.isFinite(patch.systemRamSharePercent) || patch.systemRamSharePercent < 30 || patch.systemRamSharePercent > 100)) throw new Error("Manual RAM must use 30–100% of the safe pool.");
    let devices = current.deviceResources;
    let selectedRam: DeviceResourceSettings["allocations"][number] | undefined;
    if (patch.deviceResources !== undefined) {
      const selected = fields(patch.deviceResources, ["version", "allocations", "allowStorageSpill", "autoIncreaseStorage", "regionalExecution"]);
      devices = validateDeviceResourceSettings({ ...(devices ?? DEFAULT_DEVICE_RESOURCE_SETTINGS), ...selected,
        storageDirectories: [...(devices?.storageDirectories ?? [])] });
      if (selected.allocations !== undefined) selectedRam = devices.allocations.find(item => item.deviceId === "ram:system");
    }
    if (selectedRam && (patch.systemRamMode !== undefined && patch.systemRamMode !== selectedRam.mode ||
        patch.systemRamSharePercent !== undefined && selectedRam.mode === "manual" && patch.systemRamSharePercent !== selectedRam.percent))
      throw new Error("The whole-app RAM mode and system RAM device allocation must agree.");
    const ramMode = (patch.systemRamMode ?? selectedRam?.mode ?? current.systemRamMode) as BrainConfig["systemRamMode"];
    const ramPercent = Number(patch.systemRamSharePercent ?? (selectedRam?.mode === "manual" ? selectedRam.percent : current.systemRamSharePercent));
    if (ramMode === "manual" && (!Number.isFinite(ramPercent) || ramPercent < 30 || ramPercent > 100)) throw new Error("Manual system RAM must use 30–100% of the safe pool.");
    if (devices) devices = { ...devices, allocations: devices.allocations.map(item => item.deviceId === "ram:system"
      ? { ...item, mode: ramMode, percent: ramMode === "manual" ? ramPercent : item.percent } : item) };
    const proposed = this.dependencies.repository.prepareConfig({ ...current, ...patch, systemRamMode: ramMode,
      systemRamSharePercent: ramMode === "manual" ? ramPercent : 0, ...(devices ? { deviceResources: devices } : {}) } as BrainConfig);
    if (patch.contextWindowTokens !== undefined && patch.workingMemoryMode !== undefined && patch.workingMemoryMode !== "manual") throw new Error("An exact context choice requires Manual working memory.");
    if (patch.systemRamSharePercent !== undefined && proposed.systemRamMode !== "manual") throw new Error("An exact RAM percentage requires Manual RAM mode.");
    if (proposed.storagePoolMode === "manual" && proposed.storagePoolBytes < 1) throw new Error("Manual storage needs a positive byte budget.");
    return { patch: structuredClone(patch), config: proposed };
  }
  async prepare(brainId: string, operation: string, value: unknown): Promise<unknown> {
    ownedId(brainId);
    if (!this.operations().some(item => item.id === operation)) throw new Error("Unknown brain settings operation.");
    if (operation === "brain.operation-status" || operation === "brain.operation-cancel") {
      const args = fields(value, ["operationId"]), operationId = ownedId(args.operationId);
      await this.dependencies.workspaceControls.resourceStatus(brainId, operationId);
      return { brainId, operation, arguments: { operationId } };
    }
    const brain = await this.dependencies.repository.get(brainId, false), configHash = resourceConfigurationHash(brain.config);
    if (operation === "brain.inspect") { fields(value, []); return { brainId, operation }; }
    const allowed = operation === "brain.configure" ? ["expectedConfigSha256", "patch"] : operation === "brain.agents"
      ? ["expectedConfigSha256", "expectedRevision", "settings"] : operation === "brain.auto-load"
        ? ["expectedConfigSha256", "enabled", "expectedAutoLoadRevision"] : ["expectedConfigSha256", "enabled"];
    const args = fields(value, allowed);
    if (expected(args.expectedConfigSha256) !== configHash) throw new Error("Brain settings changed. Inspect them again.");
    if (operation === "brain.configure") return { brainId, operation, expectedConfigSha256: configHash, patch: this.patch(brain.config, args.patch).patch };
    if (operation === "brain.agents") {
      if (!this.dependencies.agentForks || this.dependencies.agentForks.rootFor(brainId) !== brainId) throw new Error("Change agent policy on its main brain, not an active child.");
      const change = requireAgentForkSettingsUpdate({ expectedRevision: args.expectedRevision, settings: args.settings });
      if (agentForkPolicy(brain.config).revision !== change.expectedRevision) throw new Error("Agent policy changed. Inspect it again.");
      return { brainId, operation, expectedConfigSha256: configHash, ...change };
    }
    if (typeof args.enabled !== "boolean") throw new Error("Choose an explicit enabled value.");
    if (operation === "brain.auto-load") {
      const current = await this.dependencies.service.instanceAutoLoadPreferences(brainId);
      if (!Number.isSafeInteger(args.expectedAutoLoadRevision) || args.expectedAutoLoadRevision !== current.revision) throw new Error("Auto-load changed. Inspect it again.");
      return { brainId, operation, expectedConfigSha256: configHash, enabled: args.enabled, expectedAutoLoadRevision: current.revision };
    }
    return { brainId, operation, expectedConfigSha256: configHash, enabled: args.enabled };
  }
  private async inspect(brainId: string): Promise<unknown> {
    const brain = await this.dependencies.repository.get(brainId, false);
    const settings: Record<string, unknown> = Object.fromEntries(EDITABLE.filter(key => key !== "deviceResources").map(key => [key, brain.config[key]]));
    if (brain.config.deviceResources) {
      const { storageDirectories, ...devices } = brain.config.deviceResources;
      settings.deviceResources = devices; settings.selectedStorageDirectoryCount = storageDirectories.length;
    }
    return { brainId, expectedConfigSha256: resourceConfigurationHash(brain.config), settings,
      onlineLearning: brain.config.onlineLearning, activeMode: brain.config.idleCognition,
      agents: agentForkPolicy(brain.config), autoLoad: await this.dependencies.service.instanceAutoLoadPreferences(brainId),
      immutable: { architectureChoice: brain.config.architectureChoice, runtime: brain.config.runtime, preset: brain.config.preset }, modelLoadedByAction: false };
  }
  private async configure(brain: BrainDocument, patch: Record<string, unknown>, initial: BrainConfig): Promise<BrainConfig | { allowed: false; state: "blocked"; blockers: string[]; warnings: string[]; applied: false; modelLoadedByAction: false }> {
    if (!Object.keys(patch).some(key => RESOURCE_FIELDS.has(key))) return initial;
    const explicitResize = patch.workingMemoryMode !== undefined || patch.contextWindowTokens !== undefined;
    const mode = patch.contextWindowTokens !== undefined ? "manual" : initial.workingMemoryMode;
    const request: WorkingMemoryPlanRequest = { brainId: brain.id, mode: explicitResize ? mode : "manual", requestedItems: String(brain.config.workingMemorySlots),
      ...(!explicitResize || mode === "manual" ? { requestedContextTokens: String(initial.contextWindowTokens) } : {}),
      systemRamMode: initial.systemRamMode, ...(initial.systemRamMode === "manual" ? { systemRamSharePercent: initial.systemRamSharePercent } : {}),
      storagePoolMode: initial.storagePoolMode, ...(initial.storagePoolMode === "manual" ? { storagePoolBytes: String(initial.storagePoolBytes) } : {}),
      ...(initial.deviceResources ? { deviceResources: initial.deviceResources } : {}) };
    const plan = await this.dependencies.service.planWorkingMemory(request, { brainId: brain.id });
    if (!plan.allowed) return { allowed: false, state: "blocked", blockers: plan.blockers, warnings: plan.warnings, applied: false, modelLoadedByAction: false };
    const changedDevices = (fields(patch.deviceResources ?? {}, ["version", "allocations", "allowStorageSpill", "autoIncreaseStorage", "regionalExecution"]).allocations ?? []) as DeviceResourceSettings["allocations"];
    if (changedDevices.some(choice => choice.enabled && !plan.deviceResources?.budgets.some(device => device.deviceId === choice.deviceId)))
      throw new Error("Select only currently identified allocation devices.");
    const config = this.dependencies.repository.prepareConfig({ ...reviewedResourceEnvelope(initial, plan, initial.systemRamMode, initial.systemRamSharePercent),
      workingMemoryMode: mode, extendedWorkingMemory: mode === "extended" });
    if ((!explicitResize || mode === "manual") && config.contextWindowTokens !== initial.contextWindowTokens) throw new Error("The resource plan changed an exact context choice.");
    if (patch.storagePoolBytes !== undefined && initial.storagePoolMode === "manual" && config.storagePoolBytes !== initial.storagePoolBytes) throw new Error("The resource plan changed an exact storage choice.");
    return config;
  }
  async execute(brainId: string, operation: string, args: unknown, _requestId: string, signal: AbortSignal, authority: HostActionOriginAuthority): Promise<unknown> {
    const current = async () => { signal.throwIfAborted(); authority.signal.throwIfAborted(); await authority.assertCurrent(); signal.throwIfAborted(); authority.signal.throwIfAborted(); this.dependencies.service.requireRuntimeAdmissionOpen(); };
    await current();
    const prepared = await this.prepare(brainId, operation, structuredClone(args)) as Record<string, unknown>;
    await current();
    if (operation === "brain.inspect") return this.inspect(brainId);
    if (operation === "brain.operation-status") return this.dependencies.workspaceControls.resourceStatus(brainId, String((prepared.arguments as Record<string, unknown>).operationId));
    if (operation === "brain.operation-cancel") return this.dependencies.workspaceControls.cancelSettingsOperation(brainId, String((prepared.arguments as Record<string, unknown>).operationId));
    const brain = await this.dependencies.repository.get(brainId, false), expectedHash = expected(prepared.expectedConfigSha256);
    if (resourceConfigurationHash(brain.config) !== expectedHash) throw new Error("Brain settings changed before admission.");
    let config = brain.config;
    if (operation === "brain.configure") {
      const change = this.patch(brain.config, prepared.patch), reviewed = await this.configure(brain, change.patch, change.config);
      await current();
      if ("allowed" in reviewed && reviewed.allowed === false) return reviewed;
      config = reviewed as BrainConfig;
    } else if (operation === "brain.online-learning") config = { ...config, onlineLearning: prepared.enabled as boolean };
    else if (operation === "brain.active-mode") config = { ...config, idleCognition: prepared.enabled as boolean };
    else if (operation === "brain.agents") config = { ...config, ...prepared.settings as object };
    const desired = structuredClone(config);
    return this.dependencies.workspaceControls.queueSettingsOperation(brainId, { expectedConfigSha256: expectedHash,
      reviewedConfigSha256: resourceConfigurationHash(desired), settingOperation: operation }, signal, authority, async guard => {
      if (operation === "brain.configure") return this.dependencies.service.updateConfig(brainId, desired, guard);
      if (operation === "brain.online-learning") return this.dependencies.service.setOnlineLearning(brainId, prepared.enabled as boolean, guard);
      if (operation === "brain.active-mode") {
        if (brain.config.idleCognition && prepared.enabled === false) {
          await assertResourceConfiguration((await this.dependencies.repository.get(brainId, false)).config, guard);
          await this.dependencies.cancelOptionalCycle?.(brainId);
        }
        return (await this.dependencies.repository.setActiveMode(brainId, prepared.enabled as boolean, guard)).brain;
      }
      if (operation === "brain.agents") {
        if (this.dependencies.agentForks?.rootFor(brainId) !== brainId) throw new Error("The main agent family owner changed.");
        const saved = await this.dependencies.repository.updateAgentForkSettings(brainId,
          { settings: prepared.settings as ReturnType<typeof agentForkPolicy>["settings"], expectedRevision: String(prepared.expectedRevision) }, guard);
        await this.dependencies.agentForks.check(brainId); return saved;
      }
      return withBrainWrite(this.dependencies.repository, brainId, async () => {
        await assertResourceConfiguration((await this.dependencies.repository.get(brainId, false)).config, guard);
        await this.dependencies.service.setInstanceAutoLoad(brainId, prepared.enabled as boolean, {
          expectedRevision: Number(prepared.expectedAutoLoadRevision), signal: guard.signal, assertCurrent: guard.assertCurrent, applying: guard.applying
        });
        return this.dependencies.repository.get(brainId, false);
      }, guard.signal);
    });
  }
}
