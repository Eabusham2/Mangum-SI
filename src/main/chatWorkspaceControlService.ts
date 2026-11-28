import { createHash, randomUUID } from "node:crypto";
import { mkdir, open, readFile, rename, rm, stat } from "node:fs/promises";
import { join } from "node:path";
import type { BrainRepository } from "./brainRepository";
import type { BrainService } from "./brainService";
import type { BrainConfig, BrainDocument, WorkingMemoryPlanRequest } from "../shared/types";
import type { FullMergeStartRequest } from "../shared/fullMerge";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import type { ChatMergeParent, ChatMergeReceipt, ChatMergeReview, ChatResourceOperation, ChatResourcePatch } from "../shared/chatWorkspaceControls";
import { DEFAULT_DEVICE_RESOURCE_SETTINGS } from "../shared/deviceResources";
import { reviewedResourceEnvelope } from "../shared/resourceEnvelope";
import { assertResourceConfiguration, resourceConfigurationHash } from "./resourceConfigurationGuard";
import type { ResourceConfigurationGuard } from "./resourceConfigurationGuard";
import { withBrainWrite } from "./brainWriteCoordinator";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";
import { validateFullMergeReview } from "./fullMergeHost";

const TTL = 20 * 60_000;
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const HASH = /^[a-f0-9]{64}$/;
type Repository = Pick<BrainRepository, "get" | "list" | "prepareConfig">;
type Service = Pick<BrainService, "planWorkingMemory" | "updateConfig" | "startFullMerge" | "fullMergeStatus">;
interface ResourceReview { id: string; brainId: string; expected: string; config: BrainConfig; expires: number; operationId?: string }
interface MergeDraft { review: ChatMergeReview; authority: HostActionOriginAuthority; requestKey?: string }
export interface ChatWorkspaceControlHooks {
  waitForQuiescent?(brainId: string, signal: AbortSignal): Promise<void>;
  onSettingsApplied?(brainId: string, settingOperation: string, result: unknown): void | Promise<void>;
}
function id(value: unknown, label: string): string {
  if (typeof value !== "string" || !ID.test(value)) throw new Error(`Invalid ${label}.`);
  return value;
}
function keys(value: unknown, allowed: string[]): asserts value is Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).some(key => !allowed.includes(key))) {
    throw new Error("This action accepts only its declared RAM/context or merge fields.");
  }
}
function parentIdentity(brain: BrainDocument): string {
  return createHash("sha256").update(JSON.stringify({ id: brain.id, createdAt: brain.createdAt, originChecksum: brain.originChecksum })).digest("hex");
}
function parent(brain: BrainDocument): ChatMergeParent {
  return { brainId: brain.id, name: brain.name, identitySha256: parentIdentity(brain), configSha256: resourceConfigurationHash(brain.config) };
}
function message(error: unknown): string { return error instanceof Error ? error.message : String(error); }

/** No grants are serialized. Queued effects require their still-live host authority. */
export class ChatWorkspaceControlService {
  private readonly reviews = new Map<string, ResourceReview>();
  private readonly resources = new Map<string, ChatResourceOperation>();
  private readonly resourceRuns = new Map<string, { controller: AbortController; promise: Promise<void> }>();
  private readonly merges = new Map<string, MergeDraft>();
  private readonly mergeReceipts = new Map<string, ChatMergeReceipt>();
  private readonly mergeRuns = new Map<string, Promise<ChatMergeReceipt>>();
  private closed = false;
  constructor(private readonly root: string, private readonly repository: Repository, private readonly service: Service,
    private readonly beforeMerge: (request: FullMergeStartRequest) => Promise<void>, private readonly now = Date.now,
    private readonly hooks: ChatWorkspaceControlHooks = {}) {}

  private async persist(kind: "resources" | "merges", value: ChatResourceOperation | ChatMergeReceipt): Promise<void> {
    const directory = join(this.root, kind); await mkdir(directory, { recursive: true });
    const path = join(directory, `${id(value.id, "operation")}.json`), temporary = `${path}.${randomUUID()}.next`;
    const file = await open(temporary, "wx", 0o600);
    try { await file.writeFile(JSON.stringify(value)); await file.sync(); }
    finally { await file.close(); }
    try { await rename(temporary, path); } finally { await rm(temporary, { force: true }); }
  }
  private async saved<T extends { id: string; brainId: string }>(kind: "resources" | "merges", brainId: string, operationId: string): Promise<T> {
    const path = join(this.root, kind, `${id(operationId, "operation")}.json`);
    if ((await stat(path)).size > 1024 * 1024) throw new Error("The saved control receipt is oversized.");
    const value = JSON.parse(await readFile(path, "utf8")) as T;
    if (value.id !== operationId || value.brainId !== brainId) throw new Error("This control receipt belongs to another instance.");
    return value;
  }
  private prune(): void {
    for (const [key, review] of this.reviews) if (review.expires < this.now() && !review.operationId) this.reviews.delete(key);
    for (const [key, draft] of this.merges) if (Date.parse(draft.review.expiresAt) < this.now() && !draft.requestKey) this.merges.delete(key);
  }
  private guard(signal: AbortSignal, authority: HostActionOriginAuthority): () => Promise<void> {
    return async () => {
      if (this.closed) throw new Error("Workspace controls are shutting down.");
      signal.throwIfAborted(); authority.signal.throwIfAborted(); await authority.assertCurrent();
      signal.throwIfAborted(); authority.signal.throwIfAborted();
    };
  }

  /** Main-only callback join. The durable receipt contains no executable work;
   * restart never replays it. Callers keep mutations inside guarded writers. */
  async queueSettingsOperation(brainId: string, review: { expectedConfigSha256: string; reviewedConfigSha256: string; settingOperation?: string; notifySettingsApplied?: boolean },
    signal: AbortSignal, authority: HostActionOriginAuthority,
    apply: (guard: ResourceConfigurationGuard) => Promise<unknown>, issued?: (id: string) => void,
    existing?: () => string | undefined): Promise<ChatResourceOperation> {
    id(brainId, "instance");
    if (!HASH.test(review.expectedConfigSha256) || !HASH.test(review.reviewedConfigSha256) || !authority || typeof apply !== "function")
      throw new Error("Settings require an exact current configuration and Main-owned adapter.");
    const current = this.guard(signal, authority); await current();
    const alreadyIssued = existing?.(); if (alreadyIssued) return this.resourceStatus(brainId, alreadyIssued);
    if (resourceConfigurationHash((await this.repository.get(brainId, false)).config) !== review.expectedConfigSha256)
      throw new Error("Settings changed; inspect and review them again.");
    await current();
    const previous = existing?.(); if (previous) return this.resourceStatus(brainId, previous);
    const operation: ChatResourceOperation = { format: "omni-chat-resource-operation", id: randomUUID(), brainId,
      state: "queued", expectedConfigSha256: review.expectedConfigSha256, reviewedConfigSha256: review.reviewedConfigSha256,
      ...(review.settingOperation ? { settingOperation: review.settingOperation } : {}),
      modelLoadedByAction: false, updatedAt: new Date(this.now()).toISOString() };
    issued?.(operation.id); this.resources.set(operation.id, operation);
    await this.persist("resources", operation);
    const controller = new AbortController();
    const applyGuard = async () => { controller.signal.throwIfAborted(); await current(); };
    const promise = Promise.resolve().then(async () => {
      try {
        const result = await apply({ expectedConfigSha256: review.expectedConfigSha256, signal: controller.signal,
          assertCurrent: applyGuard, applying: async () => { operation.state = "applying"; operation.updatedAt = new Date(this.now()).toISOString(); await this.persist("resources", operation); } });
        const document = result && typeof result === "object" && !Array.isArray(result) && "config" in result && "id" in result && "readiness" in result && "createdAt" in result
          ? result as BrainDocument : undefined;
        if (document && document.id !== brainId) throw new Error("The settings adapter returned another brain's receipt.");
        if (operation.settingOperation && review.notifySettingsApplied !== false) {
          try { void Promise.resolve(this.hooks.onSettingsApplied?.(brainId, operation.settingOperation, result)).catch(() => undefined); }
          catch { /* UI invalidation cannot change the actual saved effect. */ }
        }
        if (!document && result !== undefined) operation.result = structuredClone(result);
        const saved = document ?? await this.repository.get(brainId, false);
        operation.state = "applied"; operation.appliedConfigSha256 = resourceConfigurationHash(saved.config);
      } catch (error) {
        operation.state = controller.signal.aborted || signal.aborted || authority.signal.aborted ? "cancelled" : "failed";
        operation.error = message(error);
      }
      operation.updatedAt = new Date(this.now()).toISOString();
      await this.persist("resources", operation);
    }).catch(error => { operation.error = `Receipt persistence needs attention: ${message(error)}`; })
      .finally(() => this.resourceRuns.delete(operation.id));
    this.resourceRuns.set(operation.id, { controller, promise });
    return structuredClone(operation);
  }

  /** Quiesce the originating turn without retaining its writer around an API
   * that takes its own locks. New work remains subject to that API's guards. */
  async queueDeferredSettingsOperation(brainId: string, review: { expectedConfigSha256: string; settingOperation: string; notifySettingsApplied?: boolean },
    signal: AbortSignal, authority: HostActionOriginAuthority,
    apply: (guard: ResourceConfigurationGuard) => Promise<unknown>): Promise<ChatResourceOperation> {
    return this.queueSettingsOperation(brainId, { ...review, reviewedConfigSha256: review.expectedConfigSha256 }, signal, authority, async guard => {
      await this.hooks.waitForQuiescent?.(brainId, guard.signal);
      await withBrainWrite(this.repository as BrainRepository, brainId, async () => {
        await assertResourceConfiguration((await this.repository.get(brainId, false)).config, guard);
      }, guard.signal);
      await guard.assertCurrent(); guard.signal.throwIfAborted();
      return apply(guard);
    });
  }

  async cancelSettingsOperation(brainId: string, operationId: string): Promise<ChatResourceOperation> {
    const receipt = await this.resourceStatus(brainId, operationId);
    const run = this.resourceRuns.get(receipt.id);
    if (run) {
      const live = this.resources.get(receipt.id); if (live) live.cancellationRequested = true;
      run.controller.abort(new Error("Queued settings change stopped by user."));
    }
    return this.resourceStatus(brainId, operationId);
  }

  async execute(toolId: string, brainId: string, action: string, args: Record<string, unknown>,
    signal: AbortSignal, authority: HostActionOriginAuthority): Promise<unknown> {
    id(brainId, "instance");
    args = structuredClone(args);
    if (!authority) throw new Error("Workspace changes require current host authority.");
    const current = this.guard(signal, authority); await current(); this.prune();
    if (toolId === "studio.resources") return this.resourceAction(brainId, action, args, signal, authority, current);
    if (toolId !== "studio.merge") throw new Error("This is not a RAM/context or whole-merge capability.");
    if (action === "parents") {
      keys(args, []);
      const entries = await Promise.all((await this.repository.list()).map(async summary => parent(await this.repository.get(summary.id, false))));
      await current(); return { parents: entries, contentsIncluded: false };
    }
    if (action === "status") { keys(args, ["reviewId"]); return this.mergeStatus(brainId, id(args.reviewId, "merge review")); }
    if (action !== "prepare") throw new Error("Merging supports parents, prepare and status; confirmation is a human UI action.");
    keys(args, ["parents", "name"]);
    if (!Array.isArray(args.parents) || args.parents.length < 2 || typeof args.name !== "string" || !args.name.trim() || args.name.trim().length > 120) {
      throw new Error("Choose at least two inspected parents and a destination name.");
    }
    const selected: ChatMergeParent[] = [];
    const documents: BrainDocument[] = [];
    for (const value of args.parents) {
      keys(value, ["brainId", "identitySha256", "configSha256"]);
      const brain = await this.repository.get(id(value.brainId, "merge parent"), false);
      const identity = parent(brain);
      if (selected.some(item => item.brainId === brain.id) || value.identitySha256 !== identity.identitySha256 || value.configSha256 !== identity.configSha256) {
        throw new Error("The selected merge parent changed or was duplicated. Inspect the parents again.");
      }
      if (brain.readiness.state !== "ready") throw new Error("Finish the selected parent's initial learning before preparing a merge.");
      selected.push(identity); documents.push(brain);
    }
    await current();
    const { nativeArchitecture, deviceResources: _localDrives, ...base } = documents[0]!.config;
    const review: ChatMergeReview = { format: "omni-chat-merge-review", id: randomUUID(), operationId: randomUUID(), brainId,
      parents: selected, summaries: (await this.repository.list()).filter(summary => selected.some(item => item.brainId === summary.id)),
      config: this.repository.prepareConfig({ ...base, name: args.name.trim(), idleCognition: false }),
      hardwareTier: nativeArchitecture?.hardwareTier ?? "personal", expiresAt: new Date(this.now() + TTL).toISOString() };
    await current();
    const receipt: ChatMergeReceipt = { format: "omni-chat-merge-request", id: review.id, operationId: review.operationId,
      brainId, state: "awaiting-human-confirmation", parentIds: selected.map(value => value.brainId),
      parentsPreserved: true, updatedAt: new Date(this.now()).toISOString() };
    await this.persist("merges", receipt); await current();
    this.merges.set(review.id, { review, authority }); this.mergeReceipts.set(review.id, receipt);
    return structuredClone(receipt);
  }

  private async resourceAction(brainId: string, action: string, args: Record<string, unknown>, signal: AbortSignal,
    authority: HostActionOriginAuthority, current: () => Promise<void>): Promise<unknown> {
    if (action === "status" || action === "cancel") {
      keys(args, ["operationId"]); const operationId = id(args.operationId, "resource operation");
      const receipt = await this.resourceStatus(brainId, operationId); await current();
      if (action === "cancel" && this.resourceRuns.has(receipt.id)) {
        const live = this.resources.get(receipt.id); if (live) live.cancellationRequested = true;
        this.resourceRuns.get(receipt.id)!.controller.abort(new Error("Queued resource change stopped by user."));
      }
      return this.resourceStatus(brainId, operationId);
    }
    const brain = await this.repository.get(brainId, false);
    if (action === "inspect") {
      keys(args, []); await current();
      return { brainId, expectedConfigSha256: resourceConfigurationHash(brain.config),
        settings: { systemRamMode: brain.config.systemRamMode, systemRamSharePercent: brain.config.systemRamSharePercent,
          workingMemoryMode: brain.config.workingMemoryMode, contextWindowTokens: brain.config.contextWindowTokens,
          ramAllocations: brain.config.deviceResources?.allocations ?? [] }, modelLoadedByAction: false };
    }
    if (action === "apply") {
      keys(args, ["reviewId", "expectedConfigSha256"]);
      const review = this.reviews.get(id(args.reviewId, "resource review"));
      if (!review || review.brainId !== brainId || review.expires < this.now() || review.expected !== args.expectedConfigSha256) throw new Error("This RAM/context review expired or belongs to different settings.");
      if (review.operationId) return this.resourceStatus(brainId, review.operationId);
      if (resourceConfigurationHash(brain.config) !== review.expected) throw new Error("Settings changed; inspect and review them again.");
      await current();
      if (review.operationId) return this.resourceStatus(brainId, review.operationId);
      return this.queueSettingsOperation(brainId, { expectedConfigSha256: review.expected, reviewedConfigSha256: resourceConfigurationHash(review.config) },
        signal, authority, guard => this.service.updateConfig(brainId, structuredClone(review.config), guard),
        operationId => { review.operationId = operationId; }, () => review.operationId);
    }
    if (action !== "review") throw new Error("Unknown RAM/context action.");
    keys(args, ["expectedConfigSha256", "patch"]);
    if (typeof args.expectedConfigSha256 !== "string" || !HASH.test(args.expectedConfigSha256) || resourceConfigurationHash(brain.config) !== args.expectedConfigSha256) throw new Error("Inspect the current settings before reviewing a change.");
    keys(args.patch, ["systemRamMode", "systemRamSharePercent", "workingMemoryMode", "contextWindowTokens", "ramAllocations"]);
    const patch = args.patch as ChatResourcePatch;
    if (!Object.keys(patch).length) throw new Error("Choose a RAM or context change.");
    if (patch.systemRamMode !== undefined && !["auto", "manual"].includes(patch.systemRamMode) ||
        patch.workingMemoryMode !== undefined && !["auto", "extended", "manual"].includes(patch.workingMemoryMode) ||
        patch.systemRamSharePercent !== undefined && (!Number.isFinite(patch.systemRamSharePercent) || patch.systemRamSharePercent < 30 || patch.systemRamSharePercent > 100) ||
        patch.contextWindowTokens !== undefined && (!Number.isSafeInteger(patch.contextWindowTokens) || patch.contextWindowTokens < 8)) throw new Error("Invalid RAM/context choice.");
    if (patch.contextWindowTokens !== undefined && patch.workingMemoryMode && patch.workingMemoryMode !== "manual") throw new Error("An exact context count requires Manual mode, not an automatic resize.");
    const mode = patch.contextWindowTokens !== undefined ? "manual" : patch.workingMemoryMode ?? brain.config.workingMemoryMode;
    if (patch.ramAllocations !== undefined && !Array.isArray(patch.ramAllocations)) throw new Error("RAM allocations must be an array.");
    const ramChoice = patch.ramAllocations?.find(value => value?.deviceId === "ram:system");
    if (ramChoice && (patch.systemRamMode !== undefined && patch.systemRamMode !== ramChoice.mode ||
        patch.systemRamSharePercent !== undefined && ramChoice.mode === "manual" && patch.systemRamSharePercent !== ramChoice.percent)) {
      throw new Error("The whole-app RAM choice and system RAM allocation disagree; review one consistent ceiling.");
    }
    const ramMode = patch.systemRamMode ?? ramChoice?.mode ?? brain.config.systemRamMode;
    const ramPercent = patch.systemRamSharePercent ?? (ramChoice?.mode === "manual" ? ramChoice.percent : brain.config.systemRamSharePercent);
    if (patch.systemRamSharePercent !== undefined && ramMode !== "manual") throw new Error("An exact RAM percentage requires Manual RAM mode.");
    if (ramMode === "manual" && (ramPercent < 30 || ramPercent > 100)) throw new Error("Choose a manual RAM percentage from 30 to 100.");
    let devices = brain.config.deviceResources;
    if (patch.ramAllocations) {
      devices = validateDeviceResourceSettings({ ...(devices ?? DEFAULT_DEVICE_RESOURCE_SETTINGS), allocations: [
        ...(devices?.allocations ?? []).filter(value => !patch.ramAllocations!.some(change => change.deviceId === value.deviceId)),
        ...patch.ramAllocations
      ] });
    }
    if (devices) devices = { ...devices, allocations: devices.allocations.map(value => value.deviceId === "ram:system"
      ? { ...value, mode: ramMode, percent: ramMode === "manual" ? ramPercent : value.percent } : value) };
    const explicitResize = patch.workingMemoryMode !== undefined || patch.contextWindowTokens !== undefined;
    const request: WorkingMemoryPlanRequest = { brainId, mode: explicitResize ? mode : "manual",
      requestedItems: String(brain.config.workingMemorySlots),
      ...(!explicitResize || mode === "manual" ? { requestedContextTokens: String(patch.contextWindowTokens ?? brain.config.contextWindowTokens) } : {}),
      systemRamMode: ramMode, ...(ramMode === "manual" ? { systemRamSharePercent: ramPercent } : {}),
      storagePoolMode: brain.config.storagePoolMode, storagePoolBytes: String(brain.config.storagePoolBytes),
      ...(devices ? { deviceResources: devices } : {}) };
    const plan = await this.service.planWorkingMemory(request, { brainId }); await current();
    if (patch.ramAllocations?.some(value => !plan.deviceResources?.budgets.some(budget => budget.deviceId === value.deviceId && budget.kind !== "storage"))) {
      throw new Error("Chat RAM allocation may select only currently identified RAM/GPU/NPU devices, not storage or unknown devices.");
    }
    if (!plan.allowed) return { brainId, allowed: false, blockers: plan.blockers, warnings: plan.warnings, applied: false };
    const config = this.repository.prepareConfig({ ...reviewedResourceEnvelope({ ...brain.config, ...(devices ? { deviceResources: devices } : {}) },
      plan, ramMode, ramPercent), workingMemoryMode: mode, extendedWorkingMemory: mode === "extended" });
    if ((!explicitResize || mode === "manual") && config.contextWindowTokens !== (patch.contextWindowTokens ?? brain.config.contextWindowTokens)) {
      throw new Error("The resource review changed an exact context request; no change was queued.");
    }
    const review: ResourceReview = { id: randomUUID(), brainId, expected: args.expectedConfigSha256, config, expires: this.now() + TTL };
    this.reviews.set(review.id, review);
    return { brainId, reviewId: review.id, expectedConfigSha256: review.expected, reviewedConfigSha256: resourceConfigurationHash(config),
      allowed: true, before: { systemRamMode: brain.config.systemRamMode, systemRamSharePercent: brain.config.systemRamSharePercent, contextWindowTokens: brain.config.contextWindowTokens },
      after: { systemRamMode: config.systemRamMode, systemRamSharePercent: config.systemRamSharePercent, contextWindowTokens: config.contextWindowTokens,
        ramAllocations: config.deviceResources?.allocations ?? [] }, warnings: plan.warnings,
      expiresAt: new Date(review.expires).toISOString(), applied: false, modelLoadedByAction: false };
  }

  async resourceStatus(brainId: string, operationId: string): Promise<ChatResourceOperation> {
    const live = this.resources.get(operationId), receipt = live ?? await this.saved<ChatResourceOperation>("resources", brainId, operationId);
    if (receipt.brainId !== brainId || receipt.format !== "omni-chat-resource-operation") throw new Error("Resource receipt owner is invalid.");
    if (!live && ["queued", "applying"].includes(receipt.state)) return { ...receipt, state: "interrupted",
      error: "The app restarted before a final receipt. Inspect current settings; this action is not replayed automatically." };
    return structuredClone(receipt);
  }
  /** Main-only: clients holding their original request authority can wait for
   * this exact writer and its final receipt instead of reporting queued as saved. */
  async settleSettingsOperation(brainId: string, operationId: string): Promise<ChatResourceOperation> {
    const existing = await this.resourceStatus(brainId, operationId);
    await this.resourceRuns.get(existing.id)?.promise;
    return this.resourceStatus(brainId, existing.id);
  }
  async mergeReview(brainId: string, reviewId: string): Promise<ChatMergeReview> {
    this.prune(); const draft = this.merges.get(id(reviewId, "merge review"));
    if (!draft || draft.review.brainId !== brainId || draft.requestKey) throw new Error("This merge review is unavailable or already submitted; inspect its status or prepare a new review.");
    return structuredClone(draft.review);
  }
  async confirmMerge(brainId: string, reviewId: string, request: FullMergeStartRequest): Promise<ChatMergeReceipt> {
    request = structuredClone(request);
    const draft = this.merges.get(id(reviewId, "merge review"));
    if (!draft || draft.review.brainId !== brainId || Date.parse(draft.review.expiresAt) < this.now()) throw new Error("This merge review expired; prepare the exact parents again.");
    if (request.operationId !== draft.review.operationId || JSON.stringify(request.parentIds) !== JSON.stringify(draft.review.parents.map(value => value.brainId))) throw new Error("The confirmed merge parents or operation do not match the chat proposal.");
    validateFullMergeReview(request);
    const key = JSON.stringify(request);
    if (draft.requestKey && draft.requestKey !== key) throw new Error("This merge was already submitted with different settings.");
    const existing = this.mergeRuns.get(reviewId); if (existing) return existing;
    if (draft.requestKey) return this.mergeStatus(brainId, reviewId);
    await this.guard(new AbortController().signal, draft.authority)();
    for (const expected of draft.review.parents) {
      const actual = parent(await this.repository.get(expected.brainId, false));
      if (actual.identitySha256 !== expected.identitySha256 || actual.configSha256 !== expected.configSha256) throw new Error("A merge parent changed identity or settings after preparation; inspect and prepare it again.");
    }
    await this.beforeMerge(request);
    await this.guard(new AbortController().signal, draft.authority)();
    if (draft.requestKey) {
      if (draft.requestKey !== key) throw new Error("This merge was already submitted with different settings.");
      return this.mergeRuns.get(reviewId) ?? this.mergeStatus(brainId, reviewId);
    }
    draft.requestKey = key;
    const receipt = this.mergeReceipts.get(reviewId)!; receipt.state = "starting"; receipt.updatedAt = new Date(this.now()).toISOString();
    const run = (async () => {
      await this.persist("merges", receipt);
      try {
        const progress = await this.service.startFullMerge(structuredClone(request), async () => {
          // Invoked again under the existing all-parent writer/freeze boundary,
          // before any parent snapshot is sealed or a destination is assembled.
          await this.guard(new AbortController().signal, draft.authority)();
          for (const expected of draft.review.parents) {
            const actual = parent(await this.repository.get(expected.brainId, false));
            if (actual.identitySha256 !== expected.identitySha256 || actual.configSha256 !== expected.configSha256) throw new Error("A reviewed merge parent changed before its frozen boundary.");
          }
        });
        receipt.progress = progress; receipt.state = progress.state;
      }
      catch (error) {
        const progress = await this.service.fullMergeStatus(request.operationId).catch(() => undefined);
        receipt.state = progress?.state ?? "failed"; receipt.progress = progress; receipt.error = message(error);
      }
      receipt.updatedAt = new Date(this.now()).toISOString(); await this.persist("merges", receipt);
      return structuredClone(receipt);
    })().finally(() => this.mergeRuns.delete(reviewId));
    this.mergeRuns.set(reviewId, run); return run;
  }
  async mergeStatus(brainId: string, reviewId: string): Promise<ChatMergeReceipt> {
    const receipt = this.mergeReceipts.get(reviewId) ?? await this.saved<ChatMergeReceipt>("merges", brainId, reviewId);
    if (receipt.brainId !== brainId || receipt.format !== "omni-chat-merge-request") throw new Error("Merge receipt owner is invalid.");
    const progress = await this.service.fullMergeStatus(receipt.operationId).catch(() => undefined);
    if (progress) return { ...structuredClone(receipt), state: progress.state, progress };
    if (receipt.state === "awaiting-human-confirmation" && !this.merges.has(reviewId)) return { ...receipt, state: "expired",
      error: "The previous review is no longer live. Prepare it again; no merge was started by that review." };
    return structuredClone(receipt);
  }
  async close(): Promise<void> {
    this.closed = true;
    for (const value of this.resourceRuns.values()) value.controller.abort(new Error("App shutdown cancelled the queued settings change."));
    await Promise.allSettled([...this.resourceRuns.values()].map(value => value.promise));
    // Full-merge shutdown remains owned by its existing coordinator/checkpoint path.
  }
  resumeAdmissions(): void { this.closed = false; }
}
