import { EngineSupervisor, MINI_CONNECTED_REBIND_METHOD, type EngineActivityTransition, type EngineRequestContext, type EngineRequestPriority,
  type EngineSupervisorOptions, type EngineWorkerRole, type TrustedBackendRequestProvider, type IdleOutputReceiveAdmission, type ChatOutputReceiveAdmission } from "./engineSupervisor";
import type { EngineHealth } from "../shared/types";
import type { UnlearningSourceAdmission } from "./unlearningSourceAdmission";
import type { NativeImaginationReceiveAdmission } from "./nativeImaginationReceive";
import type { AcceleratorSdkBackend } from "./acceleratorSdkProvisioner";

const validBrainId = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value);
const ownerlessMetadataMethods = new Set(["health", "hardware_topology", "hardware_projection_profile"]);
const coldInspectionMethods = new Set(["query_whole_brain", "query_substrate", "query_cortex", "query_concept_id_view", "sparse_substrate_inspect",
  "sparse_substrate_export", "sparse_substrate_validate_bundle", "sparse_substrate_prepare", "sparse_substrate_prepare_rollback", "sparse_substrate_head",
  "chat_receipt", "cancel"]);
const terminal = new Set(["complete", "failed", "cancelled"]);
type OwnedWorkerRole = Exclude<EngineWorkerRole, "inspection">;

/** Separate serial supervisors, never a shared mutable model or current-brain pointer. */
export class EngineSupervisorPool extends EngineSupervisor {
  private readonly brainSupervisors = new Map<string, EngineSupervisor>();
  private readonly miniRebindOwners = new Set<string>();
  private readonly requestOwners = new Map<string, { brainId: string; token?: object }>();
  private readonly heldBrains = new Set<string>();
  private readonly acceleratorSdkSelections = new Map<string, AcceleratorSdkBackend | undefined>();
  private poolBackendRequestProvider?: TrustedBackendRequestProvider;
  private poolIdleOutputReceiveAdmission?: IdleOutputReceiveAdmission;
  private poolChatOutputReceiveAdmission?: ChatOutputReceiveAdmission;
  private poolNativeImaginationReceiveAdmission?: NativeImaginationReceiveAdmission;
  private poolStopping = false;
  private readonly createOwned: (brainId: string, role: OwnedWorkerRole) => EngineSupervisor;
  constructor(options: EngineSupervisorOptions, dependencies: { createSupervisor?: (brainId: string, options: EngineSupervisorOptions, role: OwnedWorkerRole) => EngineSupervisor } = {}) {
    super({ ...options, memoryOwnerMode: "app-family" });
    this.createOwned = (brainId, role) => (dependencies.createSupervisor ?? ((_id, settings, selected) => new EngineSupervisor(settings, selected)))(brainId,
      { ...options,
        ...(this.acceleratorSdkSelections.has(brainId) ? { acceleratorSdkBackend: this.acceleratorSdkSelections.get(brainId) } : {}),
        memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: brainId }, role);
    // Stream observers are independent live owners and always remove listeners.
    this.setMaxListeners(0);
  }
  override get independentBrainWorkers(): boolean { return true; }
  override ownedBrainIds(): readonly string[] { return [...this.brainSupervisors.keys()]; }
  override prepareBrainOwner(brainId: string): void {
    if (this.miniRebindOwners.has(brainId)) throw new Error("Connected Mini stage-only ownership must retire before neural work.");
    this.supervisor(brainId);
  }
  override prepareMiniConnectedRebindOwner(brainId: string): void {
    const id = this.owner(brainId);
    if (this.brainSupervisors.has(id)) throw new Error("Connected Mini stage-only rebind needs its own fresh Worker owner.");
    this.supervisor(id, "mini-rebind-stage");
  }
  override configureUnloadedAcceleratorSdk(brainId: string, backend?: AcceleratorSdkBackend): void {
    const id = this.owner(brainId);
    if (this.poolStopping) throw new Error("Studio is closing; accelerator runtime selection is unavailable.");
    this.brainSupervisors.get(id)?.configureUnloadedAcceleratorSdk(id, backend);
    this.acceleratorSdkSelections.set(id, backend);
  }
  override setTrustedBackendRequestProvider(provider?: TrustedBackendRequestProvider): void {
    super.setTrustedBackendRequestProvider(provider);
    this.poolBackendRequestProvider = provider;
    for (const engine of this.brainSupervisors.values()) engine.setTrustedBackendRequestProvider(provider);
  }
  override setIdleOutputReceiveAdmission(provider?: IdleOutputReceiveAdmission): void {
    super.setIdleOutputReceiveAdmission(provider); this.poolIdleOutputReceiveAdmission = provider;
    for (const engine of this.brainSupervisors.values()) engine.setIdleOutputReceiveAdmission(provider);
  }
  override setChatOutputReceiveAdmission(provider?: ChatOutputReceiveAdmission): void {
    super.setChatOutputReceiveAdmission(provider); this.poolChatOutputReceiveAdmission = provider;
    for (const engine of this.brainSupervisors.values()) engine.setChatOutputReceiveAdmission(provider);
  }
  override setNativeImaginationReceiveAdmission(provider?: NativeImaginationReceiveAdmission): void {
    super.setNativeImaginationReceiveAdmission(provider); this.poolNativeImaginationReceiveAdmission = provider;
    for (const engine of this.brainSupervisors.values()) engine.setNativeImaginationReceiveAdmission(provider);
  }
  private owner(value: unknown): string {
    if (!validBrainId(value)) throw new Error("An independent neural operation requires its exact saved brain ID.");
    return value;
  }
  private requestOwner(params: Record<string, unknown>, context?: { brainId?: string }): string | undefined {
    if (params.brainId !== undefined && !validBrainId(params.brainId)) throw new Error("The neural request brain ID is invalid.");
    if (context?.brainId !== undefined && !validBrainId(context.brainId)) throw new Error("The main request owner is invalid.");
    if (params.brainId !== undefined && context?.brainId !== undefined && params.brainId !== context.brainId)
      throw new Error("The neural request and main reservation belong to different brains.");
    return context?.brainId ?? (params.brainId as string | undefined);
  }
  private supervisor(brainId: string, role: OwnedWorkerRole = "neural"): EngineSupervisor {
    const id = this.owner(brainId);
    if (this.poolStopping) throw new Error("Studio is closing; no new brain worker is admitted.");
    let engine = this.brainSupervisors.get(id);
    if (engine) return engine;
    engine = this.createOwned(id, role);
    if (engine === this || [...this.brainSupervisors.values()].includes(engine)) throw new Error("Each brain needs a distinct supervisor.");
    this.brainSupervisors.set(id, engine);
    if (role === "mini-rebind-stage") this.miniRebindOwners.add(id);
    engine.setTrustedBackendRequestProvider(this.poolBackendRequestProvider);
    engine.setIdleOutputReceiveAdmission(this.poolIdleOutputReceiveAdmission);
    engine.setChatOutputReceiveAdmission(this.poolChatOutputReceiveAdmission);
    engine.setNativeImaginationReceiveAdmission(this.poolNativeImaginationReceiveAdmission);
    if (this.heldBrains.has(id)) engine.holdInstanceDispatch(id);
    engine.on("event", event => {
      if (this.brainSupervisors.get(id) !== engine) return;
      if (event?.brainId !== undefined && event.brainId !== id) {
        this.emit("diagnostic", `Refused a foreign event from brain worker ${id}.`); return;
      }
      this.emit("event", { ...event, brainId: id });
    });
    engine.on("activity", (event: EngineActivityTransition) => {
      if (this.brainSupervisors.get(id) !== engine) return;
      if (event.brainId !== undefined && event.brainId !== id) { this.emit("diagnostic", `Refused foreign activity from ${id}.`); return; }
      const prior = this.requestOwners.get(event.requestId);
      if (prior && prior.brainId !== id) { this.emit("diagnostic", "Refused a colliding cross-brain activity ID."); return; }
      if (terminal.has(event.state) && !prior?.token) this.requestOwners.delete(event.requestId);
      else if (!terminal.has(event.state) && !prior) this.requestOwners.set(event.requestId, { brainId: id });
      this.emit("activity", { ...event, brainId: id });
    });
    for (const eventName of ["worker-started", "worker-closed"] as const)
      engine.on(eventName, event => { if (this.brainSupervisors.get(id) === engine) this.emit(eventName, { ...event, brainId: id }); });
    engine.on("diagnostic", message => this.emit("diagnostic", `[${id}] ${String(message)}`));
    engine.on("accelerator-sdk-progress", progress => {
      if (this.brainSupervisors.get(id) === engine) this.emit("accelerator-sdk-progress", { ...progress, brainId: id });
    });
    engine.on("exit", message => this.emit("exit", { brainId: id, detail: String(message) }));
    return engine;
  }
  private existing(brainId: string): EngineSupervisor {
    const id = this.owner(brainId), engine = this.brainSupervisors.get(id);
    if (!engine) throw new Error("Load this brain before operating its resident runtime; no replacement worker was started.");
    return engine;
  }
  private async tracked<T>(brainId: string, requestId: string | undefined, operation: () => Promise<T>): Promise<T> {
    const token = {};
    if (requestId) {
      if (this.requestOwners.has(requestId)) throw new Error("This exact runtime request ID is already active.");
      this.requestOwners.set(requestId, { brainId, token });
    }
    try { return await operation(); }
    finally { if (requestId && this.requestOwners.get(requestId)?.token === token) this.requestOwners.delete(requestId); }
  }
  override request<T>(method: string, params: Record<string, unknown> = {}, timeoutMs = 120_000, signal?: AbortSignal,
    priority: EngineRequestPriority = "foreground", context?: EngineRequestContext): Promise<T> {
    const brainId = this.requestOwner(params, context);
    if (!brainId) {
      if (!ownerlessMetadataMethods.has(method)) return Promise.reject(new Error(`Neural method ${method} requires an exact brain owner.`));
      return super.request<T>(method, params, timeoutMs, signal, priority, context);
    }
    const miniStage = this.miniRebindOwners.has(brainId);
    if ((miniStage && ![MINI_CONNECTED_REBIND_METHOD, "health", "shutdown"].includes(method)) ||
        (!miniStage && method === MINI_CONNECTED_REBIND_METHOD)) {
      return Promise.reject(new Error("Connected Mini rebind requires its dedicated stage-only Worker owner."));
    }
    const coldMiniSuspension = method === "suspend_instance" && typeof params.expectedMiniSelectedRootSha256 === "string" &&
      /^[a-f0-9]{64}$/.test(params.expectedMiniSelectedRootSha256);
    if ((coldInspectionMethods.has(method) || coldMiniSuspension) && !this.brainSupervisors.get(brainId)?.pid)
      return super.request<T>(method, params, timeoutMs, signal, priority, context);
    const engine = this.supervisor(brainId);
    return this.tracked(brainId, context?.requestId, () => engine.request<T>(method, params, timeoutMs, signal, priority, context));
  }
  override holdInstanceDispatch(brainId: string): void { const id = this.owner(brainId); this.heldBrains.add(id); this.brainSupervisors.get(id)?.holdInstanceDispatch(id); }
  override releaseInstanceDispatch(brainId: string): void { const id = this.owner(brainId); this.heldBrains.delete(id); this.brainSupervisors.get(id)?.releaseInstanceDispatch(id); }
  override pidForBrain(brainId: string): number | undefined { return this.brainSupervisors.get(this.owner(brainId))?.pid; }
  override ownedManagedProcessIds(brainId: string): readonly number[] { return this.brainSupervisors.get(this.owner(brainId))?.managedProcessIds ?? []; }
  override get managedProcessIds(): readonly number[] {
    return [...new Set([...super.managedProcessIds, ...[...this.brainSupervisors.values()].flatMap(engine => [...engine.managedProcessIds])])];
  }
  override healthForBrain(brainId: string): Promise<EngineHealth> {
    const engine = this.brainSupervisors.get(this.owner(brainId));
    return engine?.pid ? engine.health() : Promise.resolve({ ready: false, worker: "unavailable", protocolVersion: 1, detail: "Load this brain to start its own neural runtime." });
  }
  override async claimForeground(brainId?: string): Promise<void> {
    if (brainId === undefined) return super.claimForeground();
    await this.brainSupervisors.get(this.owner(brainId))?.claimForeground(brainId);
  }
  override async cancelRequest(requestId: string) {
    const owner = this.requestOwners.get(requestId);
    return owner ? this.existing(owner.brainId).cancelRequest(requestId) : super.cancelRequest(requestId);
  }
  override cancelBackgroundRequest(brainId: string, method: string): boolean { return this.brainSupervisors.get(this.owner(brainId))?.cancelBackgroundRequest(brainId, method) ?? false; }
  override withHostCompute<T>(context: Pick<EngineRequestContext, "requestId" | "brainId" | "jobId" | "label">,
    signal: AbortSignal, operation: (signal: AbortSignal) => Promise<T>): Promise<T> {
    const id = this.owner(context.brainId), engine = this.supervisor(id);
    return this.tracked(id, context.requestId, () => engine.withHostCompute(context, signal, operation));
  }
  override routerActivity(...args: Parameters<EngineSupervisor["routerActivity"]>) { return this.existing(args[0]).routerActivity(...args); }
  override sampleNativeMcp(...args: Parameters<EngineSupervisor["sampleNativeMcp"]>) { return this.existing(args[0].brainId).sampleNativeMcp(...args); }
  override appObservationFrontier(...args: Parameters<EngineSupervisor["appObservationFrontier"]>) { return this.existing(args[0]).appObservationFrontier(...args); }
  override applySparseSubstrate(...args: Parameters<EngineSupervisor["applySparseSubstrate"]>) { return this.existing(this.owner(args[0].brainId)).applySparseSubstrate(...args); }
  override admitAppObservation(...args: Parameters<EngineSupervisor["admitAppObservation"]>) { return this.existing(args[0].brainId).admitAppObservation(...args); }
  override admitExactMemoryContext(...args: Parameters<EngineSupervisor["admitExactMemoryContext"]>) {
    return this.existing(args[0].brainId).admitExactMemoryContext(...args);
  }
  override cancelInlineGeneration(...args: Parameters<EngineSupervisor["cancelInlineGeneration"]>) { return this.existing(args[0]).cancelInlineGeneration(...args); }
  override steerChat(...args: Parameters<EngineSupervisor["steerChat"]>) { return this.existing(args[0]).steerChat(...args); }
  override steerBestWork(...args: Parameters<EngineSupervisor["steerBestWork"]>) {
    return this.brainSupervisors.get(this.owner(args[0].brainId))?.steerBestWork(...args) ?? Promise.resolve(false);
  }
  override steerAgentBestWork(...args: Parameters<EngineSupervisor["steerAgentBestWork"]>) {
    return this.brainSupervisors.get(this.owner(args[0]))?.steerAgentBestWork(...args) ?? Promise.resolve(false);
  }
  override requestChatSelfWait(...args: Parameters<EngineSupervisor["requestChatSelfWait"]>) { return this.existing(args[0]).requestChatSelfWait(...args); }
  override steerIdleSpeech(...args: Parameters<EngineSupervisor["steerIdleSpeech"]>) { return this.existing(args[0].brainId).steerIdleSpeech(...args); }
  override handoffSavedIdleSpeech(...args: Parameters<EngineSupervisor["handoffSavedIdleSpeech"]>) { return this.existing(args[0].brainId).handoffSavedIdleSpeech(...args); }
  override idleSpeechHandoffStatus(...args: Parameters<EngineSupervisor["idleSpeechHandoffStatus"]>) { return this.existing(args[0].brainId).idleSpeechHandoffStatus(...args); }
  override requestIdleSpeechPresentation(...args: Parameters<EngineSupervisor["requestIdleSpeechPresentation"]>) { return this.existing(args[0]).requestIdleSpeechPresentation(...args); }
  override requestSavedIdleSpeechPresentation(...args: Parameters<EngineSupervisor["requestSavedIdleSpeechPresentation"]>) { return this.existing(args[0]).requestSavedIdleSpeechPresentation(...args); }
  override endIdleOutputReceive(...args: Parameters<EngineSupervisor["endIdleOutputReceive"]>) { return this.existing(args[0].brainId).endIdleOutputReceive(...args); }
  override retireFailedIdleOutputReceive(...args: Parameters<EngineSupervisor["retireFailedIdleOutputReceive"]>) { return this.existing(args[0].brainId).retireFailedIdleOutputReceive(...args); }
  override requestIdleOutputDelivery(...args: Parameters<EngineSupervisor["requestIdleOutputDelivery"]>) { return this.existing(args[0].brainId).requestIdleOutputDelivery(...args); }
  override acknowledgeIdleOutputDelivery(...args: Parameters<EngineSupervisor["acknowledgeIdleOutputDelivery"]>) { return this.existing(args[0].brainId).acknowledgeIdleOutputDelivery(...args); }
  override chatOutputReceiveSource(...args: Parameters<EngineSupervisor["chatOutputReceiveSource"]>) { return this.existing(args[0]).chatOutputReceiveSource(...args); }
  override endChatOutputReceive(...args: Parameters<EngineSupervisor["endChatOutputReceive"]>) { return this.existing(args[0].brainId).endChatOutputReceive(...args); }
  override retireFailedChatOutputReceive(...args: Parameters<EngineSupervisor["retireFailedChatOutputReceive"]>) { return this.existing(args[0].brainId).retireFailedChatOutputReceive(...args); }
  override requestChatOutputDelivery(...args: Parameters<EngineSupervisor["requestChatOutputDelivery"]>) { return this.existing(args[0].brainId).requestChatOutputDelivery(...args); }
  override requestChatOutputResume(...args: Parameters<EngineSupervisor["requestChatOutputResume"]>) {
    const target = args[0].retainedResume();
    if (!target) return Promise.reject(new Error("This Main owner has no retained original chat output."));
    return this.existing(target.brainId).requestChatOutputResume(...args);
  }
  override acknowledgeChatOutputDelivery(...args: Parameters<EngineSupervisor["acknowledgeChatOutputDelivery"]>) { return this.existing(args[0].brainId).acknowledgeChatOutputDelivery(...args); }
  override acknowledgeInheritedImagination(...args: Parameters<EngineSupervisor["acknowledgeInheritedImagination"]>) {
    return this.existing(args[0].delivery.brainId).acknowledgeInheritedImagination(...args);
  }
  override withInheritedImaginationPublicationRead<T>(source: Parameters<EngineSupervisor["withInheritedImaginationPublicationRead"]>[0],
    operation: () => Promise<T>): Promise<T> {
    return this.existing(source.brainId).withInheritedImaginationPublicationRead(source, operation);
  }
  override queryChatOutputRamSource(...args: Parameters<EngineSupervisor["queryChatOutputRamSource"]>) {
    return this.existing(args[0].ramReviewParameters().brainId).queryChatOutputRamSource(...args);
  }
  override applyChatOutputRamReview(...args: Parameters<EngineSupervisor["applyChatOutputRamReview"]>) {
    return this.existing(args[0].ramReviewParameters().brainId).applyChatOutputRamReview(...args);
  }
  override queryBestWorkCheckpointRamSource(...args: Parameters<EngineSupervisor["queryBestWorkCheckpointRamSource"]>) {
    return this.existing(args[0].brainId).queryBestWorkCheckpointRamSource(...args);
  }
  override applyBestWorkCheckpointRamReview(...args: Parameters<EngineSupervisor["applyBestWorkCheckpointRamReview"]>) {
    return this.existing(args[0].brainId).applyBestWorkCheckpointRamReview(...args);
  }
  override suspendChat(...args: Parameters<EngineSupervisor["suspendChat"]>) { return this.existing(args[0]).suspendChat(...args); }
  override instanceStatus(...args: Parameters<EngineSupervisor["instanceStatus"]>) {
    const engine = this.brainSupervisors.get(this.owner(args[0])); return engine?.pid ? engine.instanceStatus(...args) : super.instanceStatus(...args);
  }
  override inheritedExecutionPresentation(...args: Parameters<EngineSupervisor["inheritedExecutionPresentation"]>) {
    const engine = this.brainSupervisors.get(this.owner(args[0])); return engine?.pid ? engine.inheritedExecutionPresentation(...args) : super.inheritedExecutionPresentation(...args);
  }
  override observeChatAction(...args: Parameters<EngineSupervisor["observeChatAction"]>) { return this.existing(args[0].brainId).observeChatAction(...args); }
  override settleChatActionWithoutResult(...args: Parameters<EngineSupervisor["settleChatActionWithoutResult"]>) {
    return this.brainSupervisors.get(this.owner(args[0]))?.settleChatActionWithoutResult(...args) ?? Promise.resolve(false);
  }
  override requestLiveObservation<T>(...args: Parameters<EngineSupervisor["requestLiveObservation"]>): Promise<T> {
    return this.existing(this.owner(args[1].brainId)).requestLiveObservation<T>(...args);
  }
  override canRouteRetainedMiniLiveObservation(...args: Parameters<EngineSupervisor["canRouteRetainedMiniLiveObservation"]>): boolean {
    return this.brainSupervisors.get(this.owner(args[0].brainId))?.canRouteRetainedMiniLiveObservation(...args) ?? false;
  }
  override authorizeInlineImagination(...args: Parameters<EngineSupervisor["authorizeInlineImagination"]>) { return this.existing(this.owner(args[0].brainId)).authorizeInlineImagination(...args); }
  override awaitInlineArtifact(...args: Parameters<EngineSupervisor["awaitInlineArtifact"]>) { return this.existing(this.owner(args[0].brainId)).awaitInlineArtifact(...args); }
  override continueInheritedImagination(...args: Parameters<EngineSupervisor["continueInheritedImagination"]>) {
    return this.existing(args[0].brainId).continueInheritedImagination(...args);
  }
  override continueInheritedImaginationClaim(...args: Parameters<EngineSupervisor["continueInheritedImaginationClaim"]>) {
    return this.existing(args[0].request.brainId).continueInheritedImaginationClaim(...args);
  }
  override prepareInheritedImaginationDiscard(...args: Parameters<EngineSupervisor["prepareInheritedImaginationDiscard"]>) {
    return this.existing(args[0].brainId).prepareInheritedImaginationDiscard(...args);
  }
  override discardPreparedInheritedImagination(...args: Parameters<EngineSupervisor["discardPreparedInheritedImagination"]>) {
    return this.existing(args[0].target.brainId).discardPreparedInheritedImagination(...args);
  }
  override requireInheritedImaginationDiscardClaim(...args: Parameters<EngineSupervisor["requireInheritedImaginationDiscardClaim"]>) {
    return this.existing(args[0].target.brainId).requireInheritedImaginationDiscardClaim(...args);
  }
  override claimInheritedImaginationArtifact(...args: Parameters<EngineSupervisor["claimInheritedImaginationArtifact"]>) {
    return this.existing(args[0].source.brainId).claimInheritedImaginationArtifact(...args);
  }
  override requestLoadedNativeCandidate<T>(...args: Parameters<EngineSupervisor["requestLoadedNativeCandidate"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[1], args[4])); return this.tracked(id, args[4].requestId, () => this.existing(id).requestLoadedNativeCandidate<T>(...args));
  }
  override ingestLoadedConnectedMiniImage(...args: Parameters<EngineSupervisor["ingestLoadedConnectedMiniImage"]>): Promise<unknown> {
    const id = this.owner(args[0].brainId);
    if (id !== args[3].brainId) return Promise.reject(new Error("Connected Mini still-image Encode has a different Main owner."));
    return this.tracked(id, args[3].requestId, () => this.existing(id).ingestLoadedConnectedMiniImage(...args));
  }
  override ingestLoadedConnectedMiniAudio(...args: Parameters<EngineSupervisor["ingestLoadedConnectedMiniAudio"]>): Promise<unknown> {
    const id = this.owner(args[0].brainId);
    if (id !== args[3].brainId) return Promise.reject(new Error("Connected Mini PCM WAV Encode has a different Main owner."));
    return this.tracked(id, args[3].requestId, () => this.existing(id).ingestLoadedConnectedMiniAudio(...args));
  }
  override ingestLoadedConnectedMiniVideo(...args: Parameters<EngineSupervisor["ingestLoadedConnectedMiniVideo"]>): Promise<unknown> {
    const id = this.owner(args[0].brainId);
    if (id !== args[3].brainId) return Promise.reject(new Error("Connected Mini animated GIF Encode has a different Main owner."));
    return this.tracked(id, args[3].requestId, () => this.existing(id).ingestLoadedConnectedMiniVideo(...args));
  }
  override ingestLoadedConnectedMiniText(...args: Parameters<EngineSupervisor["ingestLoadedConnectedMiniText"]>): Promise<unknown> {
    const id = this.owner(args[0].brainId);
    if (id !== args[3].brainId) return Promise.reject(new Error("Connected Mini text Encode has a different Main owner."));
    return this.tracked(id, args[3].requestId, () => this.existing(id).ingestLoadedConnectedMiniText(...args));
  }
  override ingestLoadedConnectedMiniParserMedia(...args: Parameters<EngineSupervisor["ingestLoadedConnectedMiniParserMedia"]>): Promise<unknown> {
    const id = this.owner(args[0].brainId);
    if (id !== args[3].brainId) return Promise.reject(new Error("Connected Mini parser media Encode has a different Main owner."));
    return this.tracked(id, args[3].requestId, () => this.existing(id).ingestLoadedConnectedMiniParserMedia(...args));
  }
  override requestLoadedConnectedMiniSideTurn(...args: Parameters<EngineSupervisor["requestLoadedConnectedMiniSideTurn"]>): Promise<unknown> {
    const id = this.owner(this.requestOwner({ brainId: args[0].brainId }, args[3]));
    return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedConnectedMiniSideTurn(...args));
  }
  override requestLoadedConnectedMiniSideContext(...args: Parameters<EngineSupervisor["requestLoadedConnectedMiniSideContext"]>): Promise<unknown> {
    const id = this.owner(this.requestOwner({ brainId: args[0].brainId }, args[3]));
    return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedConnectedMiniSideContext(...args));
  }
  override requestLoadedConnectedMiniFreshAttention<T>(...args: Parameters<EngineSupervisor["requestLoadedConnectedMiniFreshAttention"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[0], args[3]));
    return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedConnectedMiniFreshAttention<T>(...args));
  }
  override requestLoadedConnectedMiniFeedback(...args: Parameters<EngineSupervisor["requestLoadedConnectedMiniFeedback"]>): Promise<unknown> {
    const id = this.owner(this.requestOwner(args[0], args[3]));
    return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedConnectedMiniFeedback(...args));
  }
  override requestLoadedConnectedMiniActionResult<T>(...args: Parameters<EngineSupervisor["requestLoadedConnectedMiniActionResult"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[0], args[3]));
    return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedConnectedMiniActionResult<T>(...args));
  }
  override requestLoadedWeightInspection<T>(...args: Parameters<EngineSupervisor["requestLoadedWeightInspection"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[0], args[2]));
    return this.tracked(id, args[2].requestId, () => this.existing(id).requestLoadedWeightInspection<T>(...args));
  }
  override requestLoadedWeightProgramming<T>(...args: Parameters<EngineSupervisor["requestLoadedWeightProgramming"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[1], args[3]));
    return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedWeightProgramming<T>(...args));
  }
  override requestLoadedUnlearningSources<T>(...args: Parameters<EngineSupervisor["requestLoadedUnlearningSources"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[1], args[3]));
    return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedUnlearningSources<T>(...args));
  }
  override beginLoadedUnlearningSourceOperation(...args: Parameters<EngineSupervisor["beginLoadedUnlearningSourceOperation"]>): Promise<UnlearningSourceAdmission> {
    const id = this.owner(this.requestOwner(args[0], args[2]));
    return this.tracked(id, args[2].requestId, () => this.existing(id).beginLoadedUnlearningSourceOperation(...args));
  }
  override requestLoadedRegionalExecution<T>(...args: Parameters<EngineSupervisor["requestLoadedRegionalExecution"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[1], args[4])); return this.tracked(id, args[4].requestId, () => this.existing(id).requestLoadedRegionalExecution<T>(...args));
  }
  override requestLoadedDecoderExecution<T>(...args: Parameters<EngineSupervisor["requestLoadedDecoderExecution"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[1], args[3])); return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedDecoderExecution<T>(...args));
  }
  override controlLoadedDecoderExecution<T>(...args: Parameters<EngineSupervisor["controlLoadedDecoderExecution"]>): Promise<T> { return this.existing(this.owner(args[1].brainId)).controlLoadedDecoderExecution<T>(...args); }
  override requestLoadedCachedDecoderExecution<T>(...args: Parameters<EngineSupervisor["requestLoadedCachedDecoderExecution"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[1], args[3])); return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedCachedDecoderExecution<T>(...args));
  }
  override controlLoadedCachedDecoderExecution<T>(...args: Parameters<EngineSupervisor["controlLoadedCachedDecoderExecution"]>): Promise<T> { return this.existing(this.owner(args[1].brainId)).controlLoadedCachedDecoderExecution<T>(...args); }
  override requestLoadedNativeOperationAuto<T>(...args: Parameters<EngineSupervisor["requestLoadedNativeOperationAuto"]>): Promise<T> {
    const id = this.owner(this.requestOwner(args[1], args[3])); return this.tracked(id, args[3].requestId, () => this.existing(id).requestLoadedNativeOperationAuto<T>(...args));
  }
  override controlLoadedNativeOperationAuto<T>(...args: Parameters<EngineSupervisor["controlLoadedNativeOperationAuto"]>): Promise<T> { return this.existing(this.owner(args[1].brainId)).controlLoadedNativeOperationAuto<T>(...args); }
  override async stopBrain(brainId: string): Promise<void> {
    const id = this.owner(brainId), engine = this.brainSupervisors.get(id); if (!engine) return;
    await engine.stop();
    if (engine.managedProcessIds.length) throw new Error("The brain worker's process release is not yet confirmed.");
    if (this.brainSupervisors.get(id) === engine) {
      this.brainSupervisors.delete(id);
      this.miniRebindOwners.delete(id);
    }
  }
  override async stop(): Promise<void> {
    this.poolStopping = true;
    try {
      const results = await Promise.allSettled([...this.brainSupervisors.values()].map(engine => engine.stop()));
      await super.stop();
      const failure = results.find(result => result.status === "rejected"); if (failure?.status === "rejected") throw failure.reason;
    } finally { this.poolStopping = false; }
  }
}
