import { EventEmitter } from "node:events";
import { issueUnlearningSourceAdmission, privateUnlearningTransportParameters, type UnlearningSourceAdmission } from "./unlearningSourceAdmission";
import { existsSync } from "node:fs";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { AsyncLocalStorage } from "node:async_hooks";
import { PersistentCacheAuthStore } from "./persistentCacheAuthStore";
import type { Writable } from "node:stream";
import { waitHostComputePredecessors } from "./hostComputeWait";
import type { EngineHealth, ToolInvocation } from "../shared/types";
import { checkedBestWorkSteeringRequest, type BestWorkSteeringRequest } from "../shared/bestWorkSteering";
import { checkedNativeImaginationDiscardTarget, checkedNativeImaginationDiscardAck, nativeImaginationDiscardTargetJson,
  type NativeImaginationDiscardTarget, type NativeImaginationDiscardAck } from "../shared/nativeImaginationDiscard";
import { NativeImaginationDiscardApproval, requireNativeImaginationDiscardApproval } from "./nativeImaginationDiscardApproval";
import { originalAuthorizedToolIntentReceipt } from "./toolIntentJournal";
import { VideoRuntimeUnavailableError, type PreparedVideoRuntime, type VideoRuntimeProgress } from "./videoRuntimeProvisioner";
import { AcceleratorSdkProvisioner, acceleratorSdkBackend, automaticAcceleratorSdkBackend, acceleratorWorkerEnvironment,
  type AcceleratorSdkBackend, type AcceleratorSdkProgress, type PreparedAcceleratorSdk } from "./acceleratorSdkProvisioner";
import { CodecRuntimeSetupBridge, codecRuntimeChallenge, sameCodecOwner, type CodecRuntimeOwner } from "./codecRuntimeBridge";
import { observationReceipt, type ChatToolObservation, type ChatToolObservationReceipt } from "./chatToolObservation";
import type { NativeInheritedPresentation, NativeInstanceStatus } from "../shared/instanceLifecycleApi";
import type { InstanceLifecycleState } from "../shared/instanceLifecycle";
import type { ApprovedNativeMcpSamplingInput, NativeMcpSamplingResult } from "../shared/nativeMcpSampling";
import { performNativeMcpSampling } from "./nativeMcpSampling";
import type { NativeAppObservationFrontier, NativeAppObservationInput, NativeAppObservationResult } from "../shared/nativeAppObservation";
import { checkedAppObservationFrontier, checkedAppObservationResult } from "./mcpAppObservationReceipt";
import type { McpAppObservationArtifact } from "../shared/mcpAppArtifacts";
import type { RouterSpikeQuery } from "../shared/routerActivity";
import type { ProcessMemoryExactContextProof } from "../shared/processMemoryWorkspace";
import { checkedIdleOutputDelivery, checkedIdleOutputRetry, checkedIdleOutputReceipt, type IdleOutputDelivery } from "./idleOutputDelivery";
import { AdmittedIdleOutputReceive, checkedIdleOutputReceiveBegin, idleOutputReceiveForecast, IDLE_OUTPUT_RECEIVE_METHOD,
  type IdleOutputReceiveBegin } from "./idleOutputReceive";
import { checkedChatOutputDelivery, checkedChatOutputRetry, checkedChatOutputReceipt, chatOutputDeliveryKey,
  sameChatOutputDelivery, type ChatOutputDelivery } from "../shared/chatOutputDelivery";
import { checkedChatOutputResume, type ChatOutputResume } from "../shared/chatOutputResume";
import { CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE, type ChatOutputSavedOriginAttempt } from "../shared/chatOutputSavedOrigin";
import { AdmittedChatOutputReceive, checkedChatOutputReceiveBegin, chatOutputReceiveForecast, CHAT_OUTPUT_RECEIVE_METHOD,
  type ChatOutputReceiveBegin, ChatOutputReceiveSource } from "./chatOutputReceive";
import { ChatOutputReceiveExpectation, ChatOutputReceiveProof, ChatOutputRamAuthority } from "./chatOutputCustody";
import { ChatOutputRamReview, type HostReceiveRamLease } from "./sharedResourceRegistry";
import { chatOutputRamCanonical, type ChatOutputRamReviewBody } from "../shared/chatOutputRam";
import { checkedBestWorkCheckpointRamAuthority, requireBestWorkCheckpointRamAck,
  type BestWorkCheckpointRamAuthority, type BestWorkCheckpointRamQuery } from "../shared/bestWorkCheckpointRam";
import { NativeImaginationPublication } from "./nativeImaginationPublication";
import { NativeImaginationReceive, NativeImaginationReceiveCleanupPending, NativeImaginationReceiveUnqualified,
  nativeImaginationReceiveForecast, withNativeImaginationPublicationRead,
  type NativeImaginationReceiveAdmission, type NativeImaginationReceiveSource } from "./nativeImaginationReceive";
import { checkedInheritedImaginationDelivery, checkedInheritedImaginationContinuation,
  type InheritedImaginationDelivery, type InheritedImaginationContinuationRequest } from "./ultraInheritedImagination";
import { checkedProcessMemoryExactContextProof, type ProcessMemoryExactContextTransfer } from "./processMemoryExactContext";
import { checkedIdleSpeechSteer, checkedIdleSpeechSteerAck, checkedIdleHandoffReceipt, IdleSpeechOwnerUnavailableError,
  checkedIdleHandoffStatusQuery, checkedIdleHandoffStatus, type IdleSpeechSteer, type IdleSpeechSteerAck,
  type IdleHandoffReceipt, type IdleHandoffStatusQuery, type IdleHandoffStatus } from "./idleSpeechHandoff";

const PROTOCOL_VERSION = 1;
const MAX_PROTOCOL_LINE = 32 * 1024 * 1024;
const COOPERATIVE_CANCEL_GRACE_MS = 180_000;
const nativeFileClaimKey = {}, nativeFileClaims = new WeakSet<InheritedImaginationFileClaim>();
const nativeContinuationClaimKey = {}, nativeContinuationClaims = new WeakSet<InheritedImaginationContinuationClaim>();
const nativeDiscardClaimKey = {}, nativeDiscardClaims = new WeakSet<InheritedImaginationDiscardClaim>();

/** Actual same-loaded-child expectation, not a serialized discard permission. */
export class InheritedImaginationDiscardClaim {
  private constructor(key: object, private readonly supervisor: EngineSupervisor,
    private readonly child: ChildProcessWithoutNullStreams, readonly storagePath: string,
    readonly target: Readonly<NativeImaginationDiscardTarget>) {
    if (key !== nativeDiscardClaimKey) throw new Error("Native discard expectations have no serialized issuer.");
    nativeDiscardClaims.add(this); Object.freeze(this);
  }
  static fromPreparedTarget(key: object, supervisor: EngineSupervisor, child: ChildProcessWithoutNullStreams,
    storagePath: string, target: Readonly<NativeImaginationDiscardTarget>): InheritedImaginationDiscardClaim {
    return new InheritedImaginationDiscardClaim(key, supervisor, child, storagePath, target);
  }
  require(supervisor: EngineSupervisor, child: ChildProcessWithoutNullStreams | undefined): void {
    if (!nativeDiscardClaims.has(this) || this.supervisor !== supervisor || this.child !== child || !child ||
        child.killed || child.exitCode !== null || !child.stdin.writable) throw new NativeImaginationReceiveUnqualified(
      "Native discard lost its original already-loaded worker; no replacement or deletion was started.");
  }
}

/** Same-loaded-child routing only. The Worker still owns every compute/permission check. */
export class InheritedImaginationContinuationClaim {
  private constructor(key: object, private readonly supervisor: EngineSupervisor,
    private readonly child: ChildProcessWithoutNullStreams, readonly request: Readonly<InheritedImaginationContinuationRequest>) {
    if (key !== nativeContinuationClaimKey) throw new Error("Native continuation expectations have no serialized issuer.");
    nativeContinuationClaims.add(this);
    Object.defineProperty(this, "request", { writable: false, configurable: false });
    Object.freeze(this);
  }
  static fromLoadedStatus(key: object, supervisor: EngineSupervisor, child: ChildProcessWithoutNullStreams,
    request: Readonly<InheritedImaginationContinuationRequest>): InheritedImaginationContinuationClaim {
    return new InheritedImaginationContinuationClaim(key, supervisor, child, checkedInheritedImaginationContinuation(request));
  }
  require(supervisor: EngineSupervisor, child: ChildProcessWithoutNullStreams | undefined): void {
    if (!nativeContinuationClaims.has(this) || this.supervisor !== supervisor || this.child !== child || !child ||
        child.killed || child.exitCode !== null || !child.stdin.writable)
      throw new NativeImaginationReceiveUnqualified("Native continuation lost its original already-loaded worker; it will not be regenerated.");
  }
}

/** Same-child metadata expectation only; never a Worker effect or RAM grant. */
export class InheritedImaginationFileClaim {
  private constructor(key: object, private readonly supervisor: EngineSupervisor,
    private readonly child: ChildProcessWithoutNullStreams, readonly source: Readonly<NativeImaginationReceiveSource>) {
    if (key !== nativeFileClaimKey) throw new Error("Native file expectations have no serialized issuer.");
    nativeFileClaims.add(this);
    Object.defineProperty(this, "source", { writable: false, configurable: false });
    Object.freeze(this);
  }
  static fromLoadedStatus(key: object, supervisor: EngineSupervisor, child: ChildProcessWithoutNullStreams,
    source: Readonly<NativeImaginationReceiveSource>): InheritedImaginationFileClaim {
    return new InheritedImaginationFileClaim(key, supervisor, child, Object.freeze({ ...source }));
  }
  require(supervisor: EngineSupervisor, child: ChildProcessWithoutNullStreams | undefined): void {
    if (!nativeFileClaims.has(this) || this.supervisor !== supervisor || this.child !== child || !child ||
        child.killed || child.exitCode !== null || !child.stdin.writable)
      throw new NativeImaginationReceiveUnqualified("Native file claim lost its exact already-loaded source worker.");
  }
}
// Native safetensors loading can hold the GIL and delay Python's signal
// handler. Before a chat has produced a correlated token or completion phase,
// its fast experience is still uncommitted; Stop gets a short fallback deadline.
const PRE_OUTPUT_CANCEL_GRACE_MS = 5_000;
const COOPERATIVE_CANCEL_METHODS = new Set([
  "hardware_topology",
  "hardware_projection_profile",
  "load",
  "chat",
  "resume_chat",
  "resume_inherited_chat",
  "idle_cycle",
  "steer_idle_speech",
  "side_chat_turn",
  "side_chat_seal",
  "consolidate_chat_learning",
  "learn_action_result",
  "learn_tool_route_outcome",
  "teach_fact",
  "app_observation_frontier",
  "admit_app_observation",
  "configure_video_runtime",
  "generate_neural_speech",
  "generate_modality"
]);
/** Explicit opt-out used only by durable, cancellable multi-day jobs. */
export const ENGINE_REQUEST_NO_DEADLINE = 0 as const;
const HOST_COMPUTE_SCOPE = new AsyncLocalStorage<object>();
const NATIVE_START_SCOPE = new AsyncLocalStorage<object>();
// A saved publication is not the new transport's original request. Only the
// actual pending RPC's synchronous pre-write boundary may join those owners;
// neither decoded Worker fields nor a caller-created boolean can issue it.
const CHAT_OUTPUT_SAVED_DISPATCH = new AsyncLocalStorage<{
  expectation: ChatOutputReceiveExpectation; child: ChildProcessWithoutNullStreams;
  rawId: string; method: string; requireCurrent(): void; requireBeforeWrite(): void;
}>();
const CHAT_OUTPUT_SAVED_REJECTION = new AsyncLocalStorage<{
  expectation: ChatOutputReceiveExpectation; child: ChildProcessWithoutNullStreams;
  rawId: string; method: string; requireCurrent(): void;
}>();
export function requireChatOutputSavedOriginDispatch(expectation: ChatOutputReceiveExpectation,
  child: ChildProcessWithoutNullStreams, rawId: string, method: string): void {
  const scope = CHAT_OUTPUT_SAVED_DISPATCH.getStore();
  if (!scope || scope.expectation !== expectation || scope.child !== child || scope.rawId !== rawId || scope.method !== method ||
      !["resume_chat", "resume_inherited_chat"].includes(method))
    throw new Error("Saved chat origin has no actual synchronous Main RPC dispatch boundary.");
  scope.requireCurrent();
}
export function requireChatOutputSavedOriginRejection(expectation: ChatOutputReceiveExpectation,
  child: ChildProcessWithoutNullStreams, rawId: string, method: string): void {
  const scope = CHAT_OUTPUT_SAVED_REJECTION.getStore();
  if (!scope || scope.expectation !== expectation || scope.child !== child || scope.rawId !== rawId ||
      scope.method !== method || method !== "resume_chat")
    throw new Error("Saved-origin refusal has no actual pending Main error scope.");
  scope.requireCurrent();
}
export function requireChatOutputSavedOriginNotWritten(expectation: ChatOutputReceiveExpectation,
  child: ChildProcessWithoutNullStreams, rawId: string, method: string): void {
  requireChatOutputSavedOriginDispatch(expectation, child, rawId, method);
  CHAT_OUTPUT_SAVED_DISPATCH.getStore()!.requireBeforeWrite();
}

interface PendingRequest {
  child: ChildProcessWithoutNullStreams;
  method: string;
  brainId?: string;
  idleSpeechJobId?: string;
  idleDelivery?: IdleOutputDelivery;
  chatDelivery?: Readonly<ChatOutputDelivery>;
  chatOutputResume?: Readonly<ChatOutputResume>;
  chatOutputReceive?: ChatOutputReceiveExpectation;
  chatOutputCommitted?: boolean;
  retainCommittedOutput?(): void;
  chatStreamId?: string;
  chatOutputOrCommitObserved?: boolean;
  resolve(value: unknown): void;
  reject(error: Error): void;
  timeout?: NodeJS.Timeout;
  cancelRequested?: boolean;
  codecOwner?: CodecRuntimeOwner;
  codecSignal?: AbortSignal;
  codecChallenges?: Set<string>;
  cleanup(): void;
}

export type IdleOutputReceiveAdmission = (source: IdleOutputReceiveBegin, workerPid: number,
  requireCurrent: () => void) => Promise<HostReceiveRamLease>;
export type ChatOutputReceiveAdmission = (source: ChatOutputReceiveBegin, workerPid: number,
  requireCurrent: () => void) => Promise<HostReceiveRamLease>;
interface ChatReceiveEntry {
  begin: ChatOutputReceiveBegin;
  receiveId: string;
  pending: PendingRequest;
  child: ChildProcessWithoutNullStreams;
  phase: "admitting" | "receiving" | "complete" | "failed";
  proof?: ChatOutputReceiveProof;
  lease?: HostReceiveRamLease;
  receiver?: AdmittedChatOutputReceive;
  cleanup?: Promise<void>;
}
interface IdleReceiveEntry {
  begin: IdleOutputReceiveBegin;
  receiveId: string;
  pending: PendingRequest;
  child: ChildProcessWithoutNullStreams;
  phase: "admitting" | "receiving" | "complete" | "failed";
  receiver?: AdmittedIdleOutputReceive;
}
const idleDeliveryKey = (value: IdleOutputDelivery): string =>
  `${value.brainId}:${value.originalRequestId}:${value.jobId}:${value.resultSha256}`;

interface RequestQueueEntry {
  ready: Promise<void>;
  release(): void;
}

export type EngineRequestPriority = "foreground" | "background";
export type TrustedBackendRequestProvider = (method: string, params: Record<string, unknown>, signal?: AbortSignal) => Promise<Record<string, unknown>>;

export type EngineActivityOwner =
  | "build"
  | "chat"
  | "evolution"
  | "training"
  | "ingestion"
  | "modality"
  | "inspection"
  | "idle"
  | "system";

export type EngineActivityState =
  | "queued"
  | "running"
  | "cancelling"
  | "cancelled"
  | "complete"
  | "failed";

export interface EngineActivityReference {
  requestId: string;
  owner: EngineActivityOwner;
  label: string;
  method: string;
  brainId?: string;
  jobId?: string;
  turnId?: string;
}

export interface EngineActivityTransition extends EngineActivityReference {
  state: EngineActivityState;
  queuePosition?: number;
  queuedBehind?: EngineActivityReference;
  cancellationPhase?: "queued" | "running";
  workerTerminationAcknowledged?: boolean;
}

/**
 * Main-process-only ownership metadata. It is never sent to, or interpreted by,
 * the neural worker. Stable request ids let independent UI operations observe
 * and cancel exactly their own reservation in the serial runtime.
 */
export interface EngineRequestContext {
  requestId: string;
  owner: EngineActivityOwner;
  label: string;
  brainId?: string;
  jobId?: string;
  turnId?: string;
  onTransition?(transition: EngineActivityTransition): void;
  /** Main-only safe-boundary admission check; never model-facing input. */
  beforeDispatch?(): void | Promise<void>;
  /** Main-only nonlearning source cleanup; never a model-facing argument. */
  unlearningSourceAdmission?: UnlearningSourceAdmission;
  /** Actual main-issued committed-turn expectation, never serialized to Worker. */
  chatOutputReceive?: ChatOutputReceiveExpectation;
}

export interface EngineCancellationAcknowledgement {
  requestId: string;
  acknowledged: boolean;
  phase: "queued" | "running" | "not-found";
  workerTerminationAcknowledged: boolean;
  codecSetupCancellationAcknowledged?: true;
  artifactCancellationAcknowledged?: true;
}

/** A request-correlated JSON-RPC failure with the worker's typed data intact. */
export class EngineRequestError extends Error {
  readonly code?: number;
  readonly data?: unknown;

  constructor(message: string, code?: number, data?: unknown) {
    super(message);
    this.name = "EngineRequestError";
    this.code = code;
    this.data = data;
  }
}

/**
 * Expected control flow when optional prompt-free work yields the one neural
 * worker to an interactive or Build request. Callers may suppress this exact
 * condition without hiding genuine worker crashes, RPC failures, or timeouts.
 */
export class BackgroundRequestDeferredError extends Error {
  constructor(method: string) {
    super(`Background worker request "${method}" yielded to foreground work.`);
    this.name = "BackgroundRequestDeferredError";
  }
}

interface RequestReservation {
  readonly method: string;
  readonly priority: EngineRequestPriority;
  readonly requestId: string;
  readonly owner: EngineActivityOwner;
  readonly label: string;
  readonly brainId?: string;
  readonly jobId?: string;
  readonly turnId?: string;
  readonly controller: AbortController;
  readonly onTransition?: (transition: EngineActivityTransition) => void;
  readonly beforeDispatch?: () => void | Promise<void>;
  readonly chatOutputReceive?: ChatOutputReceiveExpectation;
  readonly externalSignal?: AbortSignal;
  readonly externalAbort?: () => void;
  readonly settled: Promise<void>;
  readonly resolveSettled: () => void;
  state: EngineActivityState;
  queuePosition?: number;
  queuedBehind?: EngineActivityReference;
  cancellationPhase?: "queued" | "running";
  workerTerminationAcknowledged: boolean;
  codecSetupCancellationAcknowledged?: true;
  artifactCancellationAcknowledged?: true;
  inlineScopeCancellationRequested?: true;
  dispatched: boolean;
  cancelled: boolean;
}

interface JsonRpcResponse {
  jsonrpc: "2.0";
  id: string;
  result?: unknown;
  error?: {
    code?: number;
    message?: string;
    data?: unknown;
  };
}

interface JsonRpcNotification {
  jsonrpc: "2.0";
  method: string;
  params?: unknown;
}

interface PythonCandidate {
  command: string;
  prefix: string[];
}

interface ChildLifecycle {
  child: ChildProcessWithoutNullStreams;
  closed: Promise<void>;
  resolveClosed(): void;
  stdoutBuffer: string;
  stdoutListener(chunk: string): void;
  stderrListener(chunk: string): void;
  stderr: string[];
  processError?: string;
  forcedClose?: NodeJS.Timeout;
  settled: boolean;
}

export interface EngineEvent {
  type: string;
  brainId?: string;
  jobId?: string;
  /** Correlates ordered chat notifications with the request that created them. */
  streamId?: string;
  sequence?: number;
  actionId?: string;
  progress?: number;
  message?: string;
  data?: unknown;
}

export interface EngineSupervisorOptions {
  appPath: string;
  /** Trusted app-wide execution policy shared by all owned workers, including forks. */
  readAccelerationEnabled?: () => Promise<boolean>;
  resourcesPath?: string;
  workerPath?: string;
  pythonCommand?: string;
  /** Trusted app-owned path shared by neural and inspection worker children. */
  sharedResourceLedgerPath?: string;
  /** Trusted main-owned launch policy; a brain worker owns only its family. */
  memoryOwnerMode?: "app-family" | "brain-worker-family";
  memoryOwnerBrainId?: string;
  /** Trusted installation-runtime inventory epoch; never inherited from a shell. */
  memoryOwnerSession?: string;
  /** Device-private transient source root; never supplied by a model/tool path. */
  exactMemoryContextRoot?: string;
  /** Trusted installation-private forgetting exclusions, never selected by a request. */
  unlearningSourceFenceRoot?: string;
  /** Trusted installation-private HMAC state; never a brain/import/tool path. */
  persistentCacheAuthRoot?: string;
  /** Existing catalog admission for bounded private authentication metadata. */
  persistentCacheAuthAdmission?: (brainId: string, bytes: number) => Promise<void>;
  sendSignal?: (pid: number, signal: NodeJS.Signals) => void;
  videoRuntimeCacheRoot?: string;
  prepareVideoRuntime?: (
    signal: AbortSignal,
    onProgress: (progress: VideoRuntimeProgress) => void
  ) => Promise<PreparedVideoRuntime>;
  /** Trusted launch choice, changed only while this brain's worker is unloaded. */
  acceleratorSdkBackend?: AcceleratorSdkBackend;
  acceleratorSdkCacheRoot?: string;
  prepareAcceleratorSdk?: (
    backend: AcceleratorSdkBackend,
    signal: AbortSignal,
    onProgress: (progress: AcceleratorSdkProgress) => void
  ) => Promise<PreparedAcceleratorSdk>;
}

/** Health/code checks and text-only jobs never initiate dependency downloads. */
export function requestNeedsVideoRuntime(method: string, params: Record<string, unknown>): boolean {
  if (method === "generate_modality") return params.modality === "video";
  if (method === "ingest") {
    const path = typeof params.path === "string" ? params.path : "";
    // These inputs use the existing Pillow/PCM paths, not a video runtime.
    if (/\.(?:gif|wav|wave|pcm)$/i.test(path)) return false;
    return params.kind === "video" || params.kind === "audio" ||
      /\.(?:mp4|webm|mov|mkv|avi|m4v|mp3|m4a|aac|ogg|opus)$/i.test(path);
  }
  if (method === "observe_packet") {
    const mime = typeof params.mimeType === "string" ? params.mimeType.split(";", 1)[0] ?? "" : "";
    return /^(?:video\/(?:mp4|webm|quicktime|ogg|mp2t|x-matroska)|audio\/(?:webm|ogg|mp4|aac|opus))$/i.test(mime);
  }
  return false;
}

function workerCandidates(options: EngineSupervisorOptions): string[] {
  return [
    options.workerPath,
    options.resourcesPath ? join(options.resourcesPath, "engine", "worker.py") : undefined,
    join(options.appPath, "engine", "worker.py"),
    resolve(process.cwd(), "engine", "worker.py")
  ].filter((path, index, paths): path is string => Boolean(path) && paths.indexOf(path) === index);
}

function pythonCandidates(options: EngineSupervisorOptions): PythonCandidate[] {
  const configured =
    options.pythonCommand?.trim() ||
    process.env.OMNI_PYTHON?.trim() ||
    process.env.OMNI_AGI_PYTHON?.trim();
  const embedded = options.resourcesPath
    ? join(options.resourcesPath, "python", process.platform === "win32" ? "python.exe" : "bin/python3")
    : undefined;
  const candidates: PythonCandidate[] = [];
  if (configured) candidates.push({ command: configured, prefix: [] });
  if (embedded && existsSync(embedded)) candidates.push({ command: embedded, prefix: [] });
  if (process.platform === "win32") {
    candidates.push(
      { command: "py", prefix: ["-3"] },
      { command: "python", prefix: [] },
      { command: "python3", prefix: [] }
    );
  } else {
    candidates.push({ command: "python3", prefix: [] }, { command: "python", prefix: [] });
  }
  return candidates.filter(
    (candidate, index, all) =>
      all.findIndex(
        (entry) =>
          entry.command === candidate.command && entry.prefix.join("\0") === candidate.prefix.join("\0")
      ) === index
  );
}

export function packagedEnginePath(
  resourcesPath: string,
  platform: NodeJS.Platform = process.platform
): string {
  return join(
    resourcesPath,
    "engine-runtime",
    platform === "win32" ? "omni-engine.exe" : "omni-engine"
  );
}

function messageFromError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function workerTraceback(value: unknown): string | undefined {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return undefined;
  }
  const traceback = (value as Record<string, unknown>).traceback;
  if (typeof traceback !== "string") return undefined;
  const bounded = traceback.replace(/\0/g, "").trim().slice(-8_000);
  return bounded || undefined;
}

const SPARSE_COMMITTED_METHODS = new Set(["sparse_substrate_inspect", "sparse_substrate_export",
  "sparse_substrate_validate_bundle", "sparse_substrate_prepare", "sparse_substrate_prepare_rollback", "sparse_substrate_head"]);
const BEST_WORK_CHECKPOINT_RAM_METHODS = new Set(["best_work_checkpoint_ram_source", "best_work_checkpoint_review_ram"]);

function inferredActivityOwner(
  method: string,
  priority: EngineRequestPriority,
  workerRole: "neural" | "inspection"
): EngineActivityOwner {
  if (workerRole === "inspection" || method === "query_whole_brain" || method === "query_substrate" || method === "query_cortex" || method === "query_concept_id_view" || method === "stage_ultra_complete_rebind" || SPARSE_COMMITTED_METHODS.has(method)) return "inspection";
  if (priority === "background" || method === "idle_cycle") return "idle";
  if (method === "create") return "build";
  if (["chat", "resume_chat", "resume_inherited_chat", "chat_receipt"].includes(method)) return "chat";
  if (method.startsWith("evolution.")) return "evolution";
  if (method === "train" || method === "teach_fact") return "training";
  if (method === "ingest") return "ingestion";
  if (method === "generate_modality" || method === "generate_neural_speech") return "modality";
  return "system";
}

function inferredActivityLabel(method: string, owner: EngineActivityOwner): string {
  if (owner === "chat") return method === "chat_receipt" ? "Recovering chat turn" : "Chat response";
  if (owner === "evolution") return "Neural evolution";
  if (owner === "build") return "Building brain";
  if (owner === "training") return "Neural training";
  if (owner === "ingestion") return "Dataset learning";
  if (owner === "modality") return "Neural media generation";
  if (owner === "inspection") return "Brain inspection";
  if (owner === "idle") return "Background cognition";
  return method.replace(/[._-]+/g, " ");
}

export class EngineSupervisor extends EventEmitter {
  private readonly options: EngineSupervisorOptions;
  private readonly workerRole: "neural" | "inspection";
  private readonly persistentCacheAuth?: PersistentCacheAuthStore;
  private trustedBackendRequestProvider?: TrustedBackendRequestProvider;
  private idleOutputReceiveAdmission?: IdleOutputReceiveAdmission;
  private chatOutputReceiveAdmission?: ChatOutputReceiveAdmission;
  private nativeImaginationReceiveAdmission?: NativeImaginationReceiveAdmission;
  private readonly idleReceives = new Map<string, IdleReceiveEntry>();
  private readonly receivedIdleOutputs = new Map<string, IdleReceiveEntry>();
  private readonly chatReceives = new Map<string, ChatReceiveEntry>();
  private readonly receivedChatOutputs = new Map<string, ChatReceiveEntry>();
  private readonly chatReceiveRetirements = new Set<ChatReceiveEntry>();
  private readonly chatOutputSources = new WeakMap<object, ChatOutputReceiveSource>();
  private inspectionWorker?: EngineSupervisor;
  private child?: ChildProcessWithoutNullStreams;
  private pending = new Map<string, PendingRequest>();
  private starting?: Promise<boolean>;
  private sdkSetupController?: AbortController;
  private sdkEnvironment: NodeJS.ProcessEnv = {};
  private terminating?: Promise<void>;
  private terminatingChild?: ChildProcessWithoutNullStreams;
  private unacknowledgedChild?: ChildProcessWithoutNullStreams;
  private lifecycle?: ChildLifecycle;
  private stopping = false;
  private lastError = "Python worker has not been started.";
  private recentStderr: string[] = [];
  private requestQueueTail: Promise<void> = Promise.resolve();
  private readonly requestReservations = new Set<RequestReservation>();
  private readonly requestReservationsById = new Map<string, RequestReservation>();
  private readonly hostComputeReservations = new Set<RequestReservation>();
  private activeRequest?: RequestReservation;
  private readonly instanceDispatchHolds = new Set<string>();
  private readonly instanceDispatchWaiters = new Map<string, Set<() => void>>();
  private backgroundPreemption?: Promise<void>;
  private readonly codecBridge: CodecRuntimeSetupBridge;
  private readonly inlineCodecOwners = new Map<string, { owner: CodecRuntimeOwner; controller: AbortController; child: ChildProcessWithoutNullStreams }>();

  constructor(
    options: EngineSupervisorOptions,
    workerRole: "neural" | "inspection" = "neural"
  ) {
    super();
    this.options = options;
    this.workerRole = workerRole;
    const authRoot = options.persistentCacheAuthRoot ?? (options.unlearningSourceFenceRoot
      ? join(dirname(resolve(options.unlearningSourceFenceRoot)), "persistent-cache-auth") : undefined);
    if (authRoot) this.persistentCacheAuth = new PersistentCacheAuthStore(authRoot, options.persistentCacheAuthAdmission);
    this.codecBridge = new CodecRuntimeSetupBridge(async (signal, progress) => {
      if (!this.options.prepareVideoRuntime) throw new Error("Trusted pinned codec setup is unavailable in this runtime.");
      return this.options.prepareVideoRuntime(signal, progress);
    });
  }

  private activityReference(reservation: RequestReservation): EngineActivityReference {
    return {
      requestId: reservation.requestId,
      owner: reservation.owner,
      label: reservation.label,
      method: reservation.method,
      ...(reservation.brainId ? { brainId: reservation.brainId } : {}),
      ...(reservation.jobId ? { jobId: reservation.jobId } : {}),
      ...(reservation.turnId ? { turnId: reservation.turnId } : {})
    };
  }

  holdInstanceDispatch(brainId: string): void { this.instanceDispatchHolds.add(brainId); }
  /** Main-only provider. Inspection workers deliberately never inherit it. */
  setTrustedBackendRequestProvider(provider?: TrustedBackendRequestProvider): void {
    if (this.workerRole === "inspection") return;
    this.trustedBackendRequestProvider = provider;
  }
  setIdleOutputReceiveAdmission(provider?: IdleOutputReceiveAdmission): void {
    if (this.workerRole === "neural") this.idleOutputReceiveAdmission = provider;
  }
  setChatOutputReceiveAdmission(provider?: ChatOutputReceiveAdmission): void {
    if (this.workerRole === "neural") this.chatOutputReceiveAdmission = provider;
  }
  setNativeImaginationReceiveAdmission(provider?: NativeImaginationReceiveAdmission): void {
    if (this.workerRole === "neural") this.nativeImaginationReceiveAdmission = provider;
  }
  private prepareTrustedBackendParameters(method: string, params: Record<string, unknown>, signal?: AbortSignal): Record<string, unknown> | Promise<Record<string, unknown>> {
    if (Object.prototype.hasOwnProperty.call(params, "trustedBackendExtensions"))
      throw new Error("Native backend extensions are reserved for the trusted main host.");
    if (this.workerRole === "inspection" || !this.trustedBackendRequestProvider) return params;
    return this.trustedBackendRequestProvider(method, params, signal).then(prepared => { signal?.throwIfAborted(); return prepared; });
  }
  releaseInstanceDispatch(brainId: string): void {
    this.instanceDispatchHolds.delete(brainId);
    for (const wake of this.instanceDispatchWaiters.get(brainId) ?? []) wake();
  }
  private instanceDispatchHeld(reservation: RequestReservation): boolean {
    return Boolean(reservation.brainId && this.instanceDispatchHolds.has(reservation.brainId) &&
      !BEST_WORK_CHECKPOINT_RAM_METHODS.has(reservation.method) &&
      !["load", "resume_chat", "resume_inherited_chat", "suspend_instance", "stop_suspended_chat", "stop_inherited_chat", "chat_receipt", "acknowledge_inherited_imagination"].includes(reservation.method));
  }
  private async waitForInstanceDispatch(reservation: RequestReservation): Promise<void> {
    if (!this.instanceDispatchHeld(reservation)) return;
    const brainId = reservation.brainId!, signal = reservation.controller.signal;
    reservation.queuedBehind = { requestId: `instance:${brainId}`, owner: "system", label: "Explicit Load and retained turn", method: "instance-lifecycle", brainId };
    reservation.queuePosition = 1; this.transitionActivity(reservation, "queued");
    await new Promise<void>((resolve, reject) => {
      const waiting = this.instanceDispatchWaiters.get(brainId) ?? new Set<() => void>(); this.instanceDispatchWaiters.set(brainId, waiting);
      const cleanup = () => { waiting.delete(wake); signal.removeEventListener("abort", abort); if (!waiting.size) this.instanceDispatchWaiters.delete(brainId); };
      const wake = () => { if (this.instanceDispatchHeld(reservation)) return; cleanup(); resolve(); };
      const abort = () => { cleanup(); reject(signal.reason ?? new Error("The queued request was cancelled.")); };
      waiting.add(wake); signal.addEventListener("abort", abort, { once: true });
      if (signal.aborted) abort(); else wake();
    });
  }

  private transitionActivity(
    reservation: RequestReservation,
    state: EngineActivityState
  ): void {
    reservation.state = state;
    const transition: EngineActivityTransition = {
      ...this.activityReference(reservation),
      state,
      ...((state === "queued" || reservation.cancellationPhase === "queued") &&
      reservation.queuePosition !== undefined
        ? { queuePosition: reservation.queuePosition }
        : {}),
      ...((state === "queued" || reservation.cancellationPhase === "queued") &&
      reservation.queuedBehind
        ? { queuedBehind: { ...reservation.queuedBehind } }
        : {}),
      ...(reservation.cancellationPhase
        ? { cancellationPhase: reservation.cancellationPhase }
        : {}),
      ...(["cancelled", "failed"].includes(state)
        ? {
            workerTerminationAcknowledged:
              reservation.workerTerminationAcknowledged
          }
        : {})
    };
    try {
      reservation.onTransition?.(transition);
    } catch (error) {
      this.emit(
        "diagnostic",
        `Engine activity observer failed: ${messageFromError(error)}`
      );
    }
    this.emit("activity", transition);
  }

  private createRequestReservation(
    method: string,
    params: Record<string, unknown>,
    priority: EngineRequestPriority,
    signal?: AbortSignal,
    context?: EngineRequestContext,
    hostCompute = false
  ): RequestReservation {
    const requestId =
      context?.requestId?.trim() ||
      (typeof params.jobId === "string" ? params.jobId.trim() : "") ||
      randomUUID();
    if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(requestId)) {
      throw new Error("Engine activity requestId is invalid.");
    }
    if (this.requestReservationsById.has(requestId)) {
      throw new Error(`Engine activity requestId "${requestId}" is already active.`);
    }
    const owner = context?.owner ?? inferredActivityOwner(method, priority, this.workerRole);
    const label = (context?.label ?? inferredActivityLabel(method, owner))
      .replace(/\0/g, "")
      .trim()
      .slice(0, 200);
    if (!label) throw new Error("Engine activity label is invalid.");
    const controller = new AbortController();
    let resolveSettled!: () => void;
    const settled = new Promise<void>((resolve) => {
      resolveSettled = resolve;
    });
    let reservation!: RequestReservation;
    const externalAbort = signal
      ? (): void => {
          reservation.cancelled = true;
          if (!reservation.cancellationPhase) {
            reservation.cancellationPhase =
              reservation.state === "running" ? "running" : "queued";
          }
          if (!controller.signal.aborted) {
            controller.abort(
              signal.reason instanceof Error
                ? signal.reason
                : new Error(`Worker request "${method}" was cancelled.`)
            );
          }
        }
      : undefined;
    reservation = {
      method,
      priority,
      requestId,
      owner,
      label,
      brainId:
        context?.brainId ??
        (typeof params.brainId === "string" ? params.brainId : undefined),
      jobId:
        context?.jobId ??
        (typeof params.jobId === "string" ? params.jobId : undefined),
      turnId: context?.turnId,
      controller,
      onTransition: context?.onTransition,
      beforeDispatch: context?.beforeDispatch,
      chatOutputReceive: context?.chatOutputReceive,
      externalSignal: signal,
      externalAbort,
      settled,
      resolveSettled,
      state: "queued",
      workerTerminationAcknowledged: false,
      dispatched: false,
      cancelled: false
    };
    const preceding = [...this.requestReservations].filter((entry) => !entry.cancelled);
    if (preceding.length > 0) {
      reservation.queuePosition = preceding.length;
      reservation.queuedBehind = this.activityReference(
        this.activeRequest && !this.activeRequest.cancelled
          ? this.activeRequest
          : preceding[0]!
      );
    }
    this.requestReservations.add(reservation);
    if (hostCompute) this.hostComputeReservations.add(reservation);
    this.requestReservationsById.set(requestId, reservation);
    signal?.addEventListener("abort", externalAbort!, { once: true });
    if (signal?.aborted) externalAbort?.();
    if (reservation.queuedBehind) this.transitionActivity(reservation, "queued");
    return reservation;
  }

  private finishRequestReservation(reservation: RequestReservation): void {
    reservation.externalSignal?.removeEventListener(
      "abort",
      reservation.externalAbort as () => void
    );
    this.requestReservations.delete(reservation);
    if (this.requestReservationsById.get(reservation.requestId) === reservation) {
      this.requestReservationsById.delete(reservation.requestId);
    }
    reservation.resolveSettled();
  }

  /**
   * Cancel exactly one queued or running runtime reservation and do not resolve
   * until a dispatched worker process has actually exited. A queued request is
   * removed without touching the unrelated activity that currently owns the
   * serial worker.
   */
  async cancelRequest(requestId: string): Promise<EngineCancellationAcknowledgement> {
    const reservation = this.requestReservationsById.get(requestId);
    if (!reservation) {
      return {
        requestId,
        acknowledged: false,
        phase: "not-found",
        workerTerminationAcknowledged: false
      };
    }
    const phase = reservation.dispatched ? "running" : "queued";
    reservation.cancelled = true;
    reservation.cancellationPhase = phase;
    this.transitionActivity(reservation, "cancelling");
    if (!reservation.controller.signal.aborted) {
      reservation.controller.abort(
        new Error(`Worker request "${reservation.method}" was cancelled.`)
      );
    }
    await reservation.settled;
    return {
      requestId,
      acknowledged: reservation.state === "cancelled",
      phase,
      workerTerminationAcknowledged: reservation.workerTerminationAcknowledged,
      ...(reservation.codecSetupCancellationAcknowledged ? { codecSetupCancellationAcknowledged: true as const } : {}),
      ...(reservation.artifactCancellationAcknowledged ? { artifactCancellationAcknowledged: true as const } : {})
    };
  }

  private inspectionSupervisor(): EngineSupervisor {
    if (this.workerRole === "inspection") return this;
    if (!this.inspectionWorker) {
      this.inspectionWorker = new EngineSupervisor(
        this.options,
        "inspection"
      );
    }
    return this.inspectionWorker;
  }

  get pid(): number | undefined {
    return this.child?.pid;
  }

  get independentBrainWorkers(): boolean { return false; }
  ownedBrainIds(): readonly string[] { return []; }
  prepareBrainOwner(_brainId: string): void {}
  /** Trusted Main deletion/identity replacement, never a model RPC option. */
  async revokePersistentCacheAuthentication(brainId: string): Promise<boolean> {
    if (typeof brainId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(brainId) ||
        this.options.memoryOwnerBrainId && this.options.memoryOwnerBrainId !== brainId)
      throw new Error("Private cache revocation belongs to another owner.");
    return await this.persistentCacheAuth?.revoke(brainId) ?? false;
  }
  /** Main-owned launch selection only; never swaps a resident neural process. */
  configureUnloadedAcceleratorSdk(brainId: string, backend?: AcceleratorSdkBackend): void {
    if (this.options.memoryOwnerBrainId && this.options.memoryOwnerBrainId !== brainId)
      throw new Error("The accelerator SDK launch selection belongs to a different brain.");
    if (this.options.acceleratorSdkBackend === backend) return;
    if (this.starting || this.terminating || this.sdkSetupController ||
      this.child && this.child.exitCode === null || this.unacknowledgedChild && this.unacknowledgedChild.exitCode === null)
      throw new Error("Unload this brain before changing its accelerator SDK runtime; its current worker was not restarted.");
    this.options.acceleratorSdkBackend = backend;
  }
  pidForBrain(_brainId: string): number | undefined { return this.pid; }
  ownedManagedProcessIds(_brainId: string): readonly number[] { return this.managedProcessIds; }
  healthForBrain(_brainId: string): Promise<EngineHealth> { return this.health(); }
  async stopBrain(_brainId: string): Promise<void> {}

  /** Current children owned by this supervisor; never scans host processes. */
  get managedProcessIds(): readonly number[] {
    return [...new Set([this.child?.pid, this.unacknowledgedChild?.pid,
      ...(this.inspectionWorker?.managedProcessIds ?? [])].filter((pid): pid is number => typeof pid === "number"))];
  }

  async start(): Promise<boolean> {
    if (HOST_COMPUTE_SCOPE.getStore() === this) throw new Error("Release the local teacher host-compute reservation before starting or loading native work.");
    if (NATIVE_START_SCOPE.getStore() !== this && this.hostComputeReservations.size) {
      await waitHostComputePredecessors([...this.hostComputeReservations].map(entry => entry.settled));
    }
    if (this.terminating) await this.terminating;
    if (this.unacknowledgedChild) {
      if (
        this.unacknowledgedChild.exitCode === null &&
        this.unacknowledgedChild.signalCode === null
      ) {
        throw new Error(
          "The previous Python worker has not acknowledged termination; a replacement will not be started."
        );
      }
      this.unacknowledgedChild = undefined;
    }
    if (this.child && !this.child.killed && this.child.exitCode === null) return true;
    const lifecycle = this.lifecycle;
    if (this.child && lifecycle?.child === this.child) {
      // An exited process is not replaced until all of its stdio streams have
      // closed. This keeps its pending requests and stderr diagnostics from
      // crossing into the replacement worker.
      await lifecycle.closed;
    }
    if (this.terminating) await this.terminating;
    if (this.child && !this.child.killed && this.child.exitCode === null) return true;
    if (this.starting) return this.starting;
    this.starting = this.startCandidates().finally(() => {
      this.starting = undefined;
    });
    return this.starting;
  }

  private async startCandidates(): Promise<boolean> {
    const worker = workerCandidates(this.options).find(existsSync);
    const configured =
      this.options.pythonCommand?.trim() ||
      process.env.OMNI_PYTHON?.trim() ||
      process.env.OMNI_AGI_PYTHON?.trim();
    const packagedExecutable = this.options.resourcesPath
      ? packagedEnginePath(this.options.resourcesPath)
      : undefined;
    const packagedRequired = process.env.OMNI_PACKAGED_ENGINE_REQUIRED === "1";
    const candidates: Array<{ candidate: PythonCandidate; direct: boolean }> = [];
    const explicitSdkBackend = this.workerRole === "neural"
      ? this.options.acceleratorSdkBackend ?? acceleratorSdkBackend(process.env.OMNI_ACCELERATOR_SDK_BACKEND)
        ?? acceleratorSdkBackend(process.env.OMNI_TORCH_ACCELERATOR_BACKEND) : undefined;
    const sdkBackend = this.workerRole === "neural"
      ? explicitSdkBackend ?? automaticAcceleratorSdkBackend({ explicitPythonCommand: this.options.pythonCommand }) : undefined;
    this.sdkEnvironment = {};
    if (sdkBackend) {
      const controller = new AbortController();
      this.sdkSetupController = controller;
      try {
        const progress = (update: AcceleratorSdkProgress): void => { this.emit("accelerator-sdk-progress", update); };
        const prepared = await (this.options.prepareAcceleratorSdk
          ? this.options.prepareAcceleratorSdk(sdkBackend, controller.signal, progress)
          : new AcceleratorSdkProvisioner({
              engineRoot: worker ? dirname(worker) : join(this.options.appPath, "engine"),
              cacheRoot: this.options.acceleratorSdkCacheRoot,
              resourcesPath: this.options.resourcesPath,
              pythonCommands: pythonCandidates(this.options).filter(entry => entry.prefix.length === 0).map(entry => entry.command),
              onProgress: progress
            }).prepare(sdkBackend, controller.signal));
        if (controller.signal.aborted || this.stopping) throw new Error("Accelerator SDK setup was cancelled.");
        if (prepared.backend !== sdkBackend || prepared.dependencyImportsChecked !== true || prepared.role !== "engine-worker") {
          throw new Error("SDK setup returned an incompatible runtime role.");
        }
        this.sdkEnvironment = { ...prepared.environment, PYTHONPATH: "", PYTHONHOME: "" };
        if (packagedRequired) throw new Error("Packaged-worker-only verification cannot use a source SDK worker; the existing packaged runtime is unchanged.");
        if (!worker) throw new Error("The selected SDK runtime requires the app's bundled engine/worker.py source.");
        // This is an explicit, dependency-qualified variant of the same
        // source engine. Never fall back silently to a CPU/other worker.
        await this.spawnCandidate({ command: prepared.pythonCommand, prefix: [] }, worker, false);
        return true;
      } catch (error) {
        this.lastError = messageFromError(error);
        this.emit("diagnostic", this.lastError);
        await this.terminateChild();
        if (explicitSdkBackend || controller.signal.aborted || this.stopping) return false;
        // Automatic discovery is optional setup, not a new restriction on
        // the established worker. A missing licensed vendor runtime leaves
        // that runtime available and the accelerator unqualified.
        this.sdkEnvironment = {};
      } finally {
        if (this.sdkSetupController === controller) this.sdkSetupController = undefined;
      }
    }
    // A packaged build must exercise its self-contained, non-pickle worker first.
    // A source-Python worker is a development/recovery launch form of the
    // same authoritative OmniCortex engine, never an alternate brain.
    if (packagedExecutable && existsSync(packagedExecutable)) {
      candidates.push({ candidate: { command: packagedExecutable, prefix: [] }, direct: true });
    }
    if (!packagedRequired && configured && worker) {
      candidates.push({ candidate: { command: configured, prefix: [] }, direct: false });
    }
    if (!packagedRequired && worker) {
      candidates.push(
        ...pythonCandidates({ ...this.options, pythonCommand: undefined })
          .filter((candidate) => candidate.command !== configured)
          .map((candidate) => ({ candidate, direct: false }))
      );
    }
    if (candidates.length === 0) {
      this.lastError =
        packagedRequired
          ? "The required packaged OmniCortex engine was not found."
          : "No packaged engine or engine/worker.py source was found.";
      return false;
    }
    for (const launch of candidates) {
      try {
        await this.spawnCandidate(launch.candidate, worker, launch.direct);
        return true;
      } catch (error) {
        this.lastError = `${launch.candidate.command}: ${messageFromError(error)}`;
        await this.terminateChild();
      }
    }
    return false;
  }

  private async spawnCandidate(
    candidate: PythonCandidate,
    worker: string | undefined,
    direct: boolean
  ): Promise<void> {
    if (!direct && !worker) throw new Error("Python worker source was not found.");
    const args = direct ? candidate.prefix : [...candidate.prefix, "-u", worker as string];
    const expectsCacheAuth = Boolean(this.workerRole === "neural" && this.options.memoryOwnerMode === "brain-worker-family" &&
      this.options.memoryOwnerBrainId && this.persistentCacheAuth);
    const cacheAuth = expectsCacheAuth ? await this.persistentCacheAuth!.bootstrap(this.options.memoryOwnerBrainId!) : undefined;
    const child = spawn(candidate.command, args, {
      cwd: direct ? dirname(candidate.command) : dirname(worker as string),
      env: {
        ...managedWorkerMemoryEnvironment(acceleratorWorkerEnvironment({ ...process.env, ...this.sdkEnvironment }), this.options.sharedResourceLedgerPath, this.options.memoryOwnerMode, this.options.memoryOwnerBrainId, this.options.memoryOwnerSession),
        PYTHONUNBUFFERED: "1",
        OMNI_PROTOCOL_VERSION: String(PROTOCOL_VERSION),
        OMNI_WORKER_ROLE: this.workerRole,
        // A shell/renderer/SDK environment cannot supply a signing key or fd.
        // Only this exact neural owner receives the separate private pipe.
        OMNI_PERSISTENT_CACHE_AUTH_FD: cacheAuth ? "3" : "",
        OMNI_PERSISTENT_CACHE_AUTH_EXPECTED: expectsCacheAuth ? "1" : "",
        // Clear an inherited environment value when this supervisor was not
        // given the trusted main-owned bootstrap root.
        OMNI_EXACT_MEMORY_CONTEXT_ROOT: this.options.exactMemoryContextRoot ? resolve(this.options.exactMemoryContextRoot) : "",
        OMNI_UNLEARNING_SOURCE_FENCE_ROOT: this.options.unlearningSourceFenceRoot ? resolve(this.options.unlearningSourceFenceRoot) : "",
        ...(this.options.videoRuntimeCacheRoot
          ? { OMNI_VIDEO_RUNTIME_CACHE_ROOT: resolve(this.options.videoRuntimeCacheRoot) }
          : {})
      },
      stdio: ["pipe", "pipe", "pipe", cacheAuth ? "pipe" : "ignore"],
      windowsHide: true,
      shell: false
    }) as ChildProcessWithoutNullStreams;

    await new Promise<void>((resolveSpawn, rejectSpawn) => {
      const onError = (error: Error): void => {
        child.removeListener("spawn", onSpawn);
        rejectSpawn(error);
      };
      const onSpawn = (): void => {
        child.removeListener("error", onError);
        resolveSpawn();
      };
      child.once("error", onError);
      child.once("spawn", onSpawn);
    });

    this.superviseChild(child);

    if (cacheAuth) {
      const bootstrap = child.stdio[3] as Writable | null;
      if (!bootstrap || typeof bootstrap.end !== "function") throw new Error("Private cache bootstrap pipe is unavailable.");
      // Never place this packet on stdout, the ordinary request stream, an
      // environment variable, a model document or a diagnostic log.
      await new Promise<void>(resolveBootstrap => {
        bootstrap.once("error", () => resolveBootstrap());
        bootstrap.end(JSON.stringify(cacheAuth) + "\n", () => resolveBootstrap());
      });
    }

    try {
      await this.rawRequest("health", {}, 30_000);
      this.lastError = "";
    } catch (error) {
      throw new Error(`Worker health handshake failed: ${messageFromError(error)}`);
    }
  }

  private superviseChild(child: ChildProcessWithoutNullStreams): ChildLifecycle {
    let resolveClosed!: () => void;
    const closed = new Promise<void>((resolveClose) => {
      resolveClosed = resolveClose;
    });
    const lifecycle = {} as ChildLifecycle;
    Object.assign(lifecycle, {
      child,
      closed,
      resolveClosed,
      stdoutBuffer: "",
      stdoutListener: (chunk: string) => this.consumeStdout(lifecycle, chunk),
      stderrListener: (chunk: string) => {
        lifecycle.stderr.push(chunk.trim().slice(-4_000));
        lifecycle.stderr.splice(0, Math.max(0, lifecycle.stderr.length - 12));
      },
      stderr: [],
      settled: false
    } satisfies Omit<ChildLifecycle, "processError" | "forcedClose">);
    this.child = child;
    this.lifecycle = lifecycle;
    child.once("spawn", () => {
      if (this.child === child && typeof child.pid === "number") this.emit("worker-started", { pid: child.pid });
    });
    this.recentStderr = lifecycle.stderr;
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", lifecycle.stdoutListener);
    child.stderr.on("data", lifecycle.stderrListener);
    child.once("error", (error) => {
      lifecycle.processError = `Worker process error: ${error.message}`;
      this.rejectPendingForChild(child, new Error(lifecycle.processError));
    });
    child.once("exit", (code, signal) => {
      const detail = `Worker exited with code ${String(code)} and signal ${String(signal)}.`;
      if (this.child === child) this.lastError = detail;
      // `close` can be delayed indefinitely by inherited/open stdio handles.
      // A request with no wall-clock deadline must still settle as soon as its
      // supervised PID exits. Keep close-time handling for complete stderr and
      // replacement ordering, but reject this worker generation immediately.
      this.rejectPendingForChild(child, new Error(detail));
      lifecycle.forcedClose = setTimeout(() => {
        this.handleClose(lifecycle, code, signal);
      }, 3_100);
    });
    // `close` runs after the stdio streams close, so crash diagnostics include
    // the complete bounded stderr tail rather than racing the final writes.
    child.once("close", (code, signal) => {
      this.handleClose(lifecycle, code, signal);
    });
    return lifecycle;
  }

  private rejectPendingForChild(
    child: ChildProcessWithoutNullStreams,
    error: Error
  ): void {
    for (const [requestId, entry] of this.chatReceives) if (entry.child === child && entry.phase !== "complete") {
      entry.phase = "failed"; entry.receiver?.fail(); this.chatReceives.delete(requestId);
      if (entry.receiver || entry.proof || entry.lease || entry.pending.chatOutputReceive instanceof ChatOutputReceiveExpectation) {
        this.chatReceiveRetirements.add(entry);
        void this.retireChatReceive(entry).catch(cleanup => this.emit("diagnostic",
          `Exited chat receive retains actual source/RAM cleanup: ${messageFromError(cleanup)}`));
      }
    }
    for (const [requestId, entry] of this.idleReceives) if (entry.child === child && entry.phase !== "complete") {
      entry.phase = "failed"; entry.receiver?.fail(); this.idleReceives.delete(requestId);
      // The process really exited: do not forge a preserved in-memory result
      // receipt. Only retire the actual Main buffers after their global sample.
      if (entry.receiver) void entry.receiver.endAllocationPhase().catch(cleanup =>
        this.emit("diagnostic", `Exited idle receive retains RAM cleanup custody: ${messageFromError(cleanup)}`));
    }
    const retiredRequests = new Set([...this.pending.entries()].filter(([_id, request]) => request.child === child).map(([id]) => id));
    this.codecBridge.cancel((owner) => retiredRequests.has(owner.requestId));
    for (const [key, entry] of this.inlineCodecOwners) if (entry.child === child) {
      entry.controller.abort(new Error("The owning codec worker closed."));
      this.inlineCodecOwners.delete(key);
    }
    for (const [id, request] of [...this.pending.entries()]) {
      if (request.child !== child) continue;
      this.pending.delete(id);
      request.cleanup();
      request.reject(error);
    }
  }

  private consumeStdout(lifecycle: ChildLifecycle, chunk: string): void {
    if (this.lifecycle !== lifecycle || this.child !== lifecycle.child || lifecycle.settled) {
      return;
    }
    lifecycle.stdoutBuffer += chunk;
    if (lifecycle.stdoutBuffer.length > MAX_PROTOCOL_LINE && !lifecycle.stdoutBuffer.includes("\n")) {
      this.lastError = "Worker emitted an oversized protocol line.";
      void this.terminateChild();
      return;
    }
    let newline = lifecycle.stdoutBuffer.indexOf("\n");
    while (newline >= 0) {
      const line = lifecycle.stdoutBuffer.slice(0, newline).trim();
      lifecycle.stdoutBuffer = lifecycle.stdoutBuffer.slice(newline + 1);
      if (line) this.consumeLine(line, lifecycle.child);
      newline = lifecycle.stdoutBuffer.indexOf("\n");
    }
  }

  private idleReceiveFailure(entry: IdleReceiveEntry, cause: unknown): void {
    if (entry.phase === "complete" || entry.phase === "failed") return;
    entry.phase = "failed"; entry.receiver?.fail();
    const pending = this.pending.get(entry.begin.requestId);
    if (pending === entry.pending) {
      this.pending.delete(entry.begin.requestId); pending.cleanup();
      pending.reject(new EngineRequestError(`Committed idle output retains its exact receive: ${messageFromError(cause)}`, -32021,
        { outputDeliveryPending: true, recoverable: true, sourcePreserved: true, committed: true, cognitionRepeated: false,
          delivery: entry.begin.delivery }));
    }
    if (entry.receiver) void entry.receiver.endAllocationPhase().catch(error =>
      this.emit("diagnostic", `Idle receive cleanup retains its actual RAM custody: ${messageFromError(error)}`));
  }

  private consumeIdleOutputFrame(value: unknown, sourceChild?: ChildProcessWithoutNullStreams): void {
    const row = value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
    if (!row || typeof row.requestId !== "string") throw new Error("Idle receive has no actual pending RPC.");
    if (row.phase === "begin") {
      const begin = checkedIdleOutputReceiveBegin(row), pending = this.pending.get(begin.requestId), child = sourceChild ?? this.child;
      if (!pending || this.workerRole !== "neural" || !child || this.child !== child || pending.child !== child ||
          pending.brainId !== begin.delivery.brainId || this.idleReceives.has(begin.requestId) ||
          !(pending.method === "idle_cycle" && begin.delivery.originalRequestId === begin.requestId &&
              pending.idleSpeechJobId === begin.delivery.jobId ||
            pending.method === "idle_speech_result_delivery" && pending.idleDelivery &&
              idleDeliveryKey(pending.idleDelivery) === idleDeliveryKey(begin.delivery)))
        throw new Error("Idle receive prelude does not belong to the actual original/retained RPC, child and job.");
      const entry: IdleReceiveEntry = { begin, pending, child, receiveId: randomUUID().replace(/-/g, ""), phase: "admitting" };
      this.idleReceives.set(begin.requestId, entry);
      const current = (): void => {
        if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable ||
            this.pending.get(begin.requestId) !== pending || this.idleReceives.get(begin.requestId) !== entry || entry.phase === "failed")
          throw new Error("Idle receive lost its actual pending worker/RPC owner.");
      };
      const sendControl = async (status: "ready" | "denied"): Promise<void> => {
        if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable)
          throw new Error("Idle receive control lost its original worker.");
        const response = await this.rawRequest("idle_output_receive_control", { ...begin, phase: "control", receiveId: entry.receiveId, status },
          ENGINE_REQUEST_NO_DEADLINE, undefined, true) as Record<string, unknown>;
        if (!response || Object.keys(response).sort().join(",") !== "format,receiveId,requestId,status,version" ||
            response.format !== "omni-idle-output-receive-control-ack" || response.version !== 1 || response.requestId !== begin.requestId ||
            response.receiveId !== entry.receiveId || response.status !== "requested" || this.child !== child)
          throw new Error("Idle receive control changed its exact waiting-wire identity.");
      };
      void (async () => {
        let lease: HostReceiveRamLease | undefined;
        try {
          if (this.receivedIdleOutputs.has(idleDeliveryKey(begin.delivery)))
            throw new Error("The previous Main copy phase still owns this exact result's RAM; finish its cleanup before re-fetching.");
          idleOutputReceiveForecast(begin.bodyBytes); current();
          if (!this.idleOutputReceiveAdmission || !Number.isSafeInteger(child.pid)) throw new Error("Idle receive awaits real Main host RAM admission.");
          lease = await this.idleOutputReceiveAdmission(begin, child.pid!, current);
          current(); entry.receiver = new AdmittedIdleOutputReceive(begin, entry.receiveId, lease, current);
          entry.phase = "receiving";
          await sendControl("ready");
        } catch (error) {
          if (entry.phase === "complete") return; // A lost control ACK is not a lost verified body.
          this.idleReceiveFailure(entry, error);
          if (!entry.receiver && lease) void lease.endAllocationPhase().catch(cleanup => this.emit("diagnostic", messageFromError(cleanup)));
          if (!entry.receiver) void sendControl("denied").catch(denial => this.emit("diagnostic", messageFromError(denial)));
        }
      })();
      return;
    }
    const entry = this.idleReceives.get(row.requestId);
    if (!entry || (sourceChild ?? this.child) !== entry.child || row.receiveId !== entry.receiveId)
      throw new Error("Idle receive body has another issued source.");
    if (entry.phase === "failed") {
      if (row.phase === "end") this.idleReceives.delete(row.requestId);
      return; // Bounded ordinary frames drain; no unadmitted body is retained.
    }
    if (entry.phase !== "receiving" || !entry.receiver) { this.idleReceiveFailure(entry, new Error("Idle body arrived before actual RAM admission.")); return; }
    try {
      const received = entry.receiver.consume(row);
      if (!received.complete) return;
      entry.phase = "complete"; this.idleReceives.delete(row.requestId);
      this.receivedIdleOutputs.set(idleDeliveryKey(entry.begin.delivery), entry);
      const pending = this.pending.get(entry.begin.requestId);
      if (pending !== entry.pending) throw new Error("Idle terminal body lost its original pending request.");
      this.pending.delete(entry.begin.requestId); pending.cleanup();
      pending.resolve(pending.method === "idle_speech_result_delivery" ? {
        ...entry.begin.delivery, format: "omni-idle-speech-result-delivery-ack", result: received.result,
      } : received.result);
    } catch (error) {
      this.idleReceiveFailure(entry, error);
      if (row.phase === "end") this.idleReceives.delete(row.requestId);
    }
  }

  private async retireChatReceive(entry: ChatReceiveEntry): Promise<void> {
    if (entry.cleanup) return entry.cleanup;
    if (entry.phase === "receiving" || entry.phase === "admitting") throw new Error("Chat output still owns its actual receive phase.");
    const cleanup = (async () => {
      // require() can retain a failed metadata proof before returning its
      // issued proof object. Keep the actual expectation until that exact
      // private retirement set settles too; a generic Error must not orphan it.
      await entry.pending.chatOutputReceive?.retryCleanup();
      if (entry.receiver) await entry.receiver.endAllocationPhase();
      else {
        if (entry.proof) { await entry.proof.close(); entry.proof = undefined; }
        if (entry.lease) { await entry.lease.endAllocationPhase(); entry.lease = undefined; }
      }
      this.chatReceiveRetirements.delete(entry);
      const key = chatOutputDeliveryKey(entry.begin.delivery);
      if (this.receivedChatOutputs.get(key) === entry) this.receivedChatOutputs.delete(key);
    })();
    entry.cleanup = cleanup;
    try { await cleanup; } finally { if (entry.cleanup === cleanup) entry.cleanup = undefined; }
  }

  private chatReceiveFailure(entry: ChatReceiveEntry, cause: unknown): void {
    if (entry.phase === "complete") return;
    let preserved = false;
    try {
      entry.proof?.require(entry.begin.delivery, entry.begin.requestId);
      preserved = entry.proof instanceof ChatOutputReceiveProof && this.child === entry.child &&
        !entry.child.killed && entry.child.exitCode === null && entry.child.stdin.writable;
    } catch { /* Failed source proof is not a preserved-output receipt. */ }
    entry.phase = "failed"; entry.receiver?.fail();
    const pending = this.pending.get(entry.begin.requestId);
    if (pending === entry.pending) {
      this.pending.delete(entry.begin.requestId); pending.cleanup();
      pending.reject(preserved ? new EngineRequestError(`Committed chat output retains its exact receive: ${messageFromError(cause)}`, -32021,
        { chatOutputDeliveryPending: true, recoverable: true, sourcePreserved: true, committed: true, neuralWorkRepeated: false,
          delivery: entry.begin.delivery }) : new Error(`Chat output source/admission refused: ${messageFromError(cause)}`));
    }
    if (entry.proof || entry.lease || entry.receiver || entry.pending.chatOutputReceive instanceof ChatOutputReceiveExpectation) {
      this.chatReceiveRetirements.add(entry);
      void this.retireChatReceive(entry).catch(error => this.emit("diagnostic",
        `Chat receive retains its exact cleanup custody: ${messageFromError(error)}`));
    }
  }

  private consumeChatOutputFrame(value: unknown, sourceChild?: ChildProcessWithoutNullStreams): void {
    const row = value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
    if (!row || typeof row.requestId !== "string") throw new Error("Chat receive has no actual pending RPC.");
    if (row.phase === "begin") {
      const begin = checkedChatOutputReceiveBegin(row), pending = this.pending.get(begin.requestId), child = sourceChild ?? this.child;
      if (!pending || this.workerRole !== "neural" || !child || this.child !== child || pending.child !== child ||
          pending.brainId !== begin.delivery.brainId || this.chatReceives.has(begin.requestId) ||
          !(pending.chatOutputReceive instanceof ChatOutputReceiveExpectation))
        throw new Error("Chat receive prelude changed its actual bound request, turn, child or retained target.");
      const initialReceive = ["chat", "resume_chat", "resume_inherited_chat"].includes(pending.method);
      if (initialReceive) pending.chatOutputReceive.requireInitialReceive(begin.delivery, begin.requestId, pending.method, child);
      if (!(initialReceive && pending.chatStreamId === begin.delivery.turnId ||
            pending.method === "chat_result_delivery" && pending.chatDelivery && sameChatOutputDelivery(pending.chatDelivery, begin.delivery) ||
            pending.method === "chat_output_resume" && pending.chatOutputResume &&
              pending.chatOutputResume.brainId === begin.delivery.brainId && pending.chatOutputResume.originalRequestId === begin.delivery.originalRequestId &&
              pending.chatOutputResume.originalMethod === begin.delivery.originalMethod && pending.chatOutputResume.turnId === begin.delivery.turnId &&
              pending.chatOutputResume.inputSha256 === begin.delivery.inputSha256 && pending.chatOutputResume.executionId === begin.delivery.executionId))
        throw new Error("Chat receive prelude changed its actual bound request, turn, child or retained target.");
      const entry: ChatReceiveEntry = { begin, pending, child, receiveId: randomUUID().replace(/-/g, ""), phase: "admitting" };
      this.chatReceives.set(begin.requestId, entry);
      const current = (): void => {
        if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable ||
            this.pending.get(begin.requestId) !== pending || this.chatReceives.get(begin.requestId) !== entry || entry.phase === "failed")
          throw new Error("Chat receive lost its actual pending worker/RPC owner.");
        entry.proof?.require(begin.delivery, begin.requestId);
      };
      const sendControl = async (status: "ready" | "denied"): Promise<void> => {
        if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable)
          throw new Error("Chat receive control lost its original worker.");
        const response = await this.rawRequest("chat_output_receive_control", { ...begin, phase: "control", receiveId: entry.receiveId, status },
          ENGINE_REQUEST_NO_DEADLINE, undefined, true) as Record<string, unknown>;
        if (!response || Object.keys(response).sort().join(",") !== "format,receiveId,requestId,status,version" ||
            response.format !== "omni-chat-output-receive-control-ack" || response.version !== 1 || response.requestId !== begin.requestId ||
            response.receiveId !== entry.receiveId || response.status !== "requested" || this.child !== child)
          throw new Error("Chat receive control changed its exact waiting source identity.");
      };
      void (async () => {
        try {
          const key = chatOutputDeliveryKey(begin.delivery);
          if (this.receivedChatOutputs.has(key) || [...this.chatReceiveRetirements].some(held => chatOutputDeliveryKey(held.begin.delivery) === key))
            throw new Error("The previous Main copy/source phase still owns this exact chat result; retire its custody before refetching.");
          current();
          const proof = await pending.chatOutputReceive!.require(begin.delivery, begin.requestId, pending.method, child);
          if (!(proof instanceof ChatOutputReceiveProof)) throw new Error("Chat expectation returned no actual committed-source proof.");
          entry.proof = proof; this.chatReceiveRetirements.add(entry); current();
          pending.chatOutputCommitted = true; pending.retainCommittedOutput?.();
          chatOutputReceiveForecast(begin.bodyBytes);
          if (!this.chatOutputReceiveAdmission || !Number.isSafeInteger(child.pid)) throw new Error("Chat receive awaits real Main host RAM admission.");
          entry.lease = await this.chatOutputReceiveAdmission(begin, child.pid!, current);
          current(); entry.receiver = new AdmittedChatOutputReceive(begin, entry.receiveId, entry.lease, proof, current);
          entry.phase = "receiving";
          await sendControl("ready");
        } catch (error) {
          if (entry.phase === "complete") return;
          this.chatReceiveFailure(entry, error);
          void sendControl("denied").catch(denial => this.emit("diagnostic", messageFromError(denial)));
        }
      })();
      return;
    }
    const entry = this.chatReceives.get(row.requestId);
    if (!entry || (sourceChild ?? this.child) !== entry.child || row.receiveId !== entry.receiveId)
      throw new Error("Chat receive body has another exact issued source.");
    if (entry.phase === "failed") {
      if (row.phase === "end") this.chatReceives.delete(row.requestId);
      return;
    }
    if (entry.phase !== "receiving" || !entry.receiver) { this.chatReceiveFailure(entry, new Error("Chat body arrived before its actual RAM/source admission.")); return; }
    try {
      const received = entry.receiver.consume(row);
      if (!received.complete) return;
      const pending = this.pending.get(entry.begin.requestId);
      if (pending !== entry.pending) throw new Error("Chat terminal body lost its original pending request.");
      entry.phase = "complete"; this.chatReceives.delete(row.requestId);
      this.receivedChatOutputs.set(chatOutputDeliveryKey(entry.begin.delivery), entry);
      this.chatOutputSources.set(received.result as object, received.source);
      this.pending.delete(entry.begin.requestId); pending.cleanup();
      pending.resolve(pending.method === "chat_result_delivery" ? {
        ...entry.begin.delivery, format: "omni-chat-result-delivery-ack", result: received.result,
      } : received.result);
    } catch (error) {
      this.chatReceiveFailure(entry, error);
      if (row.phase === "end") this.chatReceives.delete(row.requestId);
    }
  }

  /** Private parsed-object identity, not a caller-supplied target or callback. */
  chatOutputReceiveSource(brainId: string, result: unknown): ChatOutputReceiveSource {
    if (!result || typeof result !== "object") throw new Error("Chat source requires its actual parsed result object.");
    const source = this.chatOutputSources.get(result);
    if (!(source instanceof ChatOutputReceiveSource) || source.target.brainId !== brainId)
      throw new Error("This result has no actual same-brain admitted receive source.");
    source.requireResult(result); return source;
  }

  /** Only the actual last expected sink-copy boundary can end this promise. */
  async endChatOutputReceive(delivery: Readonly<ChatOutputDelivery>): Promise<void> {
    const target = checkedChatOutputDelivery(delivery), entry = this.receivedChatOutputs.get(chatOutputDeliveryKey(target));
    if (!entry?.receiver || entry.phase !== "complete") throw new Error("Chat output has no actual completed receive custody to retire.");
    await this.retireChatReceive(entry);
  }

  /** Caller has unwound its failed copy frame; this sends no Worker receipt. */
  async retireFailedChatOutputReceive(delivery: Readonly<ChatOutputDelivery>): Promise<boolean> {
    const target = checkedChatOutputDelivery(delivery), key = chatOutputDeliveryKey(target);
    const entries = new Set([...this.chatReceiveRetirements].filter(entry => chatOutputDeliveryKey(entry.begin.delivery) === key));
    const completed = this.receivedChatOutputs.get(key);
    if (completed) entries.add(completed);
    if (!entries.size) return false;
    for (const entry of entries) await this.retireChatReceive(entry);
    return true;
  }

  /** Only after the actual Main no-future-copy boundary, not merely Worker ACK. */
  async endIdleOutputReceive(delivery: IdleOutputDelivery): Promise<void> {
    const target = checkedIdleOutputDelivery(delivery), key = idleDeliveryKey(target), entry = this.receivedIdleOutputs.get(key);
    if (!entry?.receiver || entry.phase !== "complete") throw new Error("Idle output has no actual completed receive custody to retire.");
    await entry.receiver.endAllocationPhase();
    if (this.receivedIdleOutputs.get(key) === entry) this.receivedIdleOutputs.delete(key);
  }

  /** Previous private projection frame has unwound; Worker custody is untouched. */
  async retireFailedIdleOutputReceive(delivery: IdleOutputDelivery): Promise<boolean> {
    const target = checkedIdleOutputDelivery(delivery);
    if (!this.receivedIdleOutputs.has(idleDeliveryKey(target))) return false;
    await this.endIdleOutputReceive(target); return true;
  }

  private consumeLine(line: string, sourceChild?: ChildProcessWithoutNullStreams): void {
    let message: unknown;
    try {
      message = JSON.parse(line);
    } catch {
      for (const entry of this.chatReceives.values()) if (entry.child === (sourceChild ?? this.child) && entry.phase === "receiving")
        this.chatReceiveFailure(entry, new Error("Chat receive encountered an invalid bounded protocol frame."));
      for (const entry of this.idleReceives.values()) if (entry.child === (sourceChild ?? this.child) && entry.phase === "receiving")
        this.idleReceiveFailure(entry, new Error("Idle receive encountered an invalid bounded protocol frame."));
      const privateRamResponse = line.includes("reviewKey") || line.includes("omni-chat-output-ram-source-ack") ||
        line.includes("omni-best-work-checkpoint-ram-source-ack") || [...this.pending.values()].some(pending =>
          pending.child === (sourceChild ?? this.child) && (pending.method === "chat_output_ram_source" || pending.method === "best_work_checkpoint_ram_source"));
      this.recentStderr.push(privateRamResponse ? "Ignored malformed private reply RAM-source acknowledgement (content withheld)." :
        `Ignored non-JSON stdout: ${line.slice(0, 500)}`);
      this.recentStderr = this.recentStderr.slice(-12);
      return;
    }
    if (typeof message !== "object" || message === null) return;
    const record = message as Partial<JsonRpcResponse & JsonRpcNotification>;
    if (record.jsonrpc !== "2.0") return;
    if (record.method === CHAT_OUTPUT_RECEIVE_METHOD) {
      try { this.consumeChatOutputFrame(record.params, sourceChild); }
      catch (error) { this.emit("diagnostic", `Chat receive refused a foreign/malformed frame: ${messageFromError(error)}`); }
      return;
    }
    if (record.method === IDLE_OUTPUT_RECEIVE_METHOD) {
      try { this.consumeIdleOutputFrame(record.params, sourceChild); }
      catch (error) { this.emit("diagnostic", `Idle receive refused a foreign/malformed frame: ${messageFromError(error)}`); }
      return;
    }
    if (typeof record.id === "string") {
      const discardedChat = this.chatReceives.get(record.id);
      if (discardedChat?.phase === "failed" && record.error) { this.chatReceives.delete(record.id); return; }
      const discardedReceive = this.idleReceives.get(record.id);
      if (discardedReceive?.phase === "failed" && record.error) {
        this.idleReceives.delete(record.id); return;
      }
      const pending = this.pending.get(record.id);
      if (!pending) return;
      const chatReceive = this.chatReceives.get(record.id);
      if (chatReceive) {
        this.chatReceiveFailure(chatReceive, new Error(record.error?.message ?? "Chat body bypassed its admitted framed transport."));
        this.chatReceives.delete(record.id); return;
      }
      if (!record.error && record.result && typeof record.result === "object" &&
          ("chatDelivery" in record.result || (record.result as Record<string, unknown>).format === "omni-chat-result-delivery-ack")) {
        pending.reject(new Error("Custodied chat output arrived without actual source/host receive admission."));
        this.pending.delete(record.id); pending.cleanup(); return;
      }
      const receive = this.idleReceives.get(record.id);
      if (receive && record.error) {
        this.idleReceiveFailure(receive, new Error(record.error.message ?? "Idle wire retained its original result."));
        this.idleReceives.delete(record.id); return;
      }
      if (!record.error && pending.method === "idle_cycle" && record.result && typeof record.result === "object" &&
          "idleDelivery" in record.result) {
        // Custodied output must use its admitted byte transport even when it
        // happens to fit the unrelated ordinary-line maximum.
        pending.reject(new Error("Custodied idle output arrived without actual host receive admission."));
        this.pending.delete(record.id); pending.cleanup(); return;
      }
      if (record.error?.code === CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE) {
        try {
          const child = sourceChild ?? this.child, data = record.error.data;
          if (this.workerRole !== "neural" || !child || this.child !== child || pending.child !== child || pending.method !== "resume_chat" ||
              !(pending.chatOutputReceive instanceof ChatOutputReceiveExpectation) || !data || typeof data !== "object" || Array.isArray(data) ||
              Object.keys(data).join(",") !== "chatOutputSavedOriginRefusal")
            throw new Error("Saved-origin refusal is not its actual private pending resume.");
          let consuming = true;
          try {
            CHAT_OUTPUT_SAVED_REJECTION.run({ expectation: pending.chatOutputReceive, child, rawId: record.id, method: pending.method,
              requireCurrent: () => {
                if (!consuming || this.pending.get(record.id!) !== pending || this.child !== child || child.killed || child.exitCode !== null ||
                    !child.stdin.writable || this.chatReceives.has(record.id!) || pending.chatOutputCommitted || pending.chatOutputOrCommitObserved)
                  throw new Error("Saved-origin refusal lost its exact settled pre-output response boundary.");
              } }, () => pending.chatOutputReceive!.noteSavedOriginRefusal(
                (data as Record<string, unknown>).chatOutputSavedOriginRefusal, record.id!, pending.method, child));
          } finally { consuming = false; }
          // The private nonce/source disposition belongs to Main, not to
          // renderer-visible diagnostics or backend error consumers.
          record.error = { code: record.error.code, message: record.error.message };
        } catch (error) {
          this.pending.delete(record.id); pending.cleanup();
          pending.reject(new EngineRequestError(`Saved-origin refusal identity refused: ${messageFromError(error)}`,
            CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE));
          return;
        }
      }
      const pressure = record.error?.data && typeof record.error.data === "object" && !Array.isArray(record.error.data)
        ? record.error.data as Record<string, unknown> : undefined;
      if (pressure?.chatFinalizationPending === true || pressure?.chatOutputSourcePending === true) {
        try {
          const child = sourceChild ?? this.child;
          if (record.error?.code !== -32021 || !child || pending.child !== child || this.child !== child ||
              !(pending.chatOutputReceive instanceof ChatOutputReceiveExpectation))
            throw new Error("Retained chat output is not correlated with its original Main-owned request.");
          pending.chatOutputReceive.noteOutputPending(pressure, record.id, pending.method, child);
        } catch (error) {
          this.pending.delete(record.id); pending.cleanup();
          pending.reject(new EngineRequestError(`Chat output continuation identity refused: ${messageFromError(error)}`, -32021));
          return;
        }
      }
      this.pending.delete(record.id);
      pending.cleanup();
      if (record.error) {
        const message =
          typeof record.error.message === "string"
            ? record.error.message
            : "The Python worker returned an error.";
        const traceback = workerTraceback(record.error.data);
        pending.reject(new EngineRequestError(
          traceback
            ? `${message}\nWorker traceback:\n${traceback}`
            : message,
          typeof record.error.code === "number" && Number.isFinite(record.error.code)
            ? record.error.code
            : undefined,
          record.error.data
        ));
      } else {
        pending.resolve(record.result);
      }
      return;
    }
    if (record.method === "event") {
      const event =
        typeof record.params === "object" && record.params !== null
          ? (record.params as EngineEvent)
          : ({ type: "worker-event", data: record.params } satisfies EngineEvent);
      if (event.type === "idle-speech-start" && event.data && typeof event.data === "object") {
        const data = event.data as Record<string, unknown>, pending = typeof data.requestId === "string" ? this.pending.get(data.requestId) : undefined;
        if (pending?.method === "idle_cycle" && pending.child === (sourceChild ?? this.child) && pending.brainId === event.brainId &&
            typeof data.jobId === "string" && /^[a-f0-9]{32}$/.test(data.jobId) && event.streamId === data.jobId && data.promptFree === true &&
            (pending.idleSpeechJobId === undefined || pending.idleSpeechJobId === data.jobId)) pending.idleSpeechJobId = data.jobId;
      }
      if (this.handleCodecRuntimeEvent(event)) return;
      const emittedVisibleOutput = (event.type === "chat-token" || event.type === "chat-ponder-self-report") &&
        typeof event.data === "object" && event.data !== null &&
        typeof (event.data as Record<string, unknown>).delta === "string" &&
        (event.data as Record<string, unknown>).delta !== "";
      const completedReply = event.type === "chat-phase" &&
        typeof event.data === "object" && event.data !== null &&
        (event.data as Record<string, unknown>).phase === "reply-complete-learning";
      if (
        typeof event.streamId === "string" && event.streamId &&
        (emittedVisibleOutput || completedReply)
      ) {
        for (const pending of this.pending.values()) {
          if (pending.child === this.child && pending.chatStreamId === event.streamId) {
            pending.chatOutputOrCommitObserved = true;
          }
        }
      }
      this.emit("event", event);
    }
  }

  private handleCodecRuntimeEvent(event: EngineEvent): boolean {
    const data = event.data && typeof event.data === "object" && !Array.isArray(event.data)
      ? event.data as Record<string, unknown> : undefined;
    const key = (requestId: string, actionId: string) => `${requestId}:${actionId}`;
    if (event.type === "inline-imagination-started" && data && typeof data.requestId === "string" &&
        typeof event.actionId === "string" && /^[a-f0-9]{32}$/.test(event.actionId) && this.child) {
      const pending = this.pending.get(data.requestId);
      const owner = pending?.codecOwner;
      if (pending?.child === this.child && owner && owner.brainId === event.brainId &&
          owner.streamId === event.streamId && pending.chatStreamId === event.streamId) {
        this.inlineCodecOwners.set(key(data.requestId, event.actionId), {
          owner: { ...owner, jobId: "", actionId: event.actionId }, controller: new AbortController(), child: this.child
        });
      }
    }
    if (event.type === "inline-imagination-finished" || event.type === "inline-imagination-cancelled") {
      for (const [entryKey, entry] of this.inlineCodecOwners) {
        if (entry.owner.brainId === event.brainId && entry.owner.streamId === event.streamId && entry.owner.actionId === event.actionId &&
            (event.type === "inline-imagination-cancelled" || data?.requestId === entry.owner.requestId)) {
          entry.controller.abort(new Error("This exact inline codec owner ended."));
          this.inlineCodecOwners.delete(entryKey);
        }
      }
    }
    if (event.type === "codec-runtime-released") {
      const owner = codecRuntimeChallenge({ ...data, purpose: "decode-video" });
      if (owner) {
        this.codecBridge.release(owner.challengeId, owner);
        this.pending.get(owner.requestId)?.codecChallenges?.delete(owner.challengeId);
      }
      return true;
    }
    if (event.type !== "codec-runtime-needed") return false;
    const challenge = codecRuntimeChallenge(data);
    const pending = challenge ? this.pending.get(challenge.requestId) : undefined;
    const direct = challenge && pending && pending.child === this.child && pending.codecOwner && sameCodecOwner(pending.codecOwner, challenge);
    const inline = challenge ? this.inlineCodecOwners.get(key(challenge.requestId, challenge.actionId)) : undefined;
    if (!challenge || !this.child || challenge.brainId !== (event.brainId ?? "") || challenge.jobId !== (event.jobId ?? "") ||
        challenge.streamId !== (event.streamId ?? "") || challenge.actionId !== (event.actionId ?? "") ||
        (!direct && (!inline || inline.child !== this.child || !sameCodecOwner(inline.owner, challenge)))) {
      this.emit("diagnostic", "Refused an unowned or malformed worker codec challenge.");
      return true;
    }
    if (direct) pending?.codecChallenges?.add(challenge.challengeId);
    const signal = direct ? pending?.codecSignal ?? new AbortController().signal : inline!.controller.signal;
    try {
      this.codecBridge.accept(challenge, signal, async (receipt) => {
        if (receipt.outcome === "ready" && !this.options.videoRuntimeCacheRoot) throw new Error("Codec setup has no fixed main-owned cache root.");
        const ack = await this.rawRequest("resolve_codec_runtime", receipt as unknown as Record<string, unknown>, 10_000, undefined, true) as Record<string, unknown>;
        if (ack.acknowledged !== true || ack.challengeId !== challenge.challengeId) throw new Error("Worker codec receipt acknowledgement is invalid.");
      }, (progress) => this.emit("event", {
        type: "video-runtime-setup", brainId: challenge.brainId, jobId: challenge.jobId,
        streamId: challenge.streamId, actionId: challenge.actionId, message: progress.message,
        data: { ...progress, setupOnly: true, requestId: challenge.requestId, challengeId: challenge.challengeId }
      } satisfies EngineEvent));
    } catch (error) { this.emit("diagnostic", `Codec challenge failed: ${messageFromError(error)}`); }
    return true;
  }

  private signalCooperativeCancellation(
    child: ChildProcessWithoutNullStreams
  ): boolean {
    const pid = child.pid;
    if (!pid) return false;
    const signal = (
      process.platform === "win32" ? "SIGBREAK" : "SIGUSR1"
    ) as NodeJS.Signals;
    try {
      (this.options.sendSignal ?? ((target, value) => process.kill(target, value)))(
        pid,
        signal
      );
      return true;
    } catch {
      return false;
    }
  }

  private async rawRequest(
    method: string,
    params: Record<string, unknown>,
    timeoutMs: number,
    signal?: AbortSignal,
    control = false,
    idleRequestId?: string,
    chatOutputReceive?: ChatOutputReceiveExpectation,
    unlearningSourceAdmission?: UnlearningSourceAdmission
  ): Promise<unknown> {
    const child = this.child;
    if (!child || child.killed || child.exitCode !== null || !child.stdin.writable) {
      return Promise.reject(new Error("Python worker is unavailable."));
    }
    if (signal?.aborted) {
      return Promise.reject(new Error(`Worker request "${method}" was cancelled.`));
    }
    // Keep controls independent of settings I/O: they must still Stop/Steer an
    // active request. Each new operation snapshots installation policy only at
    // dispatch. It is not an RPC argument a model or plugin can override.
    let acceleration = true;
    if (!control && method !== "health" && method !== "shutdown" && this.options.readAccelerationEnabled) {
      try { acceleration = await this.options.readAccelerationEnabled() === true; }
      catch (error) {
        // Unreadable settings cannot turn an explicit Off into On, or make
        // ordinary generation unavailable. The stored choice is not altered.
        acceleration = false;
        this.emit("diagnostic", `Acceleration preference unavailable; using the baseline path: ${messageFromError(error)}`);
      }
    }
    if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable || signal?.aborted)
      throw new Error(`Worker request "${method}" lost its worker or was cancelled before dispatch.`);
    if (Object.hasOwn(params, "__unlearningOperationToken")) throw new Error("Reserved cleanup authority cannot be supplied as request data.");
    if (unlearningSourceAdmission) {
      params = await privateUnlearningTransportParameters(unlearningSourceAdmission, child, method, params);
      if (this.child !== child || child.killed || child.exitCode !== null || signal?.aborted) throw new Error("Source cleanup lost its actual worker before transport.");
    }
    if (idleRequestId !== undefined && (method !== "idle_cycle" || control ||
        this.activeRequest?.requestId !== idleRequestId || this.activeRequest.method !== method ||
        !this.activeRequest.dispatched || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(idleRequestId))) {
      return Promise.reject(new Error("Idle dispatch lost its exact main-owned request identity."));
    }
    const id = idleRequestId ?? randomUUID();
    if (this.pending.has(id)) return Promise.reject(new Error("Worker request identity is already in use."));
    let chatDelivery: Readonly<ChatOutputDelivery> | undefined;
    let chatResume: Readonly<ChatOutputResume> | undefined;
    let nativeContinuationTarget: Readonly<InheritedImaginationContinuationRequest> | undefined;
    try {
      if (method === "continue_inherited_imagination") nativeContinuationTarget = checkedInheritedImaginationContinuation(params);
      if (method === "chat_result_delivery") chatDelivery = checkedChatOutputDelivery(
        Object.fromEntries(Object.entries(params).filter(([key]) => key !== "storagePath")));
      if (method === "chat_output_resume") chatResume = checkedChatOutputResume(params);
      if (chatOutputReceive !== undefined) {
        if (!(chatOutputReceive instanceof ChatOutputReceiveExpectation)) throw new Error("Chat receive expectation is not an actual Main-issued owner.");
        if (["chat", "resume_chat", "resume_inherited_chat"].includes(method))
          chatOutputReceive.bindRequest(id, method as "chat" | "resume_chat" | "resume_inherited_chat", child);
        else if (method === "chat_result_delivery" && chatDelivery) chatOutputReceive.bindRetryRequest(id, child, chatDelivery);
        else if (method === "chat_output_resume" && chatResume) chatOutputReceive.bindResumeRequest(id, child, chatResume);
        else throw new Error("This RPC cannot acquire committed chat result ownership.");
      } else if (method === "chat_result_delivery" || method === "chat_output_resume") throw new Error("Chat retry requires its original Main receive expectation.");
      if (chatOutputReceive?.needsSavedOriginPreparation() && ["resume_chat", "resume_inherited_chat"].includes(method)) {
        await chatOutputReceive.prepareSavedOriginBeforeWrite(child);
        if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable)
          throw new Error("Saved chat origin lost its actual Worker before transport dispatch.");
        if (signal?.aborted) throw new Error(`Worker request "${method}" was cancelled before saved-origin dispatch.`);
      }
    } catch (error) { return Promise.reject(error); }
    const loadedMetadata = method === "weight_inspect" || method === "native_operation_auto_prepare" ||
      method === "idle_speech_saved_presentation" || method === "idle_speech_result_delivery" || method === "idle_speech_result_receipt" ||
      method === "chat_result_delivery" || method === "chat_result_delivery_receipt" || method === "acknowledge_inherited_imagination" || method === "chat_output_resume" ||
      method === "chat_output_ram_source" || method === "chat_output_review_ram" || BEST_WORK_CHECKPOINT_RAM_METHODS.has(method) ||
      method === "prepare_inherited_imagination_discard" || method === "discard_inherited_imagination_data" ||
      method === "native_operation_auto_release_stopped" || method === "hardware_topology" && params.measure !== true &&
      typeof params.brainId === "string" && typeof params.storagePath === "string";
    return new Promise((resolveRequest, rejectRequest) => {
      let cancellationTimeout: NodeJS.Timeout | undefined;
      const timeout = timeoutMs === ENGINE_REQUEST_NO_DEADLINE
        ? undefined
        : setTimeout(() => {
            const pending = this.pending.get(id);
            if (!pending) return;
            this.pending.delete(id);
            pending.cleanup();
            pending.reject(new Error(`Worker request "${method}" timed out.`));
            // A missing artifact-control receipt is not authority to kill the
            // neural transaction or replace the worker owning a saved reply.
            if (!control && !loadedMetadata) void this.terminateChild();
          }, timeoutMs);
      const abort = (): void => {
        const pending = this.pending.get(id);
        if (!pending || pending.cancelRequested) return;
        pending.cancelRequested = true;
        if (timeout) clearTimeout(timeout);
        const forceAfterGrace = (): void => {
          const current = this.pending.get(id);
          if (!current) return;
          this.pending.delete(id);
          current.cleanup();
          void this.terminateChild(true).then(
            () => current.reject(
              new Error(`Worker request "${method}" was cancelled.`)
            ),
            (error: unknown) => current.reject(
              new Error(
                `Worker request "${method}" cancellation was not acknowledged: ${messageFromError(error)}`
              )
            )
          );
        };
        if (control && method === "enqueue_live_observation" && params.operation === "weight_inspect") {
          // Cancel only this read's queued slot. A tool Stop must never signal
          // or restart the containing generation, which owns different work.
          void this.rawRequest("cancel_weight_inspection", {
            brainId: params.brainId, streamId: params.streamId, requestId: id
          }, 10_000, undefined, true).catch(error => this.emit("diagnostic", `Weight inspection cancellation failed: ${messageFromError(error)}`));
          cancellationTimeout = setTimeout(() => {
            const original = this.pending.get(id);
            if (!original) return;
            this.pending.delete(id); original.cleanup();
            original.reject(new Error("Weight inspection was cancelled; its read-only native slot may still be draining."));
          }, COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (method === "weight_program" || method === "weight_clear_context" || method.startsWith("weight_unlearning_")) {
          // These private same-brain checks have their own scoped read/clear
          // boundary. Stop must not kill the warm owner, discard unrelated
          // learning, or start a replacement after a slow unwind.
          if (!this.signalCooperativeCancellation(child)) this.emit("diagnostic",
            "Private weight programming cancellation awaits its current loaded boundary.");
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Private weight programming is still settling; the warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (loadedMetadata || pending.chatOutputCommitted) {
          // A discarded review or an already-authorized FILE cleanup is not
          // permission to kill the warm neural owner. Drain its original reply;
          // only preparations are rejected afterward, never a completed fate.
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Loaded-owner metadata is still draining; the warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (method === "native_operation_auto_arm") {
          const brainId = typeof params.brainId === "string" ? params.brainId : "";
          const operationId = typeof params.operationId === "string" ? params.operationId : "";
          if (brainId && operationId) void this.rawRequest("native_operation_auto_stop", { brainId, operationId,
            ...(typeof params.storagePath === "string" ? { storagePath: params.storagePath } : {}) }, 10_000, undefined, true)
            .catch(error => this.emit("diagnostic", `Exact native operation Auto Stop failed: ${messageFromError(error)}`));
          else this.emit("diagnostic", "Native operation Auto cancellation lacked its main-owned operation identity.");
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Native operation Auto Arm is settling its exact Stop boundary; the warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (method === "cached_decoder_execution_prepare") {
          // Preparation only returns metadata for a possible later human
          // review. Drain its terminal response, then let the main caller
          // discard it; cancellation is never authority to replace the loaded
          // neural owner.
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Cached decoder preparation is still draining; the warm worker was not terminated."),
          COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (method === "cached_decoder_execution_arm") {
          // Arm owns one main-seeded future operation identity. Stop only that
          // operation, including the worker's queued-ID race, and never signal,
          // kill or restart the warm worker.
          const brainId = typeof params.brainId === "string" ? params.brainId : "";
          const operationId = typeof params.operationId === "string" ? params.operationId : "";
          if (brainId && operationId) {
            void this.rawRequest("cached_decoder_execution_stop", {
              brainId, operationId,
              ...(typeof params.storagePath === "string" ? { storagePath: params.storagePath } : {})
            }, 10_000, undefined, true).catch((error: unknown) =>
              this.emit("diagnostic", `Exact cached decoder Stop failed: ${messageFromError(error)}`));
          } else {
            this.emit("diagnostic", "Cached decoder cancellation lacked its exact main-owned operation identity.");
          }
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Cached decoder arm is still settling its exact Stop boundary; the warm worker was not terminated."),
          COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (method === "decoder_execution_calibrate") {
          // Calibration has its own exact operation event and bytes-only
          // control handler. Never turn a slow cancellation into authority to
          // terminate or replace the warm neural worker.
          const brainId = typeof params.brainId === "string" ? params.brainId : "";
          const operationId = typeof params.operationId === "string" ? params.operationId : "";
          if (brainId && operationId) {
            void this.rawRequest("decoder_execution_stop", {
              brainId, operationId,
              ...(typeof params.storagePath === "string" ? { storagePath: params.storagePath } : {})
            }, 10_000, undefined, true).catch((error: unknown) =>
              this.emit("diagnostic", `Exact decoder calibration Stop failed: ${messageFromError(error)}`));
          } else {
            this.emit("diagnostic", "Decoder calibration cancellation lacked its exact main-owned operation identity.");
          }
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Decoder calibration is still settling its exact Stop boundary; the warm worker was not terminated."),
          COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (method === "admit_app_observation" || method === "teach_fact") {
          // Native read/decode has an exact active-request cancellation flag.
          // Once ordinary mutation starts its atomic save must settle; a slow
          // disk or codec unwind is never authority to kill this warm owner.
          if (pending.codecChallenges?.size) this.codecBridge.cancel(owner => owner.requestId === id);
          const operation = method === "teach_fact" ? "Teach" : "App observation";
          if (!this.signalCooperativeCancellation(child)) this.emit("diagnostic", `${operation} cancellation signal was unavailable; its current save boundary remains owned.`);
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            `${operation} is still settling its read/save boundary; the warm worker was not terminated.`), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (method === "continue_inherited_imagination") {
          // This already-started original operation may be publishing its
          // Parent/artifact. Stop names its exact owner; it never replaces
          // the loaded brain or retries generation on another worker.
          const target = nativeContinuationTarget;
          if (!target) {
            this.emit("diagnostic", "Retained media Stop has no original validated request target; its worker was not terminated.");
            return;
          }
          this.codecBridge.cancel(owner => owner.brainId === target.brainId &&
            owner.streamId === target.streamId && owner.actionId === target.neuralActionId);
          void this.rawRequest("cancel_inline_generation", { brainId: target.brainId,
            streamId: target.streamId, neuralActionId: target.neuralActionId }, 10_000, undefined, true)
            .catch((error: unknown) => this.emit("diagnostic", `Exact retained media Stop failed: ${messageFromError(error)}`));
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "The original media operation is still settling Stop; its warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        const inline = pending.codecOwner?.actionId
          ? [...this.inlineCodecOwners.values()].find((entry) => entry.child === child &&
            entry.owner.brainId === pending.codecOwner?.brainId && entry.owner.actionId === pending.codecOwner?.actionId)
          : undefined;
        if (method === "generate_modality" && inline) {
          // A host job can claim a decode whose codec setup is still bound to
          // its original chat/action scope. Cancel that exact artifact, not the
          // current brain or the saved reply belonging to the retired text RPC.
          if (this.activeRequest?.method === method && this.activeRequest.brainId === inline.owner.brainId) {
            this.activeRequest.inlineScopeCancellationRequested = true;
          }
          this.codecBridge.cancel((owner) => sameCodecOwner(owner, inline.owner));
          void this.rawRequest("cancel_inline_generation", { brainId: inline.owner.brainId,
            streamId: inline.owner.streamId, neuralActionId: inline.owner.actionId }, 10_000, undefined, true)
            .catch((error: unknown) => this.emit("diagnostic", `Exact inline cancel control failed: ${messageFromError(error)}`));
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Exact inline artifact cleanup remains pending; its warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (pending.codecChallenges?.size) {
          // Setup is an out-of-band file operation, not a reason to terminate
          // the active neural writer. Its handler returns after actual unwind.
          this.codecBridge.cancel((owner) => owner.requestId === id);
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Owned codec setup cleanup remains pending; its warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (method === "idle_cycle" || method === "steer_idle_speech") {
          // Prompt-free cognition may already have changed the resident brain
          // before speech starts. Let its exact suspension/save boundary settle;
          // slow checkpoint I/O is not authority to discard that warm state.
          if (!this.signalCooperativeCancellation(child)) {
            this.emit("diagnostic", "Idle cognition cancellation signal was unavailable; its current save boundary remains owned.");
          }
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Idle cognition is still settling its suspension/save boundary; the warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if ((method === "generate_modality" || method === "generate_neural_speech") && pending.codecOwner) {
          // Strict flags-only control is portable and names the exact raw RPC,
          // brain, job and action. It cannot accidentally signal a sibling.
          void this.rawRequest("cancel_artifact_request", pending.codecOwner as unknown as Record<string, unknown>, 10_000, undefined, true)
            .catch((error: unknown) => this.emit("diagnostic", `Exact artifact cancel control failed: ${messageFromError(error)}`));
          cancellationTimeout = setTimeout(() => this.emit("diagnostic",
            "Exact neural artifact cancellation remains pending; the warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
          return;
        }
        if (
          COOPERATIVE_CANCEL_METHODS.has(method) &&
          this.signalCooperativeCancellation(child)
        ) {
          if (method === "generate_modality" || method === "generate_neural_speech") {
            cancellationTimeout = setTimeout(() => this.emit("diagnostic",
              "Exact neural artifact cancellation remains pending; the warm worker was not terminated."), COOPERATIVE_CANCEL_GRACE_MS);
            return;
          }
          const preOutputChat = method === "chat" &&
            Boolean(pending.chatStreamId) &&
            !pending.chatOutputOrCommitObserved;
          if (method === "load" || preOutputChat) {
            cancellationTimeout = setTimeout(() => {
              const current = this.pending.get(id);
              if (!current) return;
              if (preOutputChat && current.chatOutputOrCommitObserved) {
                // A token/phase arrived while cancellation was pending. Its
                // fast experience may be committing; retain the original
                // cooperative window and reconcile any durable receipt.
                cancellationTimeout = setTimeout(
                  forceAfterGrace,
                  COOPERATIVE_CANCEL_GRACE_MS - PRE_OUTPUT_CANCEL_GRACE_MS
                );
                return;
              }
              forceAfterGrace();
            }, PRE_OUTPUT_CANCEL_GRACE_MS);
          } else {
            cancellationTimeout = setTimeout(
              forceAfterGrace,
              COOPERATIVE_CANCEL_GRACE_MS
            );
          }
        } else {
          forceAfterGrace();
        }
      };
      const cleanup = (): void => {
        if (timeout) clearTimeout(timeout);
        if (cancellationTimeout) clearTimeout(cancellationTimeout);
        signal?.removeEventListener("abort", abort);
      };
      this.pending.set(id, {
        child,
        method,
        ...(chatDelivery ? { chatDelivery } : {}),
        ...(chatResume ? { chatOutputResume: chatResume } : {}),
        ...(chatOutputReceive ? { chatOutputReceive } : {}),
        retainCommittedOutput: () => { if (timeout) clearTimeout(timeout); if (cancellationTimeout) clearTimeout(cancellationTimeout); },
        ...(typeof params.brainId === "string" ? { brainId: params.brainId } : {}),
        ...(method === "idle_speech_result_delivery" ? { idleDelivery: checkedIdleOutputDelivery({
          format: params.format, version: params.version, brainId: params.brainId, originalRequestId: params.originalRequestId,
          jobId: params.jobId, resultSha256: params.resultSha256,
        }) } : {}),
        ...(!control ? { codecOwner: { requestId: id, brainId: typeof params.brainId === "string" ? params.brainId : "",
          jobId: typeof params.jobId === "string" ? params.jobId : "", streamId: typeof params.streamId === "string" ? params.streamId : "",
          actionId: typeof params.neuralActionId === "string" ? params.neuralActionId : "" }, codecSignal: signal, codecChallenges: new Set<string>() } : {}),
        ...(["chat", "resume_chat", "resume_inherited_chat"].includes(method) && typeof params.streamId === "string" && params.streamId
          ? { chatStreamId: params.streamId }
          : {}),
        resolve: resolveRequest,
        reject: rejectRequest,
        timeout,
        cleanup
      });
      signal?.addEventListener("abort", abort, { once: true });
      if (signal?.aborted) {
        abort();
        return;
      }
      let actualWriteStarted = false;
      const write = (savedOriginAttempt?: Readonly<ChatOutputSavedOriginAttempt>) => {
        const line = `${JSON.stringify({ jsonrpc: "2.0", id, method,
          ...(acceleration === false ? { accelerationEnabled: false } : {}),
          params: savedOriginAttempt ? { ...params, savedOriginAttempt } : params })}\n`;
        actualWriteStarted = true;
        return child.stdin.write(line, (error) => {
        if (!error) return;
        const pending = this.pending.get(id);
        if (!pending) return;
        this.pending.delete(id);
        pending.cleanup();
        pending.reject(error);
        });
      };
      try {
        if (chatOutputReceive && ["resume_chat", "resume_inherited_chat"].includes(method)) {
          let writing = true;
          try {
            CHAT_OUTPUT_SAVED_DISPATCH.run({ expectation: chatOutputReceive, child, rawId: id, method,
              requireCurrent: () => {
                const pending = this.pending.get(id);
                if (!writing || this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable ||
                    pending?.child !== child || pending.method !== method || pending.chatOutputReceive !== chatOutputReceive)
                    throw new Error("Saved chat origin lost its actual pending Main RPC dispatch.");
              }, requireBeforeWrite: () => {
                if (actualWriteStarted) throw new Error("Saved chat origin cannot declare a transport write unattempted after it began.");
              } }, () => {
                let attempt: Readonly<ChatOutputSavedOriginAttempt> | undefined;
                try {
                  chatOutputReceive.bindSavedOriginAtWrite(id, method, child);
                  attempt = chatOutputReceive.savedOriginDispatchParameters(id, method, child);
                  return write(attempt);
                } catch (error) {
                  if (!actualWriteStarted) chatOutputReceive.noteSavedOriginNotWritten(id, method, child);
                  throw error;
                }
              });
          } finally { writing = false; }
        } else write();
      } catch (error) {
        // A source/pre-write refusal has no future Worker response to retire
        // this transport registration. Preserve source custody separately;
        // withdraw only this exact pending RPC and its timeout/listeners.
        const pending = this.pending.get(id);
        if (pending?.child === child) {
          this.pending.delete(id); pending.cleanup();
          pending.reject(error instanceof Error ? error : new Error(String(error)));
        }
      }
    });
  }

  /**
   * Reserve one turn in the worker's FIFO protocol loop.
   *
   * The Python worker intentionally executes one neural mutation at a time.
   * Previously Electron still wrote concurrent RPC lines and started every
   * deadline immediately. A harmless 30-second workspace read queued behind a
   * long dataset update could therefore time out before Python had even read
   * it, killing the healthy worker and pausing training at its last cursor.
   *
   * Mirror the worker's serial contract here. Deadlines now begin only after
   * an entry owns the execution turn. A queued request can be cancelled
   * without interrupting the active neural transaction; cancellation after
   * dispatch retains the existing fail-closed worker restart semantics.
   */
  private reserveRequestTurn(signal?: AbortSignal): RequestQueueEntry {
    const predecessor = this.requestQueueTail.catch(() => undefined);
    let release = (): void => undefined;
    const barrier = new Promise<void>((resolveBarrier) => {
      release = resolveBarrier;
    });
    const tail = predecessor.then(() => barrier);
    this.requestQueueTail = tail;

    const ready = signal
      ? new Promise<void>((resolveReady, rejectReady) => {
          let settled = false;
          const finish = (error?: Error): void => {
            if (settled) return;
            settled = true;
            signal.removeEventListener("abort", onAbort);
            if (error) rejectReady(error);
            else resolveReady();
          };
          const onAbort = (): void => {
            const reason = signal.reason;
            finish(
              reason instanceof Error
                ? reason
                : new Error(`Worker request was cancelled while queued.`)
            );
          };
          signal.addEventListener("abort", onAbort, { once: true });
          void predecessor.then(() => finish());
          if (signal.aborted) onAbort();
        })
      : predecessor;

    return {
      ready,
      release: () => {
        release();
        void tail.then(() => {
          if (this.requestQueueTail === tail) {
            this.requestQueueTail = Promise.resolve();
          }
        });
      }
    };
  }

  async request<T>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = 120_000,
    signal?: AbortSignal,
    priority: EngineRequestPriority = "foreground",
    context?: EngineRequestContext
  ): Promise<T> {
    if (Object.prototype.hasOwnProperty.call(params, "trustedBackendExtensions")) throw new Error("Native backend extensions are reserved for the trusted main host.");
    if (["chat_output_resume", "chat_output_ram_source", "chat_output_review_ram"].includes(method) || BEST_WORK_CHECKPOINT_RAM_METHODS.has(method))
      throw new Error("Retained chat output must use its exact already-loaded Main owner; generic request cannot start or replace it.");
    if (HOST_COMPUTE_SCOPE.getStore() === this) throw new Error("Native ingestion/inference cannot re-enter an owned local teacher host-compute slot; release it first.");
    if (method === "configure_video_runtime" || method === "resolve_codec_runtime" || method === "cancel_artifact_request") {
      throw new Error("Video runtime configuration is an internal verified-main operation.");
    }
    if (
      (method === "query_whole_brain" || method === "query_substrate" || method === "query_cortex" || method === "query_concept_id_view" || method === "stage_ultra_complete_rebind" || SPARSE_COMMITTED_METHODS.has(method) || method === "cancel") &&
      this.workerRole === "neural"
    ) {
      if (this.hostComputeReservations.size) await waitHostComputePredecessors([...this.hostComputeReservations].map(entry => entry.settled), signal);
      // Brain Map reads run in their own supervised process. A cold index
      // backfill or wide cursor traversal can be cancelled independently and
      // can never occupy, restart, or queue behind the transactional writer.
      return this.inspectionSupervisor().request<T>(
        method,
        params,
        timeoutMs,
        signal,
        priority,
        context
      );
    }
    if (
      priority === "background" &&
      [...this.requestReservations].some((entry) => !entry.cancelled)
    ) {
      throw new BackgroundRequestDeferredError(method);
    }
    const reservation = this.createRequestReservation(
      method,
      params,
      priority,
      signal,
      context
    );
    const requestSignal = reservation.controller.signal;
    const precedingHosts: Promise<void>[] = [];
    for (const entry of this.requestReservations) {
      if (entry === reservation) break;
      if (this.hostComputeReservations.has(entry)) precedingHosts.push(entry.settled);
    }
    try {
      await waitHostComputePredecessors(precedingHosts, requestSignal);
      if (requestSignal.aborted) {
        throw new Error(`Worker request "${method}" was cancelled.`);
      }
      if (priority === "foreground") await NATIVE_START_SCOPE.run(this, () => this.claimForegroundWorker());
      if (!(await NATIVE_START_SCOPE.run(this, () => this.start()))) throw new Error(this.lastError);
      // A background request can be waiting on the same cold worker startup
      // when foreground work arrives. Re-check ownership after startup before
      // either request enters the serial protocol queue.
      if (priority === "foreground") await NATIVE_START_SCOPE.run(this, () => this.claimForegroundWorker());
      if (requestSignal.aborted) {
        throw new Error(`Worker request "${method}" was cancelled.`);
      }
      if (reservation.cancelled) throw new BackgroundRequestDeferredError(method);
      for (;;) {
      await this.waitForInstanceDispatch(reservation);
      const turn = this.reserveRequestTurn(requestSignal);
      try {
        await turn.ready;
        if (requestSignal.aborted) {
          throw new Error(`Worker request "${method}" was cancelled.`);
        }
        if (reservation.cancelled) throw new BackgroundRequestDeferredError(method);
        // Unload may have arrived while this request was behind a chat.
        // Give up the serial slot before parking, so its Load/resume can run.
        if (this.instanceDispatchHeld(reservation)) continue;
        // The preceding reservation may have been actively cancelled, which
        // intentionally terminates the one serial worker. A different queued
        // request owns a different operation and must continue on a clean
        // replacement rather than fail with "worker unavailable".
        if (!(await NATIVE_START_SCOPE.run(this, () => this.start()))) throw new Error(this.lastError);
        if (requestSignal.aborted) {
          throw new Error(`Worker request "${method}" was cancelled.`);
        }
        this.activeRequest = reservation;
        reservation.queuePosition = undefined;
        reservation.queuedBehind = undefined;
        this.transitionActivity(reservation, "running");
        try {
          try {
            if (requestNeedsVideoRuntime(method, params)) {
              await this.prepareRequestedVideoRuntime(reservation, requestSignal);
            }
            // Optional background cognition may legitimately spend a long time
            // restoring or evaluating a large local brain. Its caller remains
            // single-flight, and foreground ownership explicitly preempts it;
            // a background wall clock must never restart an otherwise healthy
            // worker in a loop.
            const effectiveTimeoutMs = priority === "background"
              ? ENGINE_REQUEST_NO_DEADLINE
              : timeoutMs;
            await reservation.beforeDispatch?.();
            requestSignal.throwIfAborted();
            const preparedParams = this.prepareTrustedBackendParameters(method, params, requestSignal);
            const dispatchedParams = preparedParams instanceof Promise ? await preparedParams : preparedParams;
            requestSignal.throwIfAborted();
            reservation.dispatched = true;
            return (await this.rawRequest(
              method,
              dispatchedParams,
              effectiveTimeoutMs,
              requestSignal,
              false,
              method === "idle_cycle" ? reservation.requestId : undefined,
              reservation.chatOutputReceive
            )) as T;
          } catch (error) {
            // Foreground ownership deliberately terminates an active optional
            // cold load. Reclassify only that reservation; unrelated worker
            // exits and protocol errors must continue to surface normally.
            if (
              priority === "background" &&
              reservation.cancelled
            ) {
              throw new BackgroundRequestDeferredError(method);
            }
            throw error;
          }
        } finally {
          if (this.activeRequest === reservation) this.activeRequest = undefined;
        }
      } finally {
        turn.release();
      }
      }
    } catch (error) {
      if (requestSignal.aborted || reservation.cancelled) {
        if (error instanceof EngineRequestError && error.code === -32800 &&
            error.data && typeof error.data === "object" &&
            (error.data as Record<string, unknown>).codecRuntimeCancelled === true &&
            (error.data as Record<string, unknown>).safeBoundary === true) {
          reservation.codecSetupCancellationAcknowledged = true;
        }
        if (reservation.inlineScopeCancellationRequested && error instanceof EngineRequestError && error.code === -32800) {
          reservation.artifactCancellationAcknowledged = true;
        }
        if (error instanceof EngineRequestError && error.code === -32800 && error.data && typeof error.data === "object" &&
            (error.data as Record<string, unknown>).modalityCancelled === true && (error.data as Record<string, unknown>).safeBoundary === true) {
          reservation.artifactCancellationAcknowledged = true;
        }
        if (
          reservation.cancellationPhase === "running" &&
          reservation.dispatched &&
          !(error instanceof EngineRequestError && error.code === -32800) &&
          /(?:was cancelled|Python worker was stopped)/i.test(messageFromError(error))
        ) {
          // rawRequest reports cancellation only after terminateChild confirms
          // process close. Queued cancellation never enters rawRequest and must
          // not claim that the unrelated owner was terminated.
          reservation.workerTerminationAcknowledged = true;
        }
        this.transitionActivity(
          reservation,
          reservation.cancellationPhase === "running" &&
            !reservation.workerTerminationAcknowledged &&
            /not acknowledged/i.test(messageFromError(error))
            ? "failed"
            : "cancelled"
        );
      } else {
        this.transitionActivity(reservation, "failed");
      }
      throw error;
    } finally {
      if (reservation.state === "running") {
        this.transitionActivity(reservation, "complete");
      }
      this.finishRequestReservation(reservation);
    }
  }

  private async prepareRequestedVideoRuntime(
    reservation: RequestReservation,
    signal: AbortSignal,
    configure?: (params: Record<string, unknown>) => Promise<unknown>
  ): Promise<void> {
    if (!this.options.prepareVideoRuntime) return;
    const onProgress = (progress: VideoRuntimeProgress): void => {
      // Job owners already expose Stop through this same reservation/signal.
      // Setup bytes are not misreported as neural-generation progress.
      this.emit("event", {
        type: "video-runtime-setup",
        brainId: reservation.brainId,
        jobId: reservation.jobId,
        message: progress.message,
        data: progress
      } satisfies EngineEvent);
    };
    let prepared: PreparedVideoRuntime;
    try {
      prepared = await this.options.prepareVideoRuntime(signal, onProgress);
    } catch (error) {
      if (signal.aborted || !(error instanceof VideoRuntimeUnavailableError)) throw error;
      // An empty vetted catalog does not disable existing GIF/APNG/WAV paths,
      // masquerade as successful setup, or bypass a hash/license failure.
      this.emit("diagnostic", error.message);
      return;
    }
    if (signal.aborted) throw new Error("Video runtime setup was cancelled.");
    if (prepared.state === "external") return;
    if (!this.options.videoRuntimeCacheRoot || !prepared.artifactSha256 ||
        !prepared.binarySha256 || !prepared.binarySizeBytes || !prepared.target) {
      throw new Error("Video runtime preparation did not provide its verified binary identity.");
    }
    // Serialize this tiny RPC with the media request. It selects the verified
    // executable in an already-warm worker without restarting or loading it.
    const configuration = {
      executablePath: prepared.executablePath,
      artifactSha256: prepared.artifactSha256,
      binarySha256: prepared.binarySha256,
      binarySizeBytes: prepared.binarySizeBytes,
      target: prepared.target
    };
    if (configure) await configure(configuration);
    else await this.rawRequest("configure_video_runtime", configuration, ENGINE_REQUEST_NO_DEADLINE, signal);
  }

  /**
   * Preempt optional worker activity before a same-brain foreground caller
   * waits on a higher-level repository write lock. Without this early claim,
   * the caller cannot reach request() to trigger normal foreground ownership.
   */
  async claimForeground(_brainId?: string): Promise<void> {
    if (HOST_COMPUTE_SCOPE.getStore() === this) throw new Error("Release the local teacher host-compute slot before claiming native foreground work.");
    if (this.hostComputeReservations.size) await waitHostComputePredecessors([...this.hostComputeReservations].map(entry => entry.settled));
    await this.claimForegroundWorker();
  }

  /** Main-owned external compute shares native startup/dispatch ordering.
   * Never starts/loads/RPCs a model. Caller acquires its brain writer FIRST,
   * then releases this slot and that writer before native source ingestion. */
  async withHostCompute<T>(context: Pick<EngineRequestContext, "requestId" | "brainId" | "jobId" | "label">,
    signal: AbortSignal, operation: (signal: AbortSignal) => Promise<T>): Promise<T> {
    if (this.workerRole !== "neural" || HOST_COMPUTE_SCOPE.getStore() === this || this.stopping) throw new Error("A local teacher needs a nonreentrant current main runtime reservation.");
    signal.throwIfAborted();
    const preceding = [...this.requestReservations, ...(this.inspectionWorker?.requestReservations ?? [])].map(entry => entry.settled);
    const startups = [this.starting, this.terminating, this.inspectionWorker?.starting, this.inspectionWorker?.terminating].filter((entry): entry is Promise<boolean> | Promise<void> => !!entry);
    const reservation = this.createRequestReservation("local_teacher_compute", { brainId: context.brainId }, "foreground", signal,
      { ...context, owner: "training" }, true);
    const ownedSignal = reservation.controller.signal;
    let turn: RequestQueueEntry | undefined;
    try {
      await waitHostComputePredecessors([...preceding, ...startups], ownedSignal);
      turn = this.reserveRequestTurn(ownedSignal); await turn.ready; ownedSignal.throwIfAborted();
      if (this.stopping) throw new Error("Studio is shutting down; no local teacher was started.");
      this.activeRequest = reservation; reservation.dispatched = true;
      reservation.queuePosition = undefined; reservation.queuedBehind = undefined;
      this.transitionActivity(reservation, "running");
      const result = await HOST_COMPUTE_SCOPE.run(this, () => operation(ownedSignal));
      this.transitionActivity(reservation, "complete"); return result;
    } catch (error) {
      this.transitionActivity(reservation, ownedSignal.aborted ? "cancelled" : "failed"); throw error;
    } finally {
      if (this.activeRequest === reservation) this.activeRequest = undefined;
      turn?.release(); this.hostComputeReservations.delete(reservation); this.finishRequestReservation(reservation);
    }
  }

  /** Configure on the existing serial writer; live polls/stops read only the
   * already admitted byte ring on its metadata control lane. Never start,
   * Load, preempt or timeout-restart a neural worker for a graph observer. */
  async routerActivity(brainId: string, storagePath: string, query: RouterSpikeQuery): Promise<unknown> {
    const child = this.child;
    if (this.workerRole !== "neural" || !child || child.killed || child.exitCode !== null || !child.stdin.writable || this.starting || this.terminating)
      throw new Error("Router activity requires an already explicitly loaded native worker.");
    const params = { brainId, storagePath, query };
    if (query.epoch !== undefined) return await this.rawRequest("router_activity_control", params, 10_000, undefined, true);
    const reservation = this.createRequestReservation("router_activity", params, "background", undefined, {
      requestId: `router-capture-${randomUUID()}`, owner: "system", label: "Configuring exact LIF channel observation", brainId
    });
    const turn = this.reserveRequestTurn(reservation.controller.signal);
    try {
      await turn.ready; reservation.controller.signal.throwIfAborted();
      if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable || this.starting || this.terminating || this.instanceDispatchHeld(reservation))
        throw new Error("Router capture's loaded owner changed; no replacement was started.");
      this.activeRequest = reservation; reservation.dispatched = true;
      this.transitionActivity(reservation, "running");
      const value = await this.rawRequest("router_activity", params, 10_000, undefined, true);
      this.transitionActivity(reservation, "complete"); return value;
    } catch (error) {
      this.transitionActivity(reservation, "failed"); throw error;
    } finally {
      if (this.activeRequest === reservation) this.activeRequest = undefined;
      turn.release(); this.finishRequestReservation(reservation);
    }
  }

  /** Reviewed, same-brain private sampling; never re-enters an inline chat. */
  async sampleNativeMcp(approved: ApprovedNativeMcpSamplingInput, signal?: AbortSignal): Promise<NativeMcpSamplingResult> {
    if (this.workerRole !== "neural") throw new Error("Native MCP sampling requires the neural worker.");
    return performNativeMcpSampling({
      control: (method, params) => this.rawRequest(method, params, 10_000, undefined, true),
      runIdle: (owner) => this.request("mcp_sample", { ...owner }, ENGINE_REQUEST_NO_DEADLINE, undefined, "foreground", {
        requestId: `mcp-sample-${randomUUID()}`, owner: "system", label: "Reviewed native MCP sampling",
        brainId: owner.brainId
      })
    }, approved, signal);
  }

  /** Existing warm worker only; these methods still run on its serial writer,
   * never the flags-only stdin control reader. A queued observation cannot
   * spawn/replace a worker or implicitly Load an instance. Once dispatched the
   * native read phase can cancel cooperatively; any entered atomic save settles
   * before cancellation/Unload releases its owner. */
  private async loadedAppObservationRequest(method: "app_observation_frontier" | "admit_app_observation" | "sparse_substrate_apply" | "teach_fact",
    params: Record<string, unknown>, signal?: AbortSignal, beforeDispatch?: () => void): Promise<unknown> {
    const child = this.child;
    if (this.workerRole !== "neural" || !child || child.killed || child.exitCode !== null || !child.stdin.writable || this.starting || this.terminating) throw new Error("App observations wait for an explicitly loaded existing neural worker.");
    const teach = method === "teach_fact";
    if (!teach && [...this.requestReservations].some(entry => !entry.cancelled)) throw new BackgroundRequestDeferredError(method);
    const reservation = this.createRequestReservation(method, params, teach ? "foreground" : "background", signal, {
      requestId: `${teach ? "teach" : "app-observation"}-${randomUUID()}`,
      owner: teach ? "training" : "system", label: teach ? "Teaching a short fact" : method === "sparse_substrate_apply" ? "Applying reviewed sparse connections" : method === "app_observation_frontier" ? "Checking reviewed App data frontier" : "Admitting reviewed App data",
      brainId: String(params.brainId), beforeDispatch
    });
    const turn = this.reserveRequestTurn(reservation.controller.signal);
    try {
      await turn.ready; reservation.controller.signal.throwIfAborted();
      if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable || this.starting || this.terminating || this.instanceDispatchHeld(reservation)) throw new Error("App observation's loaded worker boundary changed; no replacement was started.");
      await reservation.beforeDispatch?.(); reservation.controller.signal.throwIfAborted();
      if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable || this.starting || this.terminating || this.instanceDispatchHeld(reservation))
        throw new Error("App observation's loaded owner changed during admission; no replacement was started.");
      const preparedParams = this.prepareTrustedBackendParameters(method, params, reservation.controller.signal);
      const dispatchedParams = preparedParams instanceof Promise ? await preparedParams : preparedParams;
      if (this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable || this.starting || this.terminating || this.instanceDispatchHeld(reservation))
        throw new Error("App observation's loaded owner changed during backend admission; no replacement was started.");
      this.activeRequest = reservation; reservation.dispatched = true;
      reservation.queuePosition = undefined; reservation.queuedBehind = undefined;
      this.transitionActivity(reservation, "running");
      const result = await this.rawRequest(method, dispatchedParams, ENGINE_REQUEST_NO_DEADLINE,
        method !== "app_observation_frontier" ? reservation.controller.signal : undefined);
      this.transitionActivity(reservation, "complete"); return result;
    } catch (error) {
      const data = error instanceof EngineRequestError && error.data && typeof error.data === "object" ? error.data as Record<string, unknown> : undefined;
      const safelyUnapplied = method === "admit_app_observation" && error instanceof EngineRequestError && error.code === -32800 && data !== undefined &&
        data.brainId === params.brainId && data.nativeAppObservation === true && data.cancelled === true && data.safeBoundary === true && data.learningApplied === false && data.nativeOwnerReleased === false;
      this.transitionActivity(reservation, safelyUnapplied || reservation.controller.signal.aborted && !reservation.dispatched ? "cancelled" : "failed");
      throw error;
    }
    finally { if (this.activeRequest === reservation) this.activeRequest = undefined; turn.release(); this.finishRequestReservation(reservation); }
  }
  async appObservationFrontier(brainId: string, storagePath: string, signal?: AbortSignal, beforeDispatch?: () => void): Promise<NativeAppObservationFrontier> {
    return checkedAppObservationFrontier(await this.loadedAppObservationRequest("app_observation_frontier", { brainId, storagePath }, signal, beforeDispatch), brainId);
  }
  /** Explicit teaching uses the same warm writer, never an implicit Load,
   * replacement worker, background defer or inline control-lane mutation. */
  async teachFact<T = Record<string, unknown>>(params: Record<string, unknown>, signal?: AbortSignal,
    beforeDispatch?: () => void): Promise<T> {
    return await this.loadedAppObservationRequest("teach_fact", params, signal, beforeDispatch) as T;
  }
  /** Explicit already-loaded owner only; never spawn/restart/Load for a paste. */
  async applySparseSubstrate(params: Record<string, unknown>, signal: AbortSignal, beforeDispatch: () => void): Promise<import("../shared/sparseSubstrateTransfer").SparseSubstrateNativeReceipt> {
    return await this.loadedAppObservationRequest("sparse_substrate_apply", params, signal, beforeDispatch) as import("../shared/sparseSubstrateTransfer").SparseSubstrateNativeReceipt;
  }
  /** Detached, permissioned candidates may use only the current native owner.
   * Unlike ordinary foreground work, waiting for the serial slot never gives
   * this operation permission to start or replace a worker. */
  async requestLoadedNativeCandidate<T>(method: string, params: Record<string, unknown>, timeoutMs: number,
    signal: AbortSignal, context: EngineRequestContext): Promise<T> {
    if (!["weight_inspect", "evolution.propose", "evolution.evaluate", "evolution.list", "evolution.promote", "evolution.reject", "evolution.rollback", "cancel"].includes(method))
      throw new Error("Unsupported loaded native candidate operation.");
    return this.loadedOwnerSerialRequest<T>(method, params, timeoutMs, signal, context, "Native candidate");
  }
  /** Read-only logical weight inspection uses the existing chat boundary queue
   * while a tool is awaited. It never queues behind its own generation or
   * constructs a second brain. Idle reads retain the ordinary serial owner. */
  async requestLoadedWeightInspection<T>(params: Record<string, unknown>, signal: AbortSignal,
    context: EngineRequestContext): Promise<T> {
    if (typeof params.brainId !== "string" || params.brainId !== context.brainId)
      throw new Error("Weight inspection requires its exact main-owned instance.");
    const child = this.child;
    const requireOwner = (): void => {
      if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null ||
          !child.stdin.writable || this.starting || this.stopping || this.terminating)
        throw new Error("Weight inspection requires the same explicitly loaded worker; no replacement was started.");
    };
    signal.throwIfAborted(); requireOwner(); await context.beforeDispatch?.(); signal.throwIfAborted(); requireOwner();
    const active = this.activeRequest;
    if (!active || !["chat", "resume_chat", "resume_inherited_chat"].includes(active.method))
      return this.loadedOwnerSerialRequest<T>("weight_inspect", params, 120_000, signal, context, "Weight inspection");
    if (active.brainId !== params.brainId || !active.turnId || active.cancelled || active.controller.signal.aborted)
      throw new Error("Weight inspection no longer owns this exact loaded reply.");
    const result = await this.rawRequest("enqueue_live_observation", {
      brainId: active.brainId, streamId: active.turnId, operation: "weight_inspect", payload: params
    }, 120_000, signal, true) as T;
    // The generation writer, never the stdin control thread, computes the
    // snapshot. A late read cannot authorize provider disclosure after revoke.
    requireOwner(); signal.throwIfAborted(); await context.beforeDispatch?.(); signal.throwIfAborted(); requireOwner();
    return result;
  }
  /** Private native programming and canonical attention clearing are confined
   * to an explicitly loaded owner, after the current chat writer releases. */
  async requestLoadedWeightProgramming<T>(method: "weight_program" | "weight_clear_context", params: Record<string, unknown>,
    signal: AbortSignal, context: EngineRequestContext): Promise<T> {
    if (!["weight_program", "weight_clear_context"].includes(method) ||
        typeof params.brainId !== "string" || params.brainId !== context.brainId || params.requestId !== context.requestId)
      throw new Error("Private weight programming requires its exact main-owned instance and request.");
    const result = await this.loadedOwnerSerialRequest<T>(method, params, ENGINE_REQUEST_NO_DEADLINE, signal,
      context, "Private native weight programming");
    signal.throwIfAborted(); await context.beforeDispatch?.(); signal.throwIfAborted();
    return result;
  }
  /** Source census/count/cleanup never uses a cold worker, generic backend
   * extension, model-selected path or an unowned request identity. */
  async requestLoadedUnlearningSources<T>(method: "weight_unlearning_begin" | "weight_unlearning_count_tokens" | "weight_unlearning_sources" | "weight_unlearning_prepare_sources" | "weight_unlearning_apply",
    params: Record<string, unknown>, signal: AbortSignal, context: EngineRequestContext): Promise<T> {
    if (!["weight_unlearning_begin", "weight_unlearning_count_tokens", "weight_unlearning_sources", "weight_unlearning_prepare_sources", "weight_unlearning_apply"].includes(method) ||
        typeof params.brainId !== "string" || params.brainId !== context.brainId || params.requestId !== context.requestId)
      throw new Error("Native source cleanup requires its exact main-owned instance and request.");
    const result = await this.loadedOwnerSerialRequest<T>(method, params, ENGINE_REQUEST_NO_DEADLINE, signal, context, "Native unlearning sources");
    signal.throwIfAborted(); await context.beforeDispatch?.(); signal.throwIfAborted(); return result;
  }
  /** Issue private cleanup authority from the exact child that acknowledged it. */
  async beginLoadedUnlearningSourceOperation(params: Record<string, unknown>, signal: AbortSignal,
    context: EngineRequestContext): Promise<UnlearningSourceAdmission> {
    const child = this.child, beforeDispatch = context.beforeDispatch;
    if (!child || context.unlearningSourceAdmission) throw new Error("Source cleanup begin needs its original loaded owner.");
    const result = await this.requestLoadedUnlearningSources<Record<string, unknown>>("weight_unlearning_begin", params, signal, context);
    if (this.child !== child || child.killed || child.exitCode !== null || result.format !== "omni-private-unlearning-operation" ||
        result.version !== 1 || result.brainId !== params.brainId || result.operationId !== params.operationId ||
        typeof result.token !== "string" || !/^[a-f0-9]{64}$/.test(result.token)) throw new Error("Native cleanup did not issue an exact same-worker scope.");
    return issueUnlearningSourceAdmission({ brainId: String(params.brainId), operationId: String(params.operationId), token: result.token }, child,
      async () => {
        signal.throwIfAborted();
        if (context.beforeDispatch !== beforeDispatch || this.child !== child || child.killed || child.exitCode !== null)
          throw new Error("The source cleanup worker or authority changed.");
        await beforeDispatch?.(); signal.throwIfAborted();
        if (this.child !== child) throw new Error("Source cleanup lost its original worker.");
      });
  }
  /** Main-owned regional review never implicitly Starts, Loads or replaces a worker. */
  async requestLoadedRegionalExecution<T>(method: string, params: Record<string, unknown>, timeoutMs: number,
    signal: AbortSignal, context: EngineRequestContext): Promise<T> {
    if (!["hardware_topology", "regional_execution_prepare", "regional_execution_status", "regional_execution_activate", "regional_execution_deactivate"].includes(method))
      throw new Error("Unsupported loaded regional execution operation.");
    if (typeof params.brainId !== "string" || params.brainId !== context.brainId)
      throw new Error("Regional execution requires the exact main-owned loaded instance.");
    return this.loadedOwnerSerialRequest<T>(method, params, timeoutMs, signal, context, "Regional device");
  }
  /** Main-owned isolated decoder work on the same explicit loaded owner. */
  async requestLoadedDecoderExecution<T>(method: string, params: Record<string, unknown>,
    signal: AbortSignal, context: EngineRequestContext): Promise<T> {
    if (!["decoder_execution_capture_next", "decoder_execution_prepare", "decoder_execution_calibrate", "decoder_execution_apply", "decoder_execution_release_stopped"].includes(method))
      throw new Error("Unsupported loaded decoder execution operation.");
    if (typeof params.brainId !== "string" || params.brainId !== context.brainId)
      throw new Error("Decoder execution requires the exact main-owned loaded instance.");
    if (method === "decoder_execution_calibrate" &&
        (typeof params.operationId !== "string" || params.operationId !== context.requestId))
      throw new Error("Decoder calibration requires its exact main-seeded operation identity.");
    return this.loadedOwnerSerialRequest<T>(method, params,
      method === "decoder_execution_calibrate" ? ENGINE_REQUEST_NO_DEADLINE : 30_000,
      signal, context, "Decoder execution");
  }
  /** Flags/metadata only: usable while one exact calibration owns the serial loop. */
  async controlLoadedDecoderExecution<T>(method: string, params: Record<string, unknown>): Promise<T> {
    if (!["decoder_execution_status", "decoder_execution_stop"].includes(method))
      throw new Error("Unsupported decoder execution control operation.");
    if (typeof params.brainId !== "string" || !params.brainId || params.brainId.includes("\0"))
      throw new Error("Decoder control requires an exact main-owned instance identity.");
    if (method === "decoder_execution_stop" && params.operationId !== undefined &&
        (typeof params.operationId !== "string" || !params.operationId || params.operationId.includes("\0")))
      throw new Error("Decoder Stop operation identity is invalid.");
    const child = this.child;
    const requireOwner = (): void => {
      if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null ||
          !child.stdin.writable || this.starting || this.terminating || this.stopping)
        throw new Error("Decoder control requires the same explicitly loaded existing worker; no replacement was started.");
    };
    requireOwner();
    const result = await this.rawRequest(method, params, 10_000, undefined, true) as T;
    requireOwner(); return result;
  }
  /** Main-owned cached-decoder metadata/arm work on the same explicit owner. */
  async requestLoadedCachedDecoderExecution<T>(method: string, params: Record<string, unknown>,
    signal: AbortSignal, context: EngineRequestContext): Promise<T> {
    if (!["cached_decoder_execution_prepare", "cached_decoder_execution_arm"].includes(method))
      throw new Error("Unsupported loaded cached decoder execution operation.");
    if (typeof params.brainId !== "string" || params.brainId !== context.brainId)
      throw new Error("Cached decoder execution requires the exact main-owned loaded instance.");
    if (method === "cached_decoder_execution_arm" &&
        (typeof params.operationId !== "string" || params.operationId !== context.requestId))
      throw new Error("Cached decoder arm requires its exact main-seeded operation identity.");
    return this.loadedOwnerSerialRequest<T>(method, params, ENGINE_REQUEST_NO_DEADLINE,
      signal, context, "Cached decoder execution");
  }
  /** Flags/metadata only: remains available while the retained frontier runs. */
  async controlLoadedCachedDecoderExecution<T>(method: string, params: Record<string, unknown>): Promise<T> {
    if (!["cached_decoder_execution_status", "cached_decoder_execution_stop"].includes(method))
      throw new Error("Unsupported cached decoder execution control operation.");
    if (typeof params.brainId !== "string" || !params.brainId || params.brainId.includes("\0"))
      throw new Error("Cached decoder control requires an exact main-owned instance identity.");
    if (method === "cached_decoder_execution_stop" && params.operationId !== undefined &&
        (typeof params.operationId !== "string" || !params.operationId || params.operationId.includes("\0")))
      throw new Error("Cached decoder Stop operation identity is invalid.");
    const child = this.child;
    const requireOwner = (): void => {
      if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null ||
          !child.stdin.writable || this.starting || this.terminating || this.stopping)
        throw new Error("Cached decoder control requires the same explicitly loaded existing worker; no replacement was started.");
    };
    requireOwner();
    const result = await this.rawRequest(method, params, 10_000, undefined, true) as T;
    requireOwner(); return result;
  }
  async requestLoadedNativeOperationAuto<T>(method: string, params: Record<string, unknown>, signal: AbortSignal,
    context: EngineRequestContext): Promise<T> {
    if (!["native_operation_auto_prepare", "native_operation_auto_arm", "native_operation_auto_release_stopped"].includes(method) ||
        typeof params.brainId !== "string" || params.brainId !== context.brainId)
      throw new Error("Native operation Auto requires an exact main-owned loaded instance and serial operation.");
    if (method === "native_operation_auto_arm" && (typeof params.operationId !== "string" || params.operationId !== context.requestId))
      throw new Error("Native operation Auto Arm requires its exact main-seeded operation identity.");
    return this.loadedOwnerSerialRequest<T>(method, params, ENGINE_REQUEST_NO_DEADLINE, signal, context, "Native operation Auto");
  }
  async controlLoadedNativeOperationAuto<T>(method: string, params: Record<string, unknown>): Promise<T> {
    if (!["native_operation_auto_status", "native_operation_auto_stop", "native_operation_auto_plans"].includes(method) ||
        typeof params.brainId !== "string" || !params.brainId || params.brainId.includes("\0"))
      throw new Error("Native operation Auto accepts only current-owner flags/metadata controls.");
    if (method === "native_operation_auto_stop" && params.operationId !== undefined &&
        (typeof params.operationId !== "string" || !params.operationId || params.operationId.includes("\0"))) throw new Error("Native operation Auto Stop identity is invalid.");
    const child = this.child;
    const current = () => {
      if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null ||
          !child.stdin.writable || this.starting || this.terminating || this.stopping)
        throw new Error("Native operation Auto requires the same explicitly loaded worker; no replacement was started.");
    };
    current(); const value = await this.rawRequest(method, params, 10_000, undefined, true) as T; current(); return value;
  }
  private async loadedOwnerSerialRequest<T>(method: string, params: Record<string, unknown>, timeoutMs: number,
    signal: AbortSignal, context: EngineRequestContext, activity: string): Promise<T> {
    const child = this.child;
    const requireOwner = (): void => {
      if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null ||
          !child.stdin.writable || this.starting || this.terminating || this.stopping)
        throw new Error(`${activity} work requires the same explicitly loaded existing worker; no replacement was started.`);
    };
    signal.throwIfAborted(); requireOwner();
    const reservation = this.createRequestReservation(method, params, "foreground", signal, context);
    const turn = this.reserveRequestTurn(reservation.controller.signal);
    try {
      await turn.ready; reservation.controller.signal.throwIfAborted(); requireOwner();
      if (this.instanceDispatchHeld(reservation)) throw new Error(`${activity} work waits for its current loaded execution boundary.`);
      await reservation.beforeDispatch?.();
      reservation.controller.signal.throwIfAborted(); requireOwner();
      // This continuation borrows its original frozen request/configuration.
      // Re-reading/injecting current backend extensions would substitute a
      // new execution input at the retained finisher/materializer boundary.
      const preparedParams = ["weight_unlearning_begin", "weight_unlearning_count_tokens", "weight_unlearning_sources", "weight_unlearning_prepare_sources", "weight_unlearning_apply", "weight_program", "weight_clear_context", "chat_output_resume", "chat_output_ram_source", "chat_output_review_ram", "acknowledge_inherited_imagination", "continue_inherited_imagination",
        "prepare_inherited_imagination_discard", "discard_inherited_imagination_data"].includes(method) || BEST_WORK_CHECKPOINT_RAM_METHODS.has(method) ? params :
        this.prepareTrustedBackendParameters(method, params, reservation.controller.signal);
      const dispatchedParams = preparedParams instanceof Promise ? await preparedParams : preparedParams;
      reservation.controller.signal.throwIfAborted(); requireOwner();
      this.activeRequest = reservation; reservation.dispatched = true;
      reservation.queuePosition = undefined; reservation.queuedBehind = undefined;
      this.transitionActivity(reservation, "running");
      const result = await this.rawRequest(method, dispatchedParams, timeoutMs, reservation.controller.signal, false,
        undefined, reservation.chatOutputReceive, context.unlearningSourceAdmission) as T;
      // Display metadata is not a neural completion/replacement receipt. Its
      // ACK can only describe the same already-loaded worker that read it.
      if (["weight_unlearning_begin", "weight_unlearning_count_tokens", "weight_unlearning_sources", "weight_unlearning_prepare_sources", "weight_unlearning_apply", "weight_program", "weight_clear_context", "idle_speech_saved_presentation", "idle_speech_result_delivery", "idle_speech_result_receipt", "chat_result_delivery", "chat_result_delivery_receipt", "chat_output_resume", "chat_output_ram_source", "chat_output_review_ram", "acknowledge_inherited_imagination", "continue_inherited_imagination"].includes(method)) requireOwner();
      if ((method.startsWith("weight_unlearning_") || method === "weight_program" || method === "weight_clear_context" || method === "weight_inspect" || method === "cached_decoder_execution_prepare" || method === "native_operation_auto_prepare" ||
          method === "prepare_inherited_imagination_discard" ||
          method === "idle_speech_saved_presentation" || method === "idle_speech_result_delivery" || method === "idle_speech_result_receipt" ||
          method === "chat_result_delivery" || method === "chat_result_delivery_receipt" || method === "acknowledge_inherited_imagination" || method === "chat_output_resume" ||
          method === "chat_output_ram_source" || method === "chat_output_review_ram" ||
          method === "hardware_topology" && params.measure !== true) && reservation.controller.signal.aborted) {
        const reason = reservation.controller.signal.reason;
        throw reason instanceof Error ? reason : new Error("Loaded-owner preparation was cancelled after its terminal metadata drained.");
      }
      // A real committed ACK remains evidence even if Stop arrived afterward.
      this.transitionActivity(reservation, "complete"); return result;
    } catch (error) {
      this.transitionActivity(reservation, reservation.controller.signal.aborted &&
        (!reservation.dispatched || method.startsWith("weight_unlearning_") || method === "weight_program" || method === "weight_clear_context" || method === "weight_inspect" || method === "cached_decoder_execution_prepare" || method === "native_operation_auto_prepare" ||
          method === "prepare_inherited_imagination_discard" ||
          method === "idle_speech_saved_presentation" || method === "idle_speech_result_delivery" || method === "idle_speech_result_receipt" ||
          method === "chat_result_delivery" || method === "chat_result_delivery_receipt" || method === "acknowledge_inherited_imagination" || method === "chat_output_resume" ||
          method === "chat_output_ram_source" || method === "chat_output_review_ram" ||
          method === "hardware_topology" && params.measure !== true) ? "cancelled" : "failed");
      throw error;
    } finally {
      if (this.activeRequest === reservation) this.activeRequest = undefined;
      turn.release(); this.finishRequestReservation(reservation);
    }
  }
  async admitAppObservation(input: NativeAppObservationInput, storagePath: string, signal?: AbortSignal, beforeDispatch?: () => void): Promise<NativeAppObservationResult> {
    const result = await this.loadedAppObservationRequest("admit_app_observation", { ...input, storagePath }, signal, beforeDispatch);
    return checkedAppObservationResult(result, input.brainId, JSON.parse(input.recordJson) as McpAppObservationArtifact,
      input.recordSha256, input.disposition, input.expectedFrontierSha256);
  }

  async cancelInlineGeneration(brainId: string, turnId: string, actionId: string): Promise<{
    requested: boolean; acknowledged: boolean;
  }> {
    if (this.workerRole !== "neural") throw new Error("Inline control requires the neural worker.");
    this.codecBridge.cancel((owner) => owner.brainId === brainId && owner.streamId === turnId && owner.actionId === actionId);
    // This narrow flags-only RPC is handled by the worker's stdin reader even
    // while its one neural dispatch is busy. Never start/reload a brain here.
    return await this.rawRequest("cancel_inline_generation", {
      brainId, streamId: turnId, neuralActionId: actionId
    }, 10_000, undefined, true) as { requested: boolean; acknowledged: boolean };
  }

  async steerChat(brainId: string, turnId: string, successorTurnId: string): Promise<{
    requested: boolean; warm: boolean;
  }> {
    if (this.workerRole !== "neural") throw new Error("Warm Steer requires the neural worker.");
    return await this.rawRequest("steer_chat", { brainId, streamId: turnId, successorTurnId },
      10_000, undefined, true) as { requested: boolean; warm: boolean };
  }

  async steerBestWork(input: BestWorkSteeringRequest): Promise<boolean> {
    const { brainId, turnId, episodeId, branchIndex, text } = checkedBestWorkSteeringRequest(input);
    const active = this.activeRequest, child = this.child;
    if (this.workerRole !== "neural" || !child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        this.starting || this.stopping || this.terminating || !active || !active.dispatched ||
        !["chat", "resume_chat", "resume_inherited_chat"].includes(active.method) || active.brainId !== brainId ||
        active.turnId !== turnId || active.cancelled || active.controller.signal.aborted) return false;
    const result = await this.rawRequest("steer_best_work", { brainId, streamId: turnId, episodeId, text,
      ...(branchIndex === undefined ? {} : { branchIndex }) }, 10_000, undefined, true);
    if (!result || typeof result !== "object" || Array.isArray(result)) throw new Error("Invalid Best Work direction acknowledgement.");
    const receipt = result as Record<string, unknown>;
    if (typeof receipt.accepted !== "boolean" || receipt.brainId !== brainId || receipt.turnId !== turnId ||
        receipt.episodeId !== episodeId || receipt.branchIndex !== branchIndex)
      throw new Error("Best Work direction acknowledgement changed its target.");
    return receipt.accepted;
  }

  /** Internal agent delivery. The worker selects the exact live episode; there is no branch selector. */
  async steerAgentBestWork(brainId: string, text: string): Promise<boolean> {
    const active = this.activeRequest, child = this.child;
    if (this.workerRole !== "neural" || !child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        this.starting || this.stopping || this.terminating || !active?.dispatched ||
        !["chat", "resume_chat", "resume_inherited_chat"].includes(active.method) || active.brainId !== brainId || !active.turnId ||
        active.cancelled || active.controller.signal.aborted) return false;
    const request = checkedBestWorkSteeringRequest({ brainId, turnId: active.turnId, episodeId: "active", text });
    const result = await this.rawRequest("steer_agent_best_work", { brainId, streamId: active.turnId, text: request.text }, 10_000, undefined, true);
    if (!result || typeof result !== "object" || Array.isArray(result)) throw new Error("Invalid agent direction acknowledgement.");
    const receipt = result as Record<string, unknown>;
    if (typeof receipt.accepted !== "boolean" || receipt.brainId !== brainId || receipt.turnId !== active.turnId)
      throw new Error("Agent direction acknowledgement changed its parent turn.");
    return receipt.accepted;
  }

  /** Quietly finish only the existing native chat; never starts/loads a worker. */
  async requestChatSelfWait(brainId: string, turnId: string, waitId: string): Promise<{ requested: boolean; settling?: true }> {
    const active = this.activeRequest, child = this.child;
    if (this.workerRole !== "neural" || !child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        this.starting || this.stopping || this.terminating || !active || !active.dispatched ||
        !["chat", "resume_chat", "resume_inherited_chat"].includes(active.method) || active.brainId !== brainId ||
        active.turnId !== turnId || active.cancelled || active.controller.signal.aborted) return { requested: false };
    const result = await this.rawRequest("chat_self_wait", { brainId, turnId, waitId }, 10_000, undefined, true);
    if (!result || typeof result !== "object" || Array.isArray(result)) throw new Error("Invalid native quiet-wait acknowledgement.");
    const receipt = result as Record<string, unknown>;
    if (typeof receipt.requested !== "boolean" || receipt.brainId !== brainId || receipt.turnId !== turnId || receipt.waitId !== waitId)
      throw new Error("Native quiet-wait acknowledgement changed its current turn or saved wait.");
    if (receipt.settling !== undefined && (receipt.settling !== true || receipt.requested !== false))
      throw new Error("Native quiet-wait acknowledgement has an invalid settling disposition.");
    return { requested: receipt.requested, ...(receipt.settling === true ? { settling: true } : {}) };
  }

  /** Flags only, bound to the actual in-flight idle RPC; never starts a worker. */
  async steerIdleSpeech(value: IdleSpeechSteer): Promise<IdleSpeechSteerAck> {
    const control = checkedIdleSpeechSteer(value), child = this.child, owner = this.activeRequest;
    if (control.target.kind !== "active-request") throw new Error("Saved idle jobs need the loaded serial handoff boundary.");
    const requestId = control.target.requestId;
    const requireOwner = (): void => {
      if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null ||
          !child.stdin.writable || this.starting || this.terminating || this.stopping ||
          !owner || this.activeRequest !== owner || owner.method !== "idle_cycle" || owner.brainId !== control.brainId ||
          owner.requestId !== requestId || !owner.dispatched || this.pending.get(requestId)?.child !== child) {
        throw new IdleSpeechOwnerUnavailableError();
      }
    };
    requireOwner();
    let ack: unknown;
    try { ack = await this.rawRequest("idle_speech_steer", control as unknown as Record<string, unknown>, 10_000, undefined, true); }
    catch (error) {
      const data = error instanceof EngineRequestError && error.data && typeof error.data === "object" && !Array.isArray(error.data)
        ? error.data as Record<string, unknown> : undefined;
      if (data && Object.keys(data).sort().join(",") === "idleOwnerUnavailable,recoverable,sourcePreserved" &&
          data.idleOwnerUnavailable === true && data.recoverable === true && data.sourcePreserved === true && this.child === child) {
        // The raw RPC can be dispatched before Python enters its idle handler,
        // or finish just before the control is read. This measured negative
        // acknowledgement allows only cooperative settling, never a success.
        throw new IdleSpeechOwnerUnavailableError();
      }
      throw error;
    }
    // The idle RPC may have settled while its inline acknowledgement drained.
    // Its receipt, not this acknowledgement, establishes the committed handoff.
    if (!child || this.child !== child || child.killed || child.exitCode !== null) throw new Error("Idle handoff lost its original worker.");
    return checkedIdleSpeechSteerAck(ack, control);
  }

  /** Resume only the selected saved idle job to its steering commit, without Load. */
  async requestIdleSpeechPresentation(brainId: string, requestId: string): Promise<{ requested: boolean }> {
    if (![brainId, requestId].every(value => /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value)))
      throw new Error("Idle presentation requires its exact main-owned request identity.");
    const child = this.child, owner = this.activeRequest;
    if (this.workerRole !== "neural" || !child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        this.starting || this.stopping || this.terminating || !owner || owner.method !== "idle_cycle" ||
        owner.brainId !== brainId || owner.requestId !== requestId || !owner.dispatched || this.pending.get(requestId)?.child !== child)
      throw new IdleSpeechOwnerUnavailableError();
    const result = await this.rawRequest("idle_speech_presentation", { format: "omni-idle-speech-presentation", version: 1,
      brainId, requestId }, 10_000, undefined, true);
    if (this.child !== child || child.killed || child.exitCode !== null) throw new Error("Idle presentation lost its original worker.");
    const ack = result as Record<string, unknown>;
    if (!ack || typeof ack !== "object" || Array.isArray(ack) ||
        Object.keys(ack).sort().join(",") !== "brainId,format,requestId,requested,version" ||
        ack.format !== "omni-idle-speech-presentation-ack" || ack.version !== 1 || ack.brainId !== brainId ||
        ack.requestId !== requestId || typeof ack.requested !== "boolean") throw new Error("Idle presentation acknowledgement changed its actual source.");
    return { requested: ack.requested };
  }

  async requestSavedIdleSpeechPresentation(brainId: string, storagePath: string, requestId: string,
    signal: AbortSignal): Promise<{ found: boolean }> {
    if (!isAbsolute(storagePath) || ![brainId, requestId].every(value => /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value)))
      throw new Error("Saved idle presentation needs its exact loaded source and main display identity.");
    const result = await this.loadedOwnerSerialRequest<unknown>("idle_speech_saved_presentation", { brainId, storagePath, requestId },
      ENGINE_REQUEST_NO_DEADLINE, signal, { requestId, brainId, owner: "inspection", label: "Read saved idle output" }, "Saved idle presentation");
    const ack = result as Record<string, unknown>;
    if (!ack || typeof ack !== "object" || Array.isArray(ack) ||
        Object.keys(ack).sort().join(",") !== "brainId,format,found,requestId,version" ||
        ack.format !== "omni-idle-speech-saved-presentation-ack" || ack.version !== 1 || ack.brainId !== brainId ||
        ack.requestId !== requestId || typeof ack.found !== "boolean") throw new Error("Saved idle projection lost its exact source acknowledgement.");
    return { found: ack.found };
  }

  async requestIdleOutputDelivery(target: IdleOutputDelivery, storagePath: string, signal: AbortSignal): Promise<unknown> {
    target = checkedIdleOutputDelivery(target);
    if (!isAbsolute(storagePath)) throw new Error("Idle result retry needs its exact private source.");
    const result = await this.loadedOwnerSerialRequest<unknown>("idle_speech_result_delivery", { ...target, storagePath },
      ENGINE_REQUEST_NO_DEADLINE, signal, { requestId: `idle-result-${randomUUID()}`, brainId: target.brainId,
        owner: "inspection", label: "Receive original idle result" }, "Idle result retry");
    return checkedIdleOutputRetry(result, target);
  }

  async acknowledgeIdleOutputDelivery(target: IdleOutputDelivery, storagePath: string, signal: AbortSignal): Promise<void> {
    target = checkedIdleOutputDelivery(target);
    if (!isAbsolute(storagePath)) throw new Error("Idle result receipt needs its exact private source.");
    const result = await this.loadedOwnerSerialRequest<unknown>("idle_speech_result_receipt",
      { ...target, format: "omni-idle-speech-result-receipt", storagePath }, ENGINE_REQUEST_NO_DEADLINE, signal,
      { requestId: `idle-receipt-${randomUUID()}`, brainId: target.brainId, owner: "inspection", label: "Confirm idle result projection" }, "Idle result receipt");
    checkedIdleOutputReceipt(result, target);
  }

  async requestChatOutputDelivery(target: Readonly<ChatOutputDelivery>, storagePath: string, signal: AbortSignal,
    expectation: ChatOutputReceiveExpectation): Promise<unknown> {
    target = checkedChatOutputDelivery(target);
    if (!isAbsolute(storagePath) || !(expectation instanceof ChatOutputReceiveExpectation))
      throw new Error("Chat result retry requires its actual original Main expectation and loaded source.");
    const result = await this.loadedOwnerSerialRequest<unknown>("chat_result_delivery", { ...target, storagePath },
      ENGINE_REQUEST_NO_DEADLINE, signal, { requestId: `chat-result-${randomUUID()}`, brainId: target.brainId,
        owner: "inspection", label: "Receive original committed reply", chatOutputReceive: expectation }, "Chat result retry");
    return checkedChatOutputRetry(result, target);
  }

  /** Finish/materialize the actual retained invocation, never replay its input. */
  async requestChatOutputResume(expectation: ChatOutputReceiveExpectation, signal: AbortSignal): Promise<unknown> {
    if (!(expectation instanceof ChatOutputReceiveExpectation)) throw new Error("Chat output resume requires its actual Main-issued original owner.");
    const params = expectation.retainedResume();
    if (!params || !isAbsolute(params.storagePath)) throw new Error("This Main owner has no exact retained chat output continuation.");
    return this.loadedOwnerSerialRequest<unknown>("chat_output_resume", { ...params }, ENGINE_REQUEST_NO_DEADLINE, signal,
      { requestId: `chat-output-resume-${randomUUID()}`, brainId: params.brainId, owner: "inspection",
        label: "Finish original retained reply", chatOutputReceive: expectation }, "Retained chat output");
  }

  async acknowledgeChatOutputDelivery(target: Readonly<ChatOutputDelivery>, storagePath: string, signal: AbortSignal): Promise<void> {
    target = checkedChatOutputDelivery(target);
    if (!isAbsolute(storagePath)) throw new Error("Chat result receipt requires its exact loaded source.");
    const result = await this.loadedOwnerSerialRequest<unknown>("chat_result_delivery_receipt",
      { ...target, format: "omni-chat-result-delivery-receipt", storagePath }, ENGINE_REQUEST_NO_DEADLINE, signal,
      { requestId: `chat-receipt-${randomUUID()}`, brainId: target.brainId, owner: "inspection", label: "Confirm durable committed reply" }, "Chat result receipt");
    checkedChatOutputReceipt(result, target);
  }

  async queryChatOutputRamSource(expectation: ChatOutputReceiveExpectation, signal: AbortSignal): Promise<ChatOutputRamAuthority> {
    if (!(expectation instanceof ChatOutputReceiveExpectation)) throw new Error("Reply RAM source requires its actual Main expectation.");
    const child = this.child; expectation.requireRamQueryChild(child);
    const params = expectation.ramReviewParameters();
    const result = await this.loadedOwnerSerialRequest<unknown>("chat_output_ram_source", { ...params }, ENGINE_REQUEST_NO_DEADLINE,
      signal, { requestId: `reply-ram-source-${randomUUID()}`, brainId: params.brainId, owner: "inspection", label: "Inspect original reply RAM owner" }, "Reply RAM source");
    if (this.child !== child) throw new Error("Reply RAM source lost its actual original loaded Worker.");
    expectation.requireRamQueryChild(child);
    return expectation.acceptRamAuthority(result, child!);
  }
  async applyChatOutputRamReview(expectation: ChatOutputReceiveExpectation, review: ChatOutputRamReview, signal: AbortSignal): Promise<void> {
    if (!(expectation instanceof ChatOutputReceiveExpectation) || !(review instanceof ChatOutputRamReview))
      throw new Error("Reply RAM adoption requires its actual source/review custodians.");
    review.require(expectation); const child = this.child; expectation.requireRamQueryChild(child);
    const params = review.parameters(expectation);
    const result = await this.loadedOwnerSerialRequest<unknown>("chat_output_review_ram", params, ENGINE_REQUEST_NO_DEADLINE,
      signal, { requestId: `reply-ram-review-${randomUUID()}`, brainId: review.authority.query.brainId,
        owner: "inspection", label: "Apply explicitly reviewed reply RAM ceiling" }, "Reply RAM review");
    if (this.child !== child) throw new Error("Reply RAM adoption lost its actual original Worker.");
    expectation.requireRamQueryChild(child); review.require(expectation);
    const row = result && typeof result === "object" && !Array.isArray(result) ? result as Record<string, unknown> : {};
    if (Object.keys(row).sort().join(",") !== "brainId,budget,epoch,format,kind,reviewToken,sourceSha256,version" ||
        row.format !== "omni-chat-output-ram-review-ack" || row.version !== 1 || row.brainId !== review.authority.query.brainId ||
        row.kind !== review.body.kind || row.reviewToken !== review.token || row.sourceSha256 !== review.body.sourceSha256 ||
        row.epoch !== review.body.newEpoch || row.budget !== review.body.newBudget)
      throw new Error("Reply RAM adoption has no exact original signed review acknowledgement.");
  }

  async queryBestWorkCheckpointRamSource(query: BestWorkCheckpointRamQuery, workerPid: number,
    requireCurrent: () => void): Promise<BestWorkCheckpointRamAuthority> {
    const requireWorker = () => {
      requireCurrent();
      if (!isAbsolute(query.storagePath) || !Number.isSafeInteger(workerPid) || workerPid <= 0 || this.pidForBrain(query.brainId) !== workerPid)
        throw new Error("Best Work RAM review lost the exact loaded Worker.");
    };
    requireWorker();
    const result = await this.loadedOwnerSerialRequest<unknown>("best_work_checkpoint_ram_source", { ...query }, ENGINE_REQUEST_NO_DEADLINE,
      new AbortController().signal, { requestId: `best-work-ram-source-${randomUUID()}`, brainId: query.brainId, owner: "inspection",
        label: "Inspect the held Best Work checkpoint RAM owner", beforeDispatch: requireWorker }, "Best Work RAM source");
    requireWorker();
    const authority = checkedBestWorkCheckpointRamAuthority(result);
    if (authority.brainId !== query.brainId || authority.workerPid !== workerPid ||
        authority.sourceSha256 !== createHash("sha256").update(chatOutputRamCanonical(query)).digest("hex"))
      throw new Error("Best Work RAM acknowledgement belongs to a different checkpoint or Worker.");
    return authority;
  }

  async applyBestWorkCheckpointRamReview(query: BestWorkCheckpointRamQuery, token: string, body: ChatOutputRamReviewBody,
    requireCurrent: () => void): Promise<void> {
    const requireWorker = () => {
      requireCurrent();
      if (this.pidForBrain(query.brainId) !== body.workerPid) throw new Error("Best Work RAM apply lost its original loaded Worker.");
    };
    requireWorker();
    const result = await this.loadedOwnerSerialRequest<unknown>("best_work_checkpoint_review_ram",
      { ...query, format: "omni-best-work-checkpoint-ram-review", reviewToken: token }, ENGINE_REQUEST_NO_DEADLINE, new AbortController().signal,
      { requestId: `best-work-ram-review-${randomUUID()}`, brainId: query.brainId, owner: "inspection",
        label: "Apply reviewed RAM to the held Best Work checkpoint", beforeDispatch: requireWorker }, "Best Work RAM review");
    requireWorker();
    requireBestWorkCheckpointRamAck(result, query, token, body);
  }

  /** Resume only the selected saved idle job to its steering commit, without Load. */
  async handoffSavedIdleSpeech(control: IdleSpeechSteer, storagePath: string, signal: AbortSignal,
    context: EngineRequestContext): Promise<IdleHandoffReceipt> {
    control = checkedIdleSpeechSteer(control);
    if (control.target.kind !== "paused-job" || control.brainId !== context.brainId || !isAbsolute(storagePath)) {
      throw new Error("Saved idle handoff requires its exact loaded brain and source path.");
    }
    const result = await this.loadedOwnerSerialRequest<unknown>("steer_idle_speech",
      { ...control, storagePath }, ENGINE_REQUEST_NO_DEADLINE, signal, context, "Saved idle handoff");
    return checkedIdleHandoffReceipt(result, control);
  }

  /** Read selected committed receipts only, without a neural reservation or Load. */
  async idleSpeechHandoffStatus(query: IdleHandoffStatusQuery, storagePath: string): Promise<IdleHandoffStatus> {
    query = checkedIdleHandoffStatusQuery(query);
    if (!isAbsolute(storagePath)) throw new Error("Idle handoff lookup needs its original brain source path.");
    const child = this.child;
    const requireOwner = (): void => {
      if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null ||
          !child.stdin.writable || this.starting || this.terminating || this.stopping) {
        throw new Error("Idle handoff lookup requires the existing loaded worker; no replacement was started.");
      }
    };
    requireOwner();
    const result = await this.rawRequest("idle_speech_handoff_status", { ...query, storagePath }, 10_000, undefined, true);
    requireOwner();
    return checkedIdleHandoffStatus(result, query);
  }

  async suspendChat(brainId: string, turnId: string): Promise<{ requested: boolean; waitingFor?: InstanceLifecycleState["waitingFor"] }> {
    if (this.workerRole !== "neural") throw new Error("Instance suspension requires the neural worker.");
    // A control timeout is not permission to terminate the original turn.
    const result = await this.rawRequest("suspend_chat", { brainId, streamId: turnId }, 10_000, undefined, true) as Record<string, unknown>;
    if (!result || typeof result.requested !== "boolean") throw new Error("Invalid native suspension acknowledgement.");
    return result as unknown as { requested: boolean; waitingFor?: InstanceLifecycleState["waitingFor"] };
  }

  async instanceStatus(brainId: string, storagePath: string): Promise<NativeInstanceStatus> {
    if (this.workerRole !== "neural") throw new Error("Instance status requires the neural worker.");
    if (!await this.start()) throw new Error(this.lastError || "Native status is unavailable.");
    const result = await this.rawRequest("instance_status", { brainId, storagePath }, 30_000, undefined, true) as NativeInstanceStatus;
    if (!result || result.brainId !== brainId || typeof result.learnedRuntimeResident !== "boolean" ||
        !Number.isSafeInteger(result.minimumContextTokens) || result.minimumContextTokens < 0 || !Array.isArray(result.reconnect) ||
        result.resumeCompatibility !== undefined && (typeof result.resumeCompatibility?.compatible !== "boolean" ||
          result.resumeCompatibility.reason !== undefined && typeof result.resumeCompatibility.reason !== "string")) {
      throw new Error("Invalid native instance status.");
    }
    return result;
  }
  async inheritedExecutionPresentation(brainId: string, storagePath: string, executionId: string): Promise<NativeInheritedPresentation> {
    if (this.workerRole !== "neural") throw new Error("Inherited execution status requires the neural worker.");
    if (!await this.start()) throw new Error(this.lastError || "Native inherited status is unavailable.");
    const result = await this.rawRequest("inherited_execution_presentation", { brainId, storagePath, executionId }, 30_000, undefined, true) as NativeInheritedPresentation;
    if (!result || result.brainId !== brainId || result.executionId !== executionId || !result.frontier || !result.presentation) {
      throw new Error("Invalid native inherited execution presentation.");
    }
    return result;
  }

  async observeChatAction(observation: ChatToolObservation): Promise<ChatToolObservationReceipt> {
    if (this.workerRole !== "neural") throw new Error("Live action observations require the neural worker.");
    const active = this.activeRequest;
    if (!active || !["chat", "resume_chat", "resume_inherited_chat"].includes(active.method) || active.brainId !== observation.brainId ||
        active.turnId !== observation.turnId || active.cancelled || active.controller.signal.aborted) {
      return { brainId: observation.brainId, turnId: observation.turnId, observationId: observation.observationId,
        accepted: false, reason: "turn-not-active" };
    }
    // Deposit structured evidence through the reader, not behind the neural
    // RPC that needs to consume it. A missing control ACK never kills/reloads
    // that worker; ordinary Stop/Steer remains the current turn's authority.
    const receipt = await this.rawRequest("observe_chat_action", {
      brainId: observation.brainId, streamId: observation.turnId, observation
    }, 10_000, undefined, true);
    return observationReceipt(receipt, observation);
  }

  async settleChatActionWithoutResult(brainId: string, turnId: string, actionId: string): Promise<boolean> {
    const active = this.activeRequest;
    if (!/^[a-f0-9]{32}$/.test(actionId) || this.workerRole !== "neural" || !active || !active.dispatched ||
        !["chat", "resume_chat", "resume_inherited_chat"].includes(active.method) || active.brainId !== brainId ||
        active.turnId !== turnId || active.cancelled || active.controller.signal.aborted) return false;
    const result = await this.rawRequest("observe_chat_action", {
      brainId, streamId: turnId, settledWithoutResult: actionId
    }, 10_000, undefined, true) as { settled?: boolean };
    return result?.settled === true;
  }

  /** Deferred ACK from the current native writer, never a new/load request. */
  async admitExactMemoryContext(input: ProcessMemoryExactContextTransfer, signal: AbortSignal): Promise<ProcessMemoryExactContextProof> {
    signal.throwIfAborted();
    const child = this.child, active = this.activeRequest;
    if (this.workerRole !== "neural" || !this.options.exactMemoryContextRoot || !child || child.killed || child.exitCode !== null ||
        !child.stdin.writable || this.starting || this.stopping || this.terminating || !active ||
        !["chat", "resume_chat", "resume_inherited_chat"].includes(active.method) || active.brainId !== input.brainId ||
        active.turnId !== input.streamId || active.cancelled || active.controller.signal.aborted)
      throw new Error("Exact memory context requires the same explicitly loaded current reply worker; no replacement was started.");
    let cancellation: Promise<unknown> | undefined;
    const cancel = (): void => {
      if (cancellation || this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable) return;
      // This ACK sets flags only. Keep awaiting the original native admission
      // response/close before Main releases its staging-file custody.
      cancellation = this.rawRequest("cancel_exact_memory_context", { brainId: input.brainId, streamId: input.streamId,
        requestId: input.requestId, neuralActionId: input.neuralActionId }, 10_000, undefined, true)
        .catch((error: unknown) => this.emit("diagnostic", `Exact memory cancellation is still settling: ${messageFromError(error)}`));
    };
    signal.addEventListener("abort", cancel, { once: true });
    active.controller.signal.addEventListener("abort", cancel, { once: true });
    try {
      const pending = this.rawRequest("enqueue_exact_memory_context", input as unknown as Record<string, unknown>,
        ENGINE_REQUEST_NO_DEADLINE, undefined, true);
      if (signal.aborted || active.controller.signal.aborted) cancel();
      const result = await pending;
      if (this.child !== child) throw new Error("The exact memory reader worker closed/changed before delivery.");
      const proof = checkedProcessMemoryExactContextProof(result, input);
      signal.throwIfAborted(); return proof;
    } finally {
      signal.removeEventListener("abort", cancel);
      active.controller.signal.removeEventListener("abort", cancel);
      // Do not await a redundant cancellation-control timeout after the actual
      // source reader has already provided its terminal acknowledgement.
    }
  }

  /** An existing reply's owner consumes capture only at its safe boundary. */
  async requestLiveObservation<T>(method: string, params: Record<string, unknown>, timeoutMs = 120_000): Promise<T> {
    if (!["start_observation", "observe_packet", "resolve_observation_control", "stop_observation", "cancel_observation"].includes(method))
      throw new Error("Unsupported live observation operation.");
    const child = this.child;
    if (this.workerRole !== "neural" || !child || child.killed || child.exitCode !== null ||
        !child.stdin.writable || this.starting || this.stopping || this.terminating)
      throw new Error("Live capture requires its existing loaded neural worker.");
    const active = this.activeRequest;
    if (!active || !["chat", "resume_chat", "resume_inherited_chat"].includes(active.method))
      return this.request<T>(method, params, timeoutMs);
    const current = (): void => {
      if (this.workerRole !== "neural" || this.activeRequest !== active || active.brainId !== params.brainId ||
          !active.turnId || active.cancelled || active.controller.signal.aborted || !child || this.child !== child ||
          child.killed || child.exitCode !== null || !child.stdin.writable || this.starting || this.stopping || this.terminating)
        throw new Error("Live capture no longer owns this exact loaded reply worker.");
    };
    current();
    let videoRuntime: Record<string, unknown> | undefined;
    if (requestNeedsVideoRuntime(method, params)) {
      // Prepare verified bytes off the neural writer, then configure that same
      // runtime at the capture boundary instead of queuing behind its reply.
      await this.prepareRequestedVideoRuntime(active, active.controller.signal, async configuration => { videoRuntime = configuration; });
      current();
    }
    const result = await this.rawRequest("enqueue_live_observation", {
      brainId: active.brainId, streamId: active.turnId, operation: method,
      payload: { ...params, ...(videoRuntime ? { videoRuntime } : {}) }
    }, timeoutMs, undefined, true) as T;
    // A control timeout/failure never kills or reloads the generation owner.
    if (this.child !== child) throw new Error("The live observation worker changed before its receipt.");
    return result;
  }

  async authorizeInlineImagination(params: Record<string, unknown>): Promise<{ accepted: boolean }> {
    if (this.workerRole !== "neural") throw new Error("Inline authorization requires the neural worker.");
    const result = await this.rawRequest("authorize_inline_imagination", params, 10_000, undefined, true) as Record<string, unknown>;
    if (!result || typeof result.accepted !== "boolean" || result.accepted &&
      (result.brainId !== params.brainId || result.streamId !== params.streamId || result.neuralActionId !== params.neuralActionId)) {
      throw new Error("Inline authorization receipt has a different artifact owner.");
    }
    return result as { accepted: boolean };
  }

  /** The original retained cue may execute only on the SAME loaded serial owner. */
  async continueInheritedImagination(input: Readonly<InheritedImaginationContinuationRequest>, signal: AbortSignal): Promise<void> {
    const params = checkedInheritedImaginationContinuation(input);
    if (!isAbsolute(params.storagePath)) throw new Error("Native media continuation requires its original private brain directory.");
    const result = await this.loadedOwnerSerialRequest<unknown>("continue_inherited_imagination", { ...params },
      ENGINE_REQUEST_NO_DEADLINE, signal, { requestId: `native-media-continue-${randomUUID()}`, brainId: params.brainId,
        turnId: params.streamId, owner: "modality", label: "Continue original retained media" }, "Retained native media");
    const ack = result && typeof result === "object" && !Array.isArray(result) ? result as Record<string, unknown> : {};
    if (Object.keys(ack).sort().join(",") !== "authorizationExecutionId,brainId,format,intentSha256,neuralActionId,ownerNonce,state,streamId,version" ||
        ack.format !== "omni-ultra-inherited-imagination-continuation" || ack.version !== 1 || ack.state !== "artifact-committed" ||
        ["brainId", "streamId", "neuralActionId", "authorizationExecutionId", "ownerNonce", "intentSha256"]
          .some(key => ack[key] !== params[key as keyof InheritedImaginationContinuationRequest])) {
      throw new Error("Retained native media did not acknowledge the same original operation; file receive remains separate.");
    }
  }

  async prepareInheritedImaginationDiscard(params: { brainId: string; storagePath: string; streamId: string; neuralActionId: string },
    signal: AbortSignal): Promise<InheritedImaginationDiscardClaim> {
    if (!isAbsolute(params.storagePath) || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(params.brainId) ||
        !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(params.streamId) || !/^[a-f0-9]{32}$/.test(params.neuralActionId)) {
      throw new Error("Native discard requires exact selected instance/turn/action identifiers.");
    }
    const child = this.child;
    if (this.workerRole !== "neural" || !child || child.killed || child.exitCode !== null || !child.stdin.writable)
      throw new NativeImaginationReceiveUnqualified("Native discard needs its explicitly loaded existing worker.");
    const value = await this.loadedOwnerSerialRequest<unknown>("prepare_inherited_imagination_discard", { ...params },
      ENGINE_REQUEST_NO_DEADLINE, signal, { requestId: `media-discard-prepare-${randomUUID()}`, brainId: params.brainId,
        turnId: params.streamId, owner: "modality", label: "Review retained temporary media" }, "Retained media discard");
    const target = checkedNativeImaginationDiscardTarget(value);
    if (this.child !== child || ["brainId", "streamId", "neuralActionId"].some(key => target[key as keyof typeof target] !== params[key as keyof typeof params]) ||
        createHash("sha256").update(nativeImaginationDiscardTargetJson(target)).digest("hex") !== target.targetSha256)
      throw new NativeImaginationReceiveUnqualified("Native discard preparation changed its original loaded operation.");
    const claim = InheritedImaginationDiscardClaim.fromPreparedTarget(nativeDiscardClaimKey, this, child, params.storagePath, target);
    claim.require(this, this.child); return claim;
  }

  requireInheritedImaginationDiscardClaim(claim: InheritedImaginationDiscardClaim): void {
    if (!nativeDiscardClaims.has(claim)) throw new NativeImaginationReceiveUnqualified("Native discard needs its original prepared loaded-owner claim.");
    claim.require(this, this.child);
  }

  async discardPreparedInheritedImagination(claim: InheritedImaginationDiscardClaim, approval: NativeImaginationDiscardApproval,
    authorization: { invocation: ToolInvocation; executionId: string; intentPath: string }, signal: AbortSignal): Promise<Readonly<NativeImaginationDiscardAck>> {
    if (!nativeDiscardClaims.has(claim) || !(approval instanceof NativeImaginationDiscardApproval))
      throw new NativeImaginationReceiveUnqualified("Native discard requires its actual prepared target and operator decision.");
    claim.require(this, this.child); requireNativeImaginationDiscardApproval(approval, claim.target);
    const { invocation, executionId, intentPath } = authorization, target = claim.target;
    if (invocation.brainId !== target.brainId || invocation.toolId !== "modality.imagine" || invocation.action !== "discard-retained-data" ||
        JSON.stringify(invocation.arguments) !== JSON.stringify({ target })) throw new Error("Native discard authorization changed its exact reviewed target.");
    const receipt = originalAuthorizedToolIntentReceipt(invocation, executionId, intentPath);
    const value = await this.loadedOwnerSerialRequest<unknown>("discard_inherited_imagination_data", {
      brainId: target.brainId, storagePath: claim.storagePath, target, discardExecutionId: executionId, discardIntentSha256: receipt.sha256
    }, ENGINE_REQUEST_NO_DEADLINE, signal, { requestId: `media-discard-${target.discardNonce}`, brainId: target.brainId,
      turnId: target.streamId, owner: "modality", label: "Discard confirmed temporary media" }, "Retained media discard");
    claim.require(this, this.child); requireNativeImaginationDiscardApproval(approval, target);
    return checkedNativeImaginationDiscardAck(value, target, executionId);
  }

  async awaitInlineArtifact(params: Record<string, unknown>, signal?: AbortSignal): Promise<boolean | InheritedImaginationFileClaim | InheritedImaginationContinuationClaim> {
    if (typeof params.neuralActionId !== "string") return false;
    let owned: { streamId?: string } | undefined;
    const child = this.child;
    let nativeExpected = false;
    try {
      while (true) {
        signal?.throwIfAborted();
        const state = await this.rawRequest("inline_generation_status", params, 10_000, undefined, true) as {
          exists: boolean; brainId?: string; neuralActionId?: string; started?: boolean; ready?: boolean; cancelled?: boolean; streamId?: string;
          kind?: string; sourceResultBytes?: number; sourceResultSha256?: string; artifactSha256?: string; artifactBytes?: number; ownerNonce?: string;
          continuation?: string; intentSha256?: string; authorizationExecutionId?: string | null; operationId?: string | null;
        };
        if (!state || typeof state.exists !== "boolean" || state.exists &&
          (state.brainId !== params.brainId || state.neuralActionId !== params.neuralActionId ||
           typeof state.streamId !== "string" || typeof state.ready !== "boolean" || typeof state.cancelled !== "boolean")) {
          throw new Error("Inline artifact status has a different owned request.");
        }
        if (state.kind === "native-inherited-file") nativeExpected = true;
        if (!state.exists) {
          if (nativeExpected) throw new NativeImaginationReceiveUnqualified("The retained native artifact owner is unavailable; it will not be regenerated.");
          return false;
        }
        owned = state;
        if (state.cancelled) throw new Error("This exact inline artifact was cancelled.");
        if (nativeExpected && !state.ready && state.continuation !== undefined) {
          if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable ||
              state.kind !== "native-inherited-file")
            throw new NativeImaginationReceiveUnqualified("Retained native media no longer has the same loaded owner.");
          if (state.continuation === "started-uncertain")
            throw new NativeImaginationReceiveUnqualified("This native operation started without a committed artifact; it will not be regenerated.");
          if (state.continuation !== "deferred-current-parent")
            throw new NativeImaginationReceiveUnqualified("Unknown native continuation cannot fall back to another generation.");
          if (state.authorizationExecutionId === null)
            throw new NativeImaginationReceiveUnqualified("This retained native operation still needs its original authorization.");
          const request = checkedInheritedImaginationContinuation({ brainId: state.brainId, storagePath: params.storagePath,
            streamId: state.streamId, neuralActionId: state.neuralActionId,
            authorizationExecutionId: state.authorizationExecutionId, ownerNonce: state.ownerNonce, intentSha256: state.intentSha256 });
          return InheritedImaginationContinuationClaim.fromLoadedStatus(nativeContinuationClaimKey, this, child, request);
        }
        if (state.ready && nativeExpected) {
          if (this.workerRole !== "neural" || !child || this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable ||
              state.kind !== "native-inherited-file" || !Number.isSafeInteger(state.sourceResultBytes) || Number(state.sourceResultBytes) < 1 ||
              !Number.isSafeInteger(state.artifactBytes) || Number(state.artifactBytes) < 1 ||
              typeof state.ownerNonce !== "string" || !/^[a-f0-9]{32}$/.test(state.ownerNonce) ||
              typeof state.sourceResultSha256 !== "string" || !/^[a-f0-9]{64}$/.test(state.sourceResultSha256) ||
              typeof state.artifactSha256 !== "string" || !/^[a-f0-9]{64}$/.test(state.artifactSha256))
            throw new NativeImaginationReceiveUnqualified("Native artifact status lost its original immutable source descriptor.");
          return InheritedImaginationFileClaim.fromLoadedStatus(nativeFileClaimKey, this, child, {
            brainId: String(state.brainId), streamId: String(state.streamId), neuralActionId: String(state.neuralActionId),
            sourceResultBytes: Number(state.sourceResultBytes), sourceResultSha256: state.sourceResultSha256,
            artifactSha256: state.artifactSha256, artifactBytes: Number(state.artifactBytes), ownerNonce: state.ownerNonce });
        }
        if (state.ready) {
          if (state.kind !== undefined) throw new NativeImaginationReceiveUnqualified("Unknown artifact owner cannot fall back to generation.");
          return true;
        }
        await new Promise<void>((resolve, reject) => {
          const stop = (): void => { clearTimeout(timer); signal?.removeEventListener("abort", stop); reject(new Error("Inline artifact wait cancelled.")); };
          const timer = setTimeout(() => { signal?.removeEventListener("abort", stop); resolve(); }, 100);
          signal?.addEventListener("abort", stop, { once: true });
          if (signal?.aborted) stop();
        });
      }
    } catch (error) {
      if (signal?.aborted && owned?.streamId && typeof params.brainId === "string") {
        await this.cancelInlineGeneration(params.brainId, owned.streamId, String(params.neuralActionId)).catch(() => undefined);
      }
      throw error;
    }
  }

  /** Continue only the original serial operation, then acquire a separate immutable FILE expectation. */
  async continueInheritedImaginationClaim(expectation: InheritedImaginationContinuationClaim,
    signal: AbortSignal): Promise<InheritedImaginationFileClaim> {
    if (!nativeContinuationClaims.has(expectation))
      throw new NativeImaginationReceiveUnqualified("Native continuation requires its original loaded-status expectation.");
    const child = this.child;
    expectation.require(this, child);
    signal.throwIfAborted();
    await this.continueInheritedImagination(expectation.request, signal);
    expectation.require(this, this.child);
    const next = await this.awaitInlineArtifact({ ...expectation.request }, signal);
    expectation.require(this, this.child);
    if (!(next instanceof InheritedImaginationFileClaim) || next.source.brainId !== expectation.request.brainId ||
        next.source.streamId !== expectation.request.streamId || next.source.neuralActionId !== expectation.request.neuralActionId)
      throw new NativeImaginationReceiveUnqualified("The same native continuation has no committed original artifact; no replacement will be generated.");
    next.require(this, child);
    return next;
  }

  /** File-only control/read: no serial neural call, Load or generation fallback. */
  async claimInheritedImaginationArtifact(expectation: InheritedImaginationFileClaim, params: Record<string, unknown>,
    signal?: AbortSignal): Promise<unknown> {
    const child = this.child, source = expectation.source;
    const request = Object.freeze({ brainId: params.brainId, neuralActionId: params.neuralActionId,
      jobId: params.jobId, storagePath: params.storagePath, modality: params.modality });
    const requireCurrent = (): void => {
      expectation.require(this, this.child);
      if (this.workerRole !== "neural" || this.child !== child || this.starting || this.terminating || this.stopping)
        throw new NativeImaginationReceiveUnqualified("Native file receive lost its same current worker.");
      if (Object.keys(request).some(key => params[key] !== request[key as keyof typeof request]))
        throw new NativeImaginationReceiveUnqualified("Native file receive changed its original Main request during admission.");
    };
    requireCurrent(); signal?.throwIfAborted();
    if (!this.nativeImaginationReceiveAdmission || !child?.pid || params.brainId !== source.brainId ||
        params.neuralActionId !== source.neuralActionId || typeof params.storagePath !== "string" || !isAbsolute(params.storagePath) ||
        typeof params.jobId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(params.jobId) ||
        !["image", "audio", "video"].includes(String(params.modality)))
      throw new NativeImaginationReceiveUnqualified("Native file receive awaits its actual Main allocation provider and exact request.");
    const forecastBytes = nativeImaginationReceiveForecast(source.sourceResultBytes) + Buffer.byteLength(params.storagePath, "utf8") * 16;
    if (!Number.isSafeInteger(forecastBytes)) throw new NativeImaginationReceiveUnqualified("Native path/result receive exceeds exact allocation arithmetic.");
    const lease = await this.nativeImaginationReceiveAdmission(Object.freeze({ purpose: "result-file", brainId: source.brainId,
      sourceId: `${source.streamId}:${source.neuralActionId}:${source.ownerNonce}`, sourceSha256: source.sourceResultSha256,
      bodyBytes: source.sourceResultBytes, forecastBytes }), child.pid, requireCurrent);
    let receive: NativeImaginationReceive | undefined;
    try {
      requireCurrent(); signal?.throwIfAborted();
      receive = NativeImaginationReceive.prepare(source, lease);
      const target = { brainId: source.brainId, streamId: source.streamId, neuralActionId: source.neuralActionId,
        jobId: params.jobId, storagePath: params.storagePath, ownerNonce: source.ownerNonce, sourceResultSha256: source.sourceResultSha256 };
      let value = await this.rawRequest("claim_inherited_imagination", target, ENGINE_REQUEST_NO_DEADLINE, undefined, true) as Record<string, unknown>;
      requireCurrent(); receive.require(); signal?.throwIfAborted();
      while (value?.format === "omni-ultra-inherited-imagination-copy-pending") {
        if (Object.keys(value).sort().join(",") !== "artifactBytes,artifactSha256,brainId,copyChunkBytes,copyOffset,format,neuralActionId,ownerNonce,sourceResultSha256,streamId,version" ||
            value.version !== 1 || value.brainId !== source.brainId || value.streamId !== source.streamId || value.neuralActionId !== source.neuralActionId ||
            value.ownerNonce !== source.ownerNonce || value.sourceResultSha256 !== source.sourceResultSha256 || value.artifactSha256 !== source.artifactSha256 ||
            value.artifactBytes !== source.artifactBytes || value.copyChunkBytes !== 65536 || !Number.isSafeInteger(value.copyOffset) ||
            Number(value.copyOffset) < 0 || Number(value.copyOffset) >= source.artifactBytes)
          throw new Error("Native artifact copy lost its actual bounded destination frontier.");
        const offset = Number(value.copyOffset), count = Math.min(65536, source.artifactBytes - offset);
        requireCurrent(); receive.require(); signal?.throwIfAborted();
        const next = await this.rawRequest("copy_inherited_imagination_artifact", {
          brainId: source.brainId, streamId: source.streamId, neuralActionId: source.neuralActionId,
          ownerNonce: source.ownerNonce, sourceResultSha256: source.sourceResultSha256, offset, count
        }, ENGINE_REQUEST_NO_DEADLINE, undefined, true) as Record<string, unknown>;
        requireCurrent(); receive.require(); signal?.throwIfAborted();
        if (next?.format === "omni-ultra-inherited-imagination-copy-pending" &&
            (!Number.isSafeInteger(next.copyOffset) || Number(next.copyOffset) <= offset || Number(next.copyOffset) > offset + count))
          throw new Error("Native artifact copy did not acknowledge its exact next bounded span.");
        value = next;
      }
      if (!value || Object.keys(value).sort().join(",") !== "delivery,format,ownerNonce,sourceResultBytes,sourceResultSha256,version" ||
          value.format !== "omni-ultra-inherited-imagination-file-claim" || value.version !== 1 ||
          value.ownerNonce !== source.ownerNonce || value.sourceResultBytes !== source.sourceResultBytes || value.sourceResultSha256 !== source.sourceResultSha256)
        throw new NativeImaginationReceiveUnqualified("Native file claim returned another immutable source.");
      const delivery = checkedInheritedImaginationDelivery(value.delivery);
      for (let offset = 0; offset < source.sourceResultBytes;) {
        requireCurrent(); receive.require(); signal?.throwIfAborted();
        const count = Math.min(65536, source.sourceResultBytes - offset);
        const chunk = await this.rawRequest("read_inherited_imagination_result", {
          brainId: source.brainId, streamId: source.streamId, neuralActionId: source.neuralActionId, ownerNonce: source.ownerNonce,
          sourceResultSha256: source.sourceResultSha256, offset, count
        }, ENGINE_REQUEST_NO_DEADLINE, undefined, true) as Record<string, unknown>;
        requireCurrent(); receive.require(); signal?.throwIfAborted();
        if (!chunk || Object.keys(chunk).sort().join(",") !== "brainId,bytes,dataBase64,format,neuralActionId,offset,ownerNonce,sourceResultSha256,streamId,version" ||
            chunk.format !== "omni-ultra-inherited-imagination-result-chunk" || chunk.version !== 1 || chunk.brainId !== source.brainId ||
            chunk.streamId !== source.streamId || chunk.neuralActionId !== source.neuralActionId || chunk.ownerNonce !== source.ownerNonce ||
            chunk.sourceResultSha256 !== source.sourceResultSha256 || chunk.offset !== offset || chunk.bytes !== count ||
            typeof chunk.dataBase64 !== "string" || chunk.dataBase64.length > 87384 ||
            !/^[A-Za-z0-9+/]*={0,2}$/.test(chunk.dataBase64)) throw new Error("Native result chunk lost its exact immutable interval.");
        const bytes = Buffer.from(chunk.dataBase64, "base64");
        if (bytes.length !== count || bytes.toString("base64") !== chunk.dataBase64) throw new Error("Native result chunk is not exact canonical base64.");
        receive.append(offset, bytes); offset += count;
      }
      const output = receive.finish(delivery, params.storagePath);
      if (output.modality !== params.modality) throw new Error("Native file result changed its original requested modality.");
      requireCurrent(); receive.require();
      return output;
    } catch (error) {
      const original = receive ?? (error instanceof NativeImaginationReceiveCleanupPending ? error.receive : undefined);
      try { if (original) await original.abandonUnusedReceive(); else await lease.endAllocationPhase(); }
      catch (cleanup) {
        if (original) throw new NativeImaginationReceiveCleanupPending(original, { operationError: error, cleanupError: cleanup });
        const pending = new NativeImaginationReceiveUnqualified("Native receive retains its exact registry lease after pre-copy cleanup failure.");
        Object.assign(pending, { operationError: error, cleanupError: cleanup, retirementOwner: lease });
        throw pending;
      }
      throw error;
    }
  }

  async withInheritedImaginationPublicationRead<T>(source: { brainId: string; evidenceId: string; evidenceSha256: string;
    delivery?: InheritedImaginationDelivery }, operation: () => Promise<T>): Promise<T> {
    const child = this.child;
    const requireCurrent = (): void => {
      if (this.workerRole !== "neural" || !child?.pid || this.child !== child || child.killed || child.exitCode !== null ||
          !child.stdin.writable || this.starting || this.terminating || this.stopping)
        throw new NativeImaginationReceiveUnqualified("Native publication reads require the same already-loaded owner.");
    };
    requireCurrent();
    if (!this.nativeImaginationReceiveAdmission || !/^[a-f0-9]{64}$/.test(source.evidenceId) || !/^[a-f0-9]{64}$/.test(source.evidenceSha256))
      throw new NativeImaginationReceiveUnqualified("Native publication reads await their actual Main allocation provider.");
    const provider = this.nativeImaginationReceiveAdmission;
    return withNativeImaginationPublicationRead(source.brainId, source.delivery, async bytes => {
      requireCurrent();
      const lease = await provider(Object.freeze({ purpose: "publication-proof", brainId: source.brainId,
        sourceId: source.evidenceId, sourceSha256: source.evidenceSha256, bodyBytes: 0, forecastBytes: bytes }), child!.pid!, requireCurrent);
      requireCurrent(); return lease;
    }, async () => { requireCurrent(); const result = await operation(); requireCurrent(); return result; });
  }

  /** Drain only the existing serial owner after real host publication. */
  async acknowledgeInheritedImagination(publication: NativeImaginationPublication, signal: AbortSignal): Promise<void> {
    if (!(publication instanceof NativeImaginationPublication)) throw new Error("Native acknowledgement needs its actual Main publication witness.");
    const child = this.child, params = publication.targetParameters();
    const beforeDispatch = async (): Promise<void> => {
      await this.withInheritedImaginationPublicationRead({ brainId: publication.delivery.brainId, evidenceId: publication.evidenceId,
        evidenceSha256: publication.evidenceSha256, delivery: publication.delivery }, () => publication.parameters());
    };
    const result = await this.loadedOwnerSerialRequest<unknown>("acknowledge_inherited_imagination", params, ENGINE_REQUEST_NO_DEADLINE, signal,
      { requestId: `native-imagination-receipt-${randomUUID()}`, brainId: publication.delivery.brainId,
        owner: "inspection", label: "Confirm retained native artifact publication", beforeDispatch }, "Native imagination receipt");
    if (!child || this.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable)
      throw new Error("Native acknowledgement returned from another worker owner.");
    await publication.acknowledged(result);
  }

  /**
   * Ask one optional background operation to stop without waiting behind the
   * worker's serial RPC queue. The existing cooperative cancellation path
   * preserves its last atomic checkpoint and pending replay record.
   */
  cancelBackgroundRequest(brainId: string, method: string): boolean {
    let cancelled = false;
    for (const reservation of this.requestReservations) {
      if (
        reservation.priority !== "background" ||
        reservation.brainId !== brainId ||
        reservation.method !== method ||
        reservation.cancelled
      ) continue;
      reservation.cancelled = true;
      reservation.cancellationPhase = reservation.dispatched ? "running" : "queued";
      reservation.controller.abort(
        new Error(`Worker request "${method}" was cancelled by learning pause.`)
      );
      cancelled = true;
    }
    return cancelled;
  }

  /**
   * Give interactive/build work precedence over optional prompt-free activity.
   *
   * Background requests never accumulate behind other reservations. Cooperative
   * work, including prompt-free cognition, retains the warm owner until its
   * suspension/save boundary settles. Only noncooperative background work uses
   * the existing supervised replacement path.
   */
  private async claimForegroundWorker(): Promise<void> {
    const background = [...this.requestReservations].filter(
      (reservation) => reservation.priority === "background"
    );
    for (const reservation of background) {
      reservation.cancelled = true;
      reservation.cancellationPhase = reservation.dispatched
        ? "running"
        : "queued";
      if (!reservation.controller.signal.aborted) {
        reservation.controller.abort(
          new Error(`Worker request "${reservation.method}" was cancelled.`)
        );
      }
    }
    if (this.activeRequest?.priority !== "background") return;
    if (COOPERATIVE_CANCEL_METHODS.has(this.activeRequest.method)) {
      await this.activeRequest.settled;
      return;
    }
    if (!this.backgroundPreemption) {
      const operation = this.interruptAndRestart()
        .then(() => undefined)
        .finally(() => {
          if (this.backgroundPreemption === operation) {
            this.backgroundPreemption = undefined;
          }
        });
      this.backgroundPreemption = operation;
    }
    await this.backgroundPreemption;
  }

  /**
   * Run a request while receiving only its correlated worker notifications.
   *
   * Worker contract: the request contains `streamId`; notifications must echo
   * it and use a strictly increasing non-negative integer `sequence`. Duplicate
   * or out-of-order notifications are ignored before reaching application code.
   */
  async requestStream<T>(
    method: string,
    params: Record<string, unknown>,
    onEvent: (event: EngineEvent) => void,
    timeoutMs = 120_000,
    signal?: AbortSignal,
    requestedStreamId?: string,
    priority: EngineRequestPriority = "foreground",
    context?: EngineRequestContext
  ): Promise<T> {
    const streamId = requestedStreamId?.trim() || randomUUID();
    const brainId = typeof params.brainId === "string" ? params.brainId : undefined;
    let lastSequence = -1;
    let callbackFailure: unknown;
    let callbackFailed = false;
    const listener = (event: EngineEvent): void => {
      if (event.streamId !== streamId || brainId !== undefined && event.brainId !== brainId) return;
      if (
        typeof event.sequence !== "number" ||
        !Number.isSafeInteger(event.sequence) ||
        event.sequence < 0 ||
        event.sequence <= lastSequence
      ) {
        return;
      }
      lastSequence = event.sequence;
      if (callbackFailed) return;
      try { onEvent(event); } catch (error) { callbackFailure = error; callbackFailed = true; }
    };
    this.on("event", listener);
    try {
      const result = await this.request<T>(
        method,
        { ...params, streamId },
        timeoutMs,
        signal,
        priority,
        context
      );
      // A malformed observer event must reject this owned operation, never
      // escape EventEmitter as a process-wide uncaught exception. Finish the
      // existing native receipt first so the caller can reconcile it without
      // killing a worker or replaying its already completed effects.
      if (callbackFailed) throw callbackFailure;
      return result;
    } finally {
      this.off("event", listener);
    }
  }

  async tryRequest<T>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = 120_000,
    signal?: AbortSignal,
    priority: EngineRequestPriority = "foreground",
    context?: EngineRequestContext
  ): Promise<T | undefined> {
    try {
      return await this.request<T>(method, params, timeoutMs, signal, priority, context);
    } catch (error) {
      this.lastError = messageFromError(error);
      return undefined;
    }
  }

  async tryRequestStream<T>(
    method: string,
    params: Record<string, unknown>,
    onEvent: (event: EngineEvent) => void,
    timeoutMs = 120_000,
    signal?: AbortSignal,
    streamId?: string,
    priority: EngineRequestPriority = "foreground",
    context?: EngineRequestContext
  ): Promise<T | undefined> {
    try {
      return await this.requestStream<T>(
        method,
        params,
        onEvent,
        timeoutMs,
        signal,
        streamId,
        priority,
        context
      );
    } catch (error) {
      this.lastError = messageFromError(error);
      return undefined;
    }
  }

  async health(): Promise<EngineHealth> {
    let restarting = Boolean(this.terminating || this.starting);
    const started = await this.start();
    if (started) {
      const result = await this.tryRequest<Record<string, unknown>>("health", {}, 10_000);
      if (result) {
        return {
          ready: true,
          worker: "python",
          protocolVersion: PROTOCOL_VERSION,
          detail:
            typeof result.detail === "string"
              ? result.detail
              : "Python neural worker is ready.",
          pid: this.child?.pid
        };
      }
      restarting = true;
    }
    return {
      ready: false,
      worker: "unavailable",
      protocolVersion: PROTOCOL_VERSION,
      // Full process stderr and traceback remain in lastError/recentStderr and
      // the emitted exit diagnostic. Health is a compact user-facing surface,
      // not a log transport or multi-line progress report.
      detail:
        restarting || /(?:stopped|exited|cancelled|killed)/i.test(this.lastError)
          ? "Neural engine restarting…"
          : "Neural engine unavailable."
    };
  }

  async stop(): Promise<void> {
    if (HOST_COMPUTE_SCOPE.getStore() === this) throw new Error("The local teacher must release its host-compute owner before native shutdown.");
    if (this.stopping) return;
    this.stopping = true;
    try {
      if (this.sdkSetupController) {
        this.sdkSetupController.abort(new Error("Studio is shutting down; accelerator SDK setup was cancelled."));
        await this.starting;
      }
      const hosts = [...this.hostComputeReservations];
      for (const reservation of hosts) reservation.controller.abort(new Error("Studio is shutting down; stop the owned local teacher child before releasing compute."));
      await Promise.allSettled(hosts.map(entry => entry.settled));
      const inspection = this.inspectionWorker;
      this.inspectionWorker = undefined;
      if (inspection) await inspection.stop();
      if (this.child && !this.child.killed && this.child.exitCode === null) {
        await this.rawRequest("shutdown", {}, 1_500).catch(() => undefined);
      }
      await this.terminateChild();
    } finally {
      this.stopping = false;
    }
  }

  async interruptAndRestart(): Promise<boolean> {
    if (this.stopping) return false;
    this.stopping = true;
    try {
      // Long neural methods occupy the worker's serial JSON-RPC loop, so a
      // cancel RPC cannot be observed until the work is already finished.
      // Terminating the supervised process discards the unpromoted in-memory
      // candidate while the last atomic safe-tensor checkpoint stays intact.
      await this.terminateChild();
    } finally {
      this.stopping = false;
    }
    return this.start();
  }

  private handleClose(
    lifecycle: ChildLifecycle,
    code: number | null,
    signal: NodeJS.Signals | null
  ): void {
    const { child } = lifecycle;
    if (lifecycle.settled) return;
    lifecycle.settled = true;
    if (lifecycle.forcedClose) clearTimeout(lifecycle.forcedClose);
    child.stdout.removeListener("data", lifecycle.stdoutListener);
    child.stderr.removeListener("data", lifecycle.stderrListener);
    const exitDetail = `Worker exited with code ${String(code)} and signal ${String(signal)}.`;
    const detail = lifecycle.processError
      ? `${lifecycle.processError}\n${exitDetail}`
      : exitDetail;
    const stderr = lifecycle.stderr.filter(Boolean).join("\n").slice(-8_000);
    const diagnostic = stderr ? `${detail}\nWorker stderr:\n${stderr}` : detail;
    if (stderr || lifecycle.processError) {
      // Internal-only diagnostic channel. The bootstrap logger records this;
      // health/UI responses deliberately never include it.
      this.emit("diagnostic", diagnostic);
    }
    try {
      if (typeof child.exitCode === "number" || typeof child.signalCode === "string") {
        this.emit("worker-closed", { pid: child.pid });
      }
      if (this.child !== child) return;
      this.lastError = diagnostic;
      this.rejectPendingForChild(child, new Error(diagnostic));
      this.child = undefined;
      if (this.lifecycle === lifecycle) this.lifecycle = undefined;
      if (!this.stopping) this.emit("exit", diagnostic);
    } finally {
      lifecycle.resolveClosed();
    }
  }

  private terminateChild(force = false): Promise<void> {
    if (this.terminating) {
      if (
        force &&
        this.terminatingChild &&
        this.terminatingChild.exitCode === null
      ) {
        this.terminatingChild.kill("SIGKILL");
      }
      return this.terminating;
    }
    const child = this.child;
    if (!child) return Promise.resolve();
    const lifecycle = this.lifecycle?.child === child ? this.lifecycle : undefined;
    this.child = undefined;
    this.terminatingChild = child;
    this.rejectPendingForChild(child, new Error("Python worker was stopped."));
    const terminate = async (): Promise<void> => {
      if (child.exitCode === null && (force || !child.killed)) {
        if (force) child.kill("SIGKILL");
        else child.kill();
      }
      await new Promise<void>((resolveClose, rejectClose) => {
        let finished = false;
        let forceTimeout: NodeJS.Timeout | undefined;
        let gracefulTimeout: NodeJS.Timeout;
        const finish = (): void => {
          if (finished) return;
          finished = true;
          clearTimeout(gracefulTimeout);
          if (forceTimeout) clearTimeout(forceTimeout);
          if (lifecycle) {
            this.handleClose(lifecycle, child.exitCode, child.signalCode);
          } else {
            child.removeListener("close", finish);
          }
          resolveClose();
        };
        gracefulTimeout = setTimeout(() => {
          if (child.exitCode === null) child.kill("SIGKILL");
          forceTimeout = setTimeout(() => {
            if (child.exitCode === null && child.signalCode === null) {
              this.unacknowledgedChild = child;
              child.removeListener("close", finish);
              rejectClose(
                new Error(
                  `Python worker PID ${String(child.pid ?? "unknown")} did not acknowledge termination.`
                )
              );
              return;
            }
            finish();
          }, 1_000);
        }, force ? 250 : 2_000);
        if (lifecycle) {
          void lifecycle.closed.then(finish);
        } else {
          child.once("close", finish);
        }
      });
    };
    const operation = terminate().finally(() => {
      if (this.lifecycle === lifecycle) this.lifecycle = undefined;
      if (this.terminatingChild === child) this.terminatingChild = undefined;
      if (this.terminating === operation) this.terminating = undefined;
    });
    this.terminating = operation;
    return operation;
  }
}
/** Trusted launch metadata only; user/renderer environment cannot pick its owner. */
export function managedWorkerMemoryEnvironment(
  environment: NodeJS.ProcessEnv,
  sharedResourceLedgerPath?: string,
  memoryOwnerMode: "app-family" | "brain-worker-family" = "app-family",
  memoryOwnerBrainId?: string,
  memoryOwnerSession?: string
): NodeJS.ProcessEnv {
  const result: NodeJS.ProcessEnv = { ...environment, OMNI_MEMORY_OWNER_PID: String(process.pid) };
  // An inherited shell/renderer variable cannot redirect app quota accounting.
  delete result.OMNI_SHARED_RESOURCE_LEDGER;
  delete result.OMNI_MEMORY_OWNER_SCOPE;
  delete result.OMNI_MEMORY_BRAIN_OWNER_ID;
  delete result.OMNI_MEMORY_BRAIN_WORKER_PID;
  delete result.OMNI_MEMORY_OWNER_SESSION;
  if (memoryOwnerMode === "brain-worker-family") {
    if (!memoryOwnerBrainId || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(memoryOwnerBrainId)) throw new Error("A brain worker launch needs its exact trusted saved owner.");
    if (!memoryOwnerSession || !/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(memoryOwnerSession)) throw new Error("A brain worker launch needs its trusted current inventory session.");
    result.OMNI_MEMORY_OWNER_SCOPE = "brain-worker-family";
    result.OMNI_MEMORY_BRAIN_OWNER_ID = memoryOwnerBrainId;
    result.OMNI_MEMORY_OWNER_SESSION = memoryOwnerSession;
  }
  if (sharedResourceLedgerPath !== undefined) {
    if (!isAbsolute(sharedResourceLedgerPath)) throw new Error("Shared resource ledger must be an absolute trusted path.");
    result.OMNI_SHARED_RESOURCE_LEDGER = resolve(sharedResourceLedgerPath);
  }
  return result;
}
