import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdir, open, rename, rm } from "node:fs/promises";
import { join } from "node:path";
import type { InstanceInheritedExecutions, InstanceLifecycleState, InstanceReconnectRequirement, InstanceResumeFrontier } from "../shared/instanceLifecycle";
import type { InstanceLoadFit, NativeInstanceStatus } from "../shared/instanceLifecycleApi";

interface LifecycleDependencies {
  inspect(brainId: string): Promise<NativeInstanceStatus>;
  fit(brainId: string, native: NativeInstanceStatus): Promise<InstanceLoadFit>;
  load(brainId: string, selected: NativeInstanceStatus): Promise<void>;
  suspend(brainId: string, update: (waitingFor: InstanceLifecycleState["waitingFor"]) => void): Promise<NativeInstanceStatus>;
  resumeBackground?(brainId: string): void;
  releaseDispatch?(brainId: string): void;
}
/** Current Main authority plus the independent persisted auto-load revision. */
export interface InstanceAutoLoadGuard {
  expectedRevision: number;
  signal: AbortSignal;
  assertCurrent(): Promise<void>;
  applying?(): Promise<void>;
}

/** Native observation only; no configured window or published-token guess. */
export function observedInstanceContextMinimum(value: unknown): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

/** Main-only custody; serialization never preserves replacement authority. */
export interface InstanceRuntimeReplacement {
  readonly brainId: string;
  readonly operationId: string;
}
interface RuntimeReplacementState {
  epoch: number;
  initiallyLoaded: boolean;
  acknowledged: boolean;
  suspendRequested: boolean;
  suspended: boolean;
  reloadStarted: boolean;
  closed: boolean;
}

/** Main-only explicit admission. Preferences are installation-local, not model authority. */
export class InstanceLifecycleController {
  private readonly states = new Map<string, InstanceLifecycleState>();
  private readonly operations = new Map<string, Promise<InstanceLifecycleState>>();
  private readonly explicitWarmMiniResumes = new Map<string, { checkpointId: string; rootSha256: string }>();
  private readonly preferenceWrites = new Map<string, Promise<InstanceLifecycleState>>();
  private readonly operationKinds = new Map<string, "load" | "unload">();
  private readonly listeners = new Set<(state: InstanceLifecycleState) => void>();
  private readonly waiters = new Map<string, Set<() => void>>();
  private readonly admitted = new Set<string>();
  private readonly intentEpochs = new Map<string, number>();
  private readonly replacements = new WeakMap<InstanceRuntimeReplacement, RuntimeReplacementState>();
  private readonly activeReplacements = new Map<string, InstanceRuntimeReplacement>();
  private readonly externalReconnect = new Map<string, Map<string, InstanceReconnectRequirement>>();
  constructor(private readonly root: string, private readonly dependencies: LifecycleDependencies) {}

  private newIntent(brainId: string): void {
    this.intentEpochs.set(brainId, (this.intentEpochs.get(brainId) ?? 0) + 1);
  }
  /** Explicit Stop/owner-routing events are intent, unlike harmless status reads. */
  invalidateRuntimeReplacement(brainId: string): void { this.newIntent(brainId); }
  private replacement(token: InstanceRuntimeReplacement): RuntimeReplacementState {
    const current = this.replacements.get(token);
    if (!current || current.closed || this.activeReplacements.get(token.brainId) !== token ||
        current.epoch !== (this.intentEpochs.get(token.brainId) ?? 0)) {
      throw new Error("The actual instance replacement operation was stopped or changed; no runtime will be restarted.");
    }
    return current;
  }
  async beginRuntimeReplacement(brainId: string, operationId: string): Promise<InstanceRuntimeReplacement> {
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(operationId) || this.activeReplacements.has(brainId)) {
      throw new Error("A runtime replacement needs its distinct main-owned operation.");
    }
    const epoch = this.intentEpochs.get(brainId) ?? 0;
    const state = await this.status(brainId);
    if (this.operations.has(brainId) || epoch !== (this.intentEpochs.get(brainId) ?? 0) || this.activeReplacements.has(brainId)) {
      throw new Error("The instance changed while its replacement boundary was captured.");
    }
    if (state.learnedRuntimeResident && !this.isLoaded(brainId)) throw new Error("Unload the unadmitted native owner before selecting a replacement.");
    const token = Object.freeze({ brainId, operationId });
    this.replacements.set(token, { epoch, initiallyLoaded: this.isLoaded(brainId) && state.learnedRuntimeResident,
      acknowledged: false, suspendRequested: false, suspended: false, reloadStarted: false, closed: false });
    this.activeReplacements.set(brainId, token);
    return token;
  }
  requireRuntimeReplacement(token: InstanceRuntimeReplacement): void { this.replacement(token); }
  runtimeReplacementWasLoaded(token: InstanceRuntimeReplacement): boolean { return this.replacement(token).initiallyLoaded; }
  runtimeReplacementPhase(token: InstanceRuntimeReplacement): "captured" | "suspending" | "suspended" | "reloading" {
    const current = this.replacement(token);
    return current.reloadStarted ? "reloading" : current.suspended ? "suspended" : current.suspendRequested ? "suspending" : "captured";
  }
  /** Called only by the host's real suspend RPC ACK before retiring its worker. */
  acknowledgeReplacementRelease(token: InstanceRuntimeReplacement, result: NativeInstanceStatus): void {
    const state = this.replacement(token);
    if (!state.suspendRequested || result.brainId !== token.brainId ||
        result.unloaded !== true || result.learnedRuntimeResident !== false) {
      throw new Error("Runtime replacement has no matching native unload acknowledgement.");
    }
    state.acknowledged = true;
  }
  async suspendRuntimeReplacement(token: InstanceRuntimeReplacement): Promise<InstanceLifecycleState> {
    const current = this.replacement(token);
    if (!current.initiallyLoaded) {
      const state = await this.status(token.brainId);
      this.replacement(token);
      if (state.learnedRuntimeResident || this.operations.has(token.brainId)) throw new Error("The unloaded replacement acquired another runtime owner.");
      // There was no learned owner to retire. Do not fabricate a native
      // suspend ACK or start/load a model just to obtain one.
      current.suspended = true;
      return state;
    }
    current.suspendRequested = true;
    let state: InstanceLifecycleState;
    try { state = await this.unload(token.brainId, token); }
    finally { current.suspendRequested = false; }
    this.replacement(token);
    if (!current.acknowledged || state.learnedRuntimeResident || !["unloaded", "suspended"].includes(state.phase)) {
      throw new Error("Runtime replacement waits for its actual correlated unload ACK.");
    }
    current.suspended = true;
    return state;
  }
  async reloadRuntimeReplacement(token: InstanceRuntimeReplacement): Promise<InstanceLifecycleState> {
    const current = this.replacement(token);
    if (!current.suspended || current.initiallyLoaded && !current.acknowledged || current.reloadStarted) throw new Error("Runtime replacement has not retired its original owner or already consumed reload authority.");
    current.reloadStarted = true;
    if (!current.initiallyLoaded) return this.status(token.brainId);
    return this.load(token.brainId, undefined, token);
  }
  endRuntimeReplacement(token: InstanceRuntimeReplacement): void {
    const state = this.replacements.get(token);
    if (state) state.closed = true;
    if (this.activeReplacements.get(token.brainId) === token) this.activeReplacements.delete(token.brainId);
  }

  onChange(listener: (state: InstanceLifecycleState) => void): () => void {
    this.listeners.add(listener); return () => { this.listeners.delete(listener); };
  }
  isLoaded(brainId: string): boolean {
    return this.admitted.has(brainId) && this.states.get(brainId)?.phase === "loaded";
  }
  canRun(brainId: string, turnId?: string): boolean {
    const state = this.states.get(brainId), frontier = state?.resume;
    const inherited = state?.inheritedExecutions;
    const next = inherited?.entries.find((entry) => entry.status === "queued" || entry.status === "suspended");
    return this.isLoaded(brainId) && (!(frontier || inherited?.rootMutationHeld) || state?.resumeCompatibility?.compatible !== false) && (!frontier || frontier.turnId === turnId) &&
      (!inherited?.rootMutationHeld || next?.turnId === turnId);
  }
  requireLoaded(brainId: string, turnId?: string): void {
    if (this.states.get(brainId)?.resumeCompatibility?.compatible === false) throw new Error(this.states.get(brainId)!.resumeCompatibility!.reason ?? "The exact saved execution is incompatible with this runtime.");
    if (!this.canRun(brainId, turnId)) throw new Error("Load this instance and continue its saved turn before starting new neural work. Unload preserves its supported paused turn.");
  }
  ownsExplicitWarmMiniResume(brainId: string, checkpointId: string, rootSha256: string): boolean {
    const admitted = this.explicitWarmMiniResumes.get(brainId);
    return this.isLoaded(brainId) && this.states.get(brainId)?.resume?.checkpointId === checkpointId &&
      admitted?.checkpointId === checkpointId && admitted.rootSha256 === rootSha256;
  }
  ownsLoadedResume(brainId: string, frontier: InstanceResumeFrontier): boolean {
    const selected = this.states.get(brainId)?.resume;
    return this.canRun(brainId, frontier.turnId) && selected?.checkpointId === frontier.checkpointId &&
      selected.turnId === frontier.turnId && selected.inputSha256 === frontier.inputSha256 && selected.phase === frontier.phase &&
      selected.exactSupportedResume === true && selected.lastStreamSequence === frontier.lastStreamSequence &&
      selected.sampledTokens === frontier.sampledTokens && selected.publishedTokens === frontier.publishedTokens;
  }
  rememberReconnect(brainId: string, requirement: InstanceReconnectRequirement): void {
    const entries = this.externalReconnect.get(brainId) ?? new Map<string, InstanceReconnectRequirement>();
    entries.set(requirement.id, requirement); this.externalReconnect.set(brainId, entries);
  }
  acknowledgeReconnect(brainId: string, ids: readonly string[]): void {
    for (const id of ids) this.externalReconnect.get(brainId)?.delete(id);
    const current = this.states.get(brainId);
    if (current && ids.length) this.update(brainId, { reconnect: current.reconnect.filter((entry) => !ids.includes(entry.id)) });
  }
  private reconnect(brainId: string, native: NativeInstanceStatus): InstanceReconnectRequirement[] {
    return [...new Map([...native.reconnect, ...(this.externalReconnect.get(brainId)?.values() ?? [])].map((entry) => [entry.id, entry])).values()];
  }
  private preferencePath(brainId: string): string {
    if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(brainId)) throw new Error("Invalid instance identity.");
    return join(this.root, ".instance-lifecycle", `${brainId}.json`);
  }
  private async initial(brainId: string): Promise<InstanceLifecycleState> {
    const existing = this.states.get(brainId); if (existing) return existing;
    const { enabled: autoLoad } = await this.autoLoadPreferences(brainId);
    const state: InstanceLifecycleState = { brainId, phase: "unloaded", autoLoad, revision: 0,
      updatedAt: new Date().toISOString(), learnedRuntimeResident: false, pausedJobIds: [], reconnect: [] };
    // Concurrent no-load reads must not overwrite a newer transition.
    if (!this.states.has(brainId)) this.states.set(brainId, state);
    return this.states.get(brainId)!;
  }
  async autoLoadPreferences(brainId: string): Promise<{ brainId: string; enabled: boolean; revision: number }> {
    const path = this.preferencePath(brainId);
    try {
      const directory = await lstat(join(this.root, ".instance-lifecycle"));
      if (!directory.isDirectory() || directory.isSymbolicLink()) throw new Error("Invalid local lifecycle directory.");
      const info = await lstat(path);
      if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || info.size > 4096) throw new Error("Invalid local lifecycle preference.");
      const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
      let text: string;
      try {
        const before = await file.stat();
        if (!before.isFile() || before.dev !== info.dev || before.ino !== info.ino || before.size !== info.size || before.nlink !== 1) throw new Error("Local lifecycle preference changed before reading.");
        const bytes = Buffer.alloc(before.size); let offset = 0;
        while (offset < bytes.length) { const part = await file.read(bytes, offset, bytes.length - offset, offset); if (!part.bytesRead) break; offset += part.bytesRead; }
        const after = await file.stat(), current = await lstat(path);
        if (offset !== before.size || after.size !== before.size || after.mtimeMs !== before.mtimeMs || after.ctimeMs !== before.ctimeMs ||
            current.isSymbolicLink() || current.dev !== before.dev || current.ino !== before.ino || current.size !== before.size || current.nlink !== 1 ||
            current.mtimeMs !== before.mtimeMs || current.ctimeMs !== before.ctimeMs)
          throw new Error("Local lifecycle preference changed while reading.");
        text = bytes.toString("utf8");
      } finally { await file.close(); }
      const value = JSON.parse(text) as Record<string, unknown>;
      if (value.version !== 1 || value.brainId !== brainId || typeof value.autoLoad !== "boolean" ||
          value.revision !== undefined && (typeof value.revision !== "number" || !Number.isSafeInteger(value.revision) || value.revision < 0))
        throw new Error("Invalid local lifecycle preference.");
      return { brainId, enabled: value.autoLoad, revision: value.revision === undefined ? 0 : value.revision as number };
    } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    return { brainId, enabled: false, revision: 0 };
  }
  private update(brainId: string, patch: Partial<InstanceLifecycleState>): InstanceLifecycleState {
    const prior = this.states.get(brainId)!;
    const next = { ...prior, ...patch, brainId, revision: prior.revision + 1, updatedAt: new Date().toISOString() };
    this.states.set(brainId, next);
    for (const listener of this.listeners) listener(structuredClone(next));
    return structuredClone(next);
  }
  async status(brainId: string): Promise<InstanceLifecycleState> {
    const prior = await this.initial(brainId);
    if (this.operations.has(brainId)) return structuredClone(this.states.get(brainId)!);
    let native: NativeInstanceStatus;
    try { native = await this.dependencies.inspect(brainId); }
    catch (error) {
      if (!this.operations.has(brainId) && this.states.get(brainId)?.revision === prior.revision) {
        this.update(brainId, { minimumContextTokens: undefined });
      }
      throw error;
    }
    if (this.operations.has(brainId) || this.states.get(brainId)?.revision !== prior.revision) return structuredClone(this.states.get(brainId)!);
    if (native.brainId !== brainId) {
      this.update(brainId, { minimumContextTokens: undefined });
      throw new Error("Native lifecycle owner mismatch.");
    }
    if (!native.learnedRuntimeResident) this.admitted.delete(brainId);
    const state = this.update(brainId, { learnedRuntimeResident: native.learnedRuntimeResident,
      minimumContextTokens: observedInstanceContextMinimum(native.minimumContextTokens),
      phase: this.isLoaded(brainId) ? "loaded" : native.learnedRuntimeResident && (native.waitingFor || prior.phase === "suspending")
        ? "suspending" : (native.resume || native.inheritedExecutions?.pending) && (!native.learnedRuntimeResident || prior.phase === "suspended") ? "suspended" : "unloaded",
      resume: native.resume, resumeCompatibility: native.resumeCompatibility, inheritedExecutions: native.inheritedExecutions,
      explicitResumeRequired: native.explicitResumeRequired,
      reconnect: this.reconnect(brainId, native), waitingFor: native.waitingFor });
    for (const wake of this.waiters.get(brainId) ?? []) wake();
    if ((prior.resume || prior.inheritedExecutions?.rootMutationHeld) && this.canRun(brainId)) {
      this.dependencies.releaseDispatch?.(brainId); this.dependencies.resumeBackground?.(brainId);
    }
    return state;
  }
  async fit(brainId: string): Promise<InstanceLoadFit> {
    await this.initial(brainId);
    return this.dependencies.fit(brainId, await this.dependencies.inspect(brainId));
  }
  async setAutoLoad(brainId: string, enabled: boolean, guard?: InstanceAutoLoadGuard): Promise<InstanceLifecycleState> {
    if (typeof enabled !== "boolean") throw new Error("Auto-load must be enabled or disabled.");
    const previous = this.preferenceWrites.get(brainId) ?? Promise.resolve();
    const operation = previous.catch(() => undefined).then(async () => {
      const current = async () => { guard?.signal.throwIfAborted(); await guard?.assertCurrent(); guard?.signal.throwIfAborted(); };
      await current(); await this.initial(brainId);
      const before = await this.autoLoadPreferences(brainId);
      if (guard && before.revision !== guard.expectedRevision) throw new Error("Auto-load changed after inspection. Inspect it again.");
      if (before.revision >= Number.MAX_SAFE_INTEGER) throw new Error("Auto-load preference revision cannot advance safely.");
      const path = this.preferencePath(brainId), temporary = `${path}.${randomUUID()}.tmp`;
      await guard?.applying?.(); await current();
      await mkdir(join(this.root, ".instance-lifecycle"), { recursive: true, mode: 0o700 });
      const directory = await lstat(join(this.root, ".instance-lifecycle"));
      if (!directory.isDirectory() || directory.isSymbolicLink()) throw new Error("Invalid local lifecycle directory.");
      try {
        const file = await open(temporary, "wx", 0o600);
        try { await file.writeFile(JSON.stringify({ version: 1, brainId, autoLoad: enabled, revision: before.revision + 1 })); await file.sync(); }
        finally { await file.close(); }
        await current();
        const latest = await this.autoLoadPreferences(brainId);
        if (latest.revision !== before.revision || latest.enabled !== before.enabled) throw new Error("Auto-load changed while saving. Inspect it again.");
        await current(); await rename(temporary, path);
      } finally { await rm(temporary, { force: true }).catch(() => undefined); }
      return this.update(brainId, { autoLoad: enabled });
    });
    this.preferenceWrites.set(brainId, operation);
    void operation.finally(() => { if (this.preferenceWrites.get(brainId) === operation) this.preferenceWrites.delete(brainId); }).catch(() => undefined);
    return operation;
  }
  async load(brainId: string, expectedCheckpointId?: string, replacement?: InstanceRuntimeReplacement, automatic = false): Promise<InstanceLifecycleState> {
    if (replacement) { if (replacement.brainId !== brainId) throw new Error("Foreign replacement owner."); this.replacement(replacement); }
    else this.newIntent(brainId);
    const ongoing = this.operations.get(brainId);
    if (ongoing) {
      if (this.operationKinds.get(brainId) === "load") {
        const result = await ongoing;
        if (expectedCheckpointId && result.phase === "loaded" && result.resume?.checkpointId !== expectedCheckpointId)
          throw new Error("Another saved checkpoint was loaded. Review the current Resume receipt.");
        return result;
      }
      await ongoing;
      return this.load(brainId, expectedCheckpointId, replacement, automatic);
    }
    await this.initial(brainId);
    if (this.operations.has(brainId)) return this.load(brainId, expectedCheckpointId, replacement, automatic);
    this.explicitWarmMiniResumes.delete(brainId);
    const previous = this.states.get(brainId);
    const warmPause = !replacement && previous?.phase === "suspended" && previous.learnedRuntimeResident;
    const waitForExplicitResume = (native: NativeInstanceStatus): InstanceLifecycleState => {
      this.admitted.delete(brainId);
      return this.update(brainId, { phase: "suspended", resume: native.resume, resumeCompatibility: native.resumeCompatibility,
        explicitResumeRequired: true, learnedRuntimeResident: native.learnedRuntimeResident,
        minimumContextTokens: observedInstanceContextMinimum(native.minimumContextTokens), reconnect: this.reconnect(brainId, native), waitingFor: undefined });
    };
    const operation = (async () => {
      this.update(brainId, { phase: "checking", minimumContextTokens: undefined, error: undefined, waitingFor: { kind: "resources", label: "Checking the saved shape and current resource envelope" } });
      try {
        const native = await this.dependencies.inspect(brainId);
        if (replacement) this.replacement(replacement);
        if (native.resumeCompatibility?.compatible === false) throw new Error(native.resumeCompatibility.reason ?? "This saved frontier cannot resume exactly on this runtime.");
        if (expectedCheckpointId && native.resume?.checkpointId !== expectedCheckpointId) throw new Error("The saved execution checkpoint changed. Review its current resume receipt.");
        if (native.explicitResumeRequired === true && native.resume && (automatic || expectedCheckpointId !== native.resume.checkpointId))
          return waitForExplicitResume(native);
        const fit = await this.dependencies.fit(brainId, native);
        if (replacement) this.replacement(replacement);
        if (!fit.allowed) return this.update(brainId, { phase: native.resume || native.inheritedExecutions?.pending ? "suspended" : "unloaded",
          learnedRuntimeResident: native.learnedRuntimeResident, minimumContextTokens: observedInstanceContextMinimum(native.minimumContextTokens), resume: native.resume, resumeCompatibility: native.resumeCompatibility, inheritedExecutions: native.inheritedExecutions,
          waitingFor: { kind: "resources", label: fit.blockers.join(" ") },
          error: { code: "RESOURCE_FIT", message: fit.blockers.join(" "), recoverable: true } });
        this.update(brainId, { phase: native.resume ? "resuming" : "loading", minimumContextTokens: undefined, resume: native.resume, resumeCompatibility: native.resumeCompatibility, inheritedExecutions: native.inheritedExecutions,
          reconnect: this.reconnect(brainId, native), waitingFor: undefined });
        const reusedResident = warmPause && native.learnedRuntimeResident && Boolean(native.resume || native.inheritedExecutions?.rootMutationHeld);
        if (!reusedResident) {
          await this.dependencies.load(brainId, native);
        }
        if (replacement) this.replacement(replacement);
        const loaded = await this.dependencies.inspect(brainId);
        if (replacement) this.replacement(replacement);
        if (!loaded.learnedRuntimeResident) throw new Error("The worker has not acknowledged a resident learned runtime.");
        if (loaded.explicitResumeRequired === true && loaded.resume && (automatic || expectedCheckpointId !== loaded.resume.checkpointId))
          return waitForExplicitResume(loaded);
        if ((expectedCheckpointId ?? native.resume?.checkpointId) &&
            loaded.resume?.checkpointId !== (expectedCheckpointId ?? native.resume?.checkpointId))
          throw new Error("The saved reply changed before Resume could release it.");
        if (!automatic && reusedResident && expectedCheckpointId && native.connectedMini &&
            loaded.connectedMini?.selectedRootSha256 === native.connectedMini.selectedRootSha256 && loaded.resume?.checkpointId === expectedCheckpointId)
          this.explicitWarmMiniResumes.set(brainId, { checkpointId: expectedCheckpointId, rootSha256: native.connectedMini.selectedRootSha256 });
        this.admitted.add(brainId);
        const state = this.update(brainId, { phase: "loaded", learnedRuntimeResident: true, minimumContextTokens: observedInstanceContextMinimum(loaded.minimumContextTokens), resume: loaded.resume, resumeCompatibility: loaded.resumeCompatibility, inheritedExecutions: loaded.inheritedExecutions,
          reconnect: this.reconnect(brainId, loaded), waitingFor: undefined, error: undefined });
        for (const wake of this.waiters.get(brainId) ?? []) wake();
        if (!loaded.resume && !loaded.inheritedExecutions?.rootMutationHeld) { this.dependencies.releaseDispatch?.(brainId); this.dependencies.resumeBackground?.(brainId); }
        return state;
      } catch (error) {
        this.admitted.delete(brainId);
        return this.update(brainId, { phase: "error", minimumContextTokens: undefined, waitingFor: undefined,
          error: { code: "LOAD_FAILED", message: error instanceof Error ? error.message : "Instance load failed.", recoverable: true } });
      }
    })();
    this.operations.set(brainId, operation);
    this.operationKinds.set(brainId, "load");
    try { return await operation; } finally { if (this.operations.get(brainId) === operation) { this.operations.delete(brainId); this.operationKinds.delete(brainId); } }
  }
  async unload(brainId: string, replacement?: InstanceRuntimeReplacement): Promise<InstanceLifecycleState> {
    this.explicitWarmMiniResumes.delete(brainId);
    if (replacement) { if (replacement.brainId !== brainId) throw new Error("Foreign replacement owner."); this.replacement(replacement); }
    else this.newIntent(brainId);
    const ongoing = this.operations.get(brainId);
    if (ongoing) { if (this.operationKinds.get(brainId) === "unload") return ongoing; await ongoing; return this.unload(brainId, replacement); }
    await this.initial(brainId);
    if (this.operations.has(brainId)) return this.unload(brainId, replacement);
    this.admitted.delete(brainId);
    const operation = (async () => {
      this.update(brainId, { phase: "suspending", minimumContextTokens: undefined, error: undefined,
        waitingFor: { kind: "native-boundary", label: "Waiting for a supported checkpoint boundary" } });
      try {
        const result = await this.dependencies.suspend(brainId, (waitingFor) => this.update(brainId, { waitingFor }));
        if (result.unloaded !== true || result.learnedRuntimeResident) {
          return this.update(brainId, { phase: "suspending", learnedRuntimeResident: result.learnedRuntimeResident, minimumContextTokens: observedInstanceContextMinimum(result.minimumContextTokens),
            resume: result.resume, resumeCompatibility: result.resumeCompatibility, inheritedExecutions: result.inheritedExecutions, reconnect: this.reconnect(brainId, result),
            waitingFor: result.waitingFor ?? { kind: "native-boundary", label: "Native runtime release is not acknowledged" } });
        }
        return this.update(brainId, { phase: result.resume || result.inheritedExecutions?.pending ? "suspended" : "unloaded", learnedRuntimeResident: false, minimumContextTokens: observedInstanceContextMinimum(result.minimumContextTokens),
          resume: result.resume, resumeCompatibility: result.resumeCompatibility, inheritedExecutions: result.inheritedExecutions, reconnect: this.reconnect(brainId, result), waitingFor: undefined });
      } catch (error) {
        return this.update(brainId, { phase: "error", minimumContextTokens: undefined, error: { code: "SUSPEND_FAILED",
          message: error instanceof Error ? error.message : "Instance suspension failed.", recoverable: true } });
      }
    })();
    this.operations.set(brainId, operation);
    this.operationKinds.set(brainId, "unload");
    try { return await operation; } finally { if (this.operations.get(brainId) === operation) { this.operations.delete(brainId); this.operationKinds.delete(brainId); } }
  }
  async waitUntilLoaded(brainId: string, signal?: AbortSignal, turnId?: string): Promise<void> {
    signal?.throwIfAborted(); if (this.canRun(brainId, turnId)) return;
    await new Promise<void>((resolve, reject) => {
      const waiting = this.waiters.get(brainId) ?? new Set<() => void>(); this.waiters.set(brainId, waiting);
      const cleanup = () => { waiting.delete(wake); signal?.removeEventListener("abort", abort); if (!waiting.size) this.waiters.delete(brainId); };
      const wake = () => { if (!this.canRun(brainId, turnId)) return; cleanup(); resolve(); };
      const abort = () => { cleanup(); reject(signal?.reason ?? new DOMException("Stopped", "AbortError")); };
      waiting.add(wake); signal?.addEventListener("abort", abort, { once: true });
      if (signal?.aborted) abort(); else wake();
    });
  }
  noteFrontier(brainId: string, resume: InstanceResumeFrontier, composerPaused = false, explicitResumeRequired = false): void {
    this.explicitWarmMiniResumes.delete(brainId);
    this.admitted.delete(brainId);
    if (this.states.has(brainId)) this.update(brainId, { resume, minimumContextTokens: undefined, resumeCompatibility: undefined,
      explicitResumeRequired: explicitResumeRequired ? true : undefined,
      ...(composerPaused ? { phase: "suspended", waitingFor: undefined } : {}) });
  }
  noteBestWorkActionFrontier(brainId: string, resume: InstanceResumeFrontier): void {
    if (!this.isLoaded(brainId)) throw new Error("Best Work cannot dispatch a selected action from an unloaded instance.");
    // Keep this exact live turn admitted. The retained frontier still
    // prevents every other turn from entering via canRun().
    this.update(brainId, { resume, minimumContextTokens: undefined, resumeCompatibility: undefined });
  }
  noteBestWorkInheritedActionFrontier(brainId: string, executionId: string, turnId: string, inheritedExecutions: InstanceInheritedExecutions): void {
    const first = inheritedExecutions.entries.find(entry => entry.status === "queued" || entry.status === "suspended");
    if (!this.isLoaded(brainId) || !inheritedExecutions.rootMutationHeld || inheritedExecutions.pending < 1 ||
        first?.id !== executionId || first.turnId !== turnId || first.status !== "suspended") {
      throw new Error("Best Work needs this root's exact suspended inherited turn at the head of its queue.");
    }
    this.update(brainId, { resume: undefined, minimumContextTokens: undefined, resumeCompatibility: undefined,
      inheritedExecutions: structuredClone(inheritedExecutions) });
  }
  noteInheritedFrontier(brainId: string, inheritedExecutions: InstanceInheritedExecutions, composerPaused = false): void {
    if (!inheritedExecutions.rootMutationHeld || inheritedExecutions.pending < 1) throw new Error("The inherited native frontier is not durably pending.");
    this.admitted.delete(brainId);
    if (this.states.has(brainId)) this.update(brainId, { resume: undefined, minimumContextTokens: undefined, resumeCompatibility: undefined, inheritedExecutions,
      ...(composerPaused ? { phase: "suspended", waitingFor: undefined } : {}) });
  }
  completed(brainId: string): void {
    this.explicitWarmMiniResumes.delete(brainId);
    if (this.states.has(brainId)) {
      this.update(brainId, { resume: undefined, minimumContextTokens: undefined, resumeCompatibility: undefined, explicitResumeRequired: undefined });
      for (const wake of this.waiters.get(brainId) ?? []) wake();
      if (this.canRun(brainId)) { this.dependencies.releaseDispatch?.(brainId); this.dependencies.resumeBackground?.(brainId); }
    }
  }
  workerClosed(owner?: string): void {
    if (owner === undefined) this.explicitWarmMiniResumes.clear(); else this.explicitWarmMiniResumes.delete(owner);
    for (const [brainId, token] of this.activeReplacements) {
      if (owner !== undefined && owner !== brainId) continue;
      const replacement = this.replacements.get(token)!;
      if (!replacement.acknowledged || replacement.suspended) this.newIntent(brainId);
    }
    if (owner === undefined) this.admitted.clear(); else this.admitted.delete(owner);
    for (const brainId of owner === undefined ? this.states.keys() : this.states.has(owner) ? [owner] : []) this.update(brainId, { phase: "unloaded", learnedRuntimeResident: false, minimumContextTokens: undefined,
      waitingFor: undefined, error: { code: "WORKER_CLOSED", message: "Runtime disconnected. Load checks the durable continuation before restarting work.", recoverable: true } });
  }
  /** Main-only, correlated native release under the same brain writer. This
   * is not an invented Unload checkpoint or a late unowned transport event. */
  async confirmedNativeOwnerRelease(brainId: string): Promise<InstanceLifecycleState> {
    this.newIntent(brainId);
    await this.initial(brainId); this.admitted.delete(brainId);
    return this.update(brainId, { phase: "unloaded", learnedRuntimeResident: false, minimumContextTokens: undefined, waitingFor: undefined,
      error: { code: "NATIVE_OWNER_RELEASED", message: "The native transaction released its RAM owner. Explicitly Load the durable checkpoint before continuing.", recoverable: true } });
  }
}
