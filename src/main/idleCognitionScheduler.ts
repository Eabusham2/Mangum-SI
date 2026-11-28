import { AsyncLocalStorage } from "node:async_hooks";
import type {
  BrainDocument,
  BrainSummary,
  IdleCycleResult
} from "../shared/types";

export interface IdleBrainRepository {
  list(): Promise<BrainSummary[]>;
  get(id: string): Promise<BrainDocument>;
}

export interface IdleActionController {
  idle(brainId: string, minimumIdleSeconds?: number, signal?: AbortSignal): Promise<IdleCycleResult>;
  isBusy?(brainId: string): boolean;
}

export interface IdleCognitionSchedulerOptions {
  intervalMs?: number;
  /**
   * Delay before the first prompt-free cycle after desktop startup.
   *
   * Startup recovery and explicit user work get the first admission opportunity.
   */
  startupDelayMs?: number;
  minimumIdleSeconds?: number;
  /**
   * Maximum fraction of wall time that prompt-free cognition may occupy.
   * Defaults to 1: no duration-proportional rest beyond the normal interval.
   * A smaller explicit host policy is not a personality or curiosity control.
   */
  maxDutyCycle?: number;
  /** Quiet window in which an immediate user retry outranks idle reload. */
  postCancelCooldownMs?: number;
  now?: () => number;
  /** True while neural/data/modality learning owns this instance. */
  isLearning?: (brainId: string) => boolean;
  /** True while initialization owns this brain's worker. */
  isInitializationBusy?: (brainId: string) => boolean;
  /** A model-authored saved wake suppresses optional work, not chat admission. */
  isSelfWaiting?: (brainId: string) => boolean;
  /**
   * Interrupt the optional neural request without cancelling foreground chat,
   * tools, or durable learning. EngineSupervisorPool.claimForeground(id) supplies
   * this in the desktop host.
   */
  preemptBackground?: (brainId: string) => Promise<void> | void;
  onError?: (error: Error) => void;
}

export type IdleCognitionSchedulerPhase =
  | "stopped"
  | "startup-delay"
  | "waiting"
  | "running"
  | "cancelling"
  | "paused-training"
  | "paused-foreground"
  | "paused-initialization"
  | "paused-inactive"
  | "paused-self-wait"
  | "backoff";

export interface IdleCognitionSchedulerStatus {
  phase: IdleCognitionSchedulerPhase;
  detail: string;
  activeBrainId?: string;
  activeBrainIds?: string[];
  /** Persisted identity allowed to acquire optional prompt-free work. */
  activeModeBrainId?: string;
  activeModeBrainIds?: string[];
  activeSince?: number;
  lastCycleAt?: number;
  nextEligibleAt?: number;
  cancellable: boolean;
  /** Resource policy, not a neural/personality setting. */
  maxDutyCycle: number;
  updatedAt: number;
}

export type IdleCognitionStatusListener = (
  status: IdleCognitionSchedulerStatus
) => void;

/**
 * One brain's prompt-free lane. The desktop coordinator supplies an owner-only
 * repository, so cooldown, failure and foreground state never leak to a peer.
 *
 * It never overlaps its own ticks and delegates
 * every proposed external action to ChatActionController's normal permission
 * and audit path.
 */
class OwnedIdleCognitionScheduler {
  private ticking = false;
  private admissionOpen = true;
  private admissionEpoch = 0;
  private readonly intervalMs: number;
  private readonly minimumIdleSeconds: number;
  private readonly maxDutyCycle: number;
  private readonly postCancelCooldownMs: number;
  private readonly now: () => number;
  private readonly isLearning?: (brainId: string) => boolean;
  private readonly isInitializationBusy?: (brainId: string) => boolean;
  private readonly isSelfWaiting?: (brainId: string) => boolean;
  private readonly preemptBackground?: (brainId: string) => Promise<void> | void;
  private readonly nextEligibleAt = new Map<string, number>();
  private readonly statusListeners = new Set<IdleCognitionStatusListener>();
  private consecutiveFailures = 0;
  private failureBackoffUntil = 0;
  private activeBrainId?: string;
  private activeModeBrainId?: string;
  private activeSince?: number;
  private activeController?: AbortController;
  private lastCycleAt?: number;
  private currentStatus: IdleCognitionSchedulerStatus;

  constructor(
    private readonly repository: IdleBrainRepository,
    private readonly actions: IdleActionController,
    options: IdleCognitionSchedulerOptions,
    private readonly ownerId: string
  ) {
    this.intervalMs = Math.max(1_000, Math.round(options.intervalMs ?? 12_000));
    this.minimumIdleSeconds = Math.max(
      0,
      Math.min(86_400, options.minimumIdleSeconds ?? 6)
    );
    this.maxDutyCycle = Math.max(
      0.01,
      Math.min(1, options.maxDutyCycle ?? 1)
    );
    this.postCancelCooldownMs = Math.max(
      1_000,
      Math.round(
        options.postCancelCooldownMs ?? Math.max(60_000, this.intervalMs * 3)
      )
    );
    this.now = options.now ?? Date.now;
    this.isLearning = options.isLearning;
    this.isInitializationBusy = options.isInitializationBusy;
    this.isSelfWaiting = options.isSelfWaiting;
    this.preemptBackground = options.preemptBackground;
    this.onError = options.onError;
    this.currentStatus = {
      phase: "stopped",
      detail: "Background cognition is stopped.",
      cancellable: false,
      maxDutyCycle: this.maxDutyCycle,
      updatedAt: this.now()
    };
  }

  private readonly onError?: (error: Error) => void;

  setAdmissionOpen(open: boolean): void {
    this.admissionOpen = open;
    if (!open) this.admissionEpoch += 1;
  }

  status(): IdleCognitionSchedulerStatus {
    return { ...this.currentStatus };
  }

  onStatus(listener: IdleCognitionStatusListener): () => void {
    this.statusListeners.add(listener);
    listener(this.status());
    return () => this.statusListeners.delete(listener);
  }

  /**
   * Cancel only the currently running optional idle request. A cooldown keeps
   * it from immediately reacquiring the worker after the user cancels it.
   */
  async cancelActive(): Promise<boolean> {
    const brainId = this.activeBrainId;
    if (!brainId || !this.ticking) return false;
    this.activeController?.abort(new Error("Optional Active work was stopped."));
    this.reserveForegroundAfterCancel(brainId);
    this.updateStatus(
      "cancelling",
      "Cancelling optional background cognition.",
      brainId,
      true
    );
    if (!this.preemptBackground) return false;
    await this.preemptBackground(brainId);
    return true;
  }

  private updateStatus(
    phase: IdleCognitionSchedulerPhase,
    detail: string,
    activeBrainId?: string,
    cancellable = false,
    nextEligibleAt?: number
  ): void {
    const next: IdleCognitionSchedulerStatus = {
      phase,
      detail,
      ...(activeBrainId ? { activeBrainId } : {}),
      ...(this.activeModeBrainId
        ? { activeModeBrainId: this.activeModeBrainId }
        : {}),
      ...(activeBrainId && this.activeSince !== undefined
        ? { activeSince: this.activeSince }
        : {}),
      ...(this.lastCycleAt !== undefined ? { lastCycleAt: this.lastCycleAt } : {}),
      ...(nextEligibleAt !== undefined ? { nextEligibleAt } : {}),
      cancellable,
      maxDutyCycle: this.maxDutyCycle,
      updatedAt: this.now()
    };
    this.currentStatus = next;
    for (const listener of this.statusListeners) listener({ ...next });
  }

  reserveForegroundAfterCancel(
    brainId: string,
    cooldownMs = this.postCancelCooldownMs
  ): void {
    const id = brainId.trim();
    if (!id) return;
    const eligibleAt = this.now() + Math.max(1_000, Math.round(cooldownMs));
    this.nextEligibleAt.set(
      id,
      Math.max(this.nextEligibleAt.get(id) ?? 0, eligibleAt)
    );
  }

  async tick(): Promise<IdleCycleResult | undefined> {
    if (this.ticking || !this.admissionOpen) return undefined;
    const admissionEpoch = this.admissionEpoch;
    if (this.failureBackoffUntil > this.now()) {
      this.updateStatus(
        "backoff",
        "Neural worker recovery is cooling down.",
        undefined,
        false,
        this.failureBackoffUntil
      );
      return undefined;
    }
    if (this.isInitializationBusy?.(this.ownerId) === true) {
      this.updateStatus(
        "paused-initialization",
        "Initial learning has priority over optional cognition."
      );
      return undefined;
    }
    this.ticking = true;
    try {
      const brains = await this.repository.list();
      if (brains.length === 0) {
        this.activeModeBrainId = undefined;
        this.updateStatus("waiting", "No ready minds are available.");
        return undefined;
      }
      const documents = await Promise.all(
        brains.map((summary) => this.repository.get(summary.id))
      );
      if (!this.admissionOpen || admissionEpoch !== this.admissionEpoch) return undefined;
      // This adapter contains only ownerId. A disabled owner cannot borrow
      // another brain's eligibility or background worker.
      const leasedIndex = documents.findIndex(
        (brain) => brain.config.idleCognition === true
      );
      if (leasedIndex < 0) {
        this.activeModeBrainId = undefined;
        this.updateStatus(
          "paused-inactive",
          "Active Mode is off for every mind."
        );
        return undefined;
      }
      const leasedBrain = documents[leasedIndex]!;
      this.activeModeBrainId = leasedBrain.id;
      let deferredPhase: IdleCognitionSchedulerPhase = "waiting";
      let deferredDetail = "Waiting for the next idle cycle.";
      let earliestEligibleAt: number | undefined;
      for (const brain of [leasedBrain]) {
        // This persisted marker is authoritative. Unlike RuntimeJobManager's
        // live job set, it survives a renderer reload or full app restart and
        // is present while the foundation itself is still being constructed.
        if (brain.readiness && brain.readiness.state !== "ready") {
          const eligibleAt =
            this.now() + this.minimumIdleSeconds * 1_000;
          this.nextEligibleAt.set(
            brain.id,
            eligibleAt
          );
          earliestEligibleAt = Math.min(earliestEligibleAt ?? eligibleAt, eligibleAt);
          deferredPhase = "paused-initialization";
          deferredDetail = "Initial learning has priority over optional cognition.";
          continue;
        }
        if (this.isLearning?.(brain.id) === true) {
          // Training is neural activity, but it is not a voluntary decision
          // to Ponder or act. Keep a post-training quiet interval so a cycle
          // that was skipped during learning cannot immediately surface when
          // the job releases the worker.
          const eligibleAt =
            this.now() + this.minimumIdleSeconds * 1_000;
          this.nextEligibleAt.set(
            brain.id,
            eligibleAt
          );
          earliestEligibleAt = Math.min(earliestEligibleAt ?? eligibleAt, eligibleAt);
          deferredPhase = "paused-training";
          deferredDetail = "Training and media learning have priority.";
          continue;
        }
        if (this.isSelfWaiting?.(brain.id) === true) {
          deferredPhase = "paused-self-wait";
          deferredDetail = "Waiting for the brain's saved timer or trigger.";
          continue;
        }
        if (this.actions.isBusy?.(brain.id) === true) {
          deferredPhase = "paused-foreground";
          deferredDetail = "Chat, tools, or approvals have priority.";
          continue;
        }
        const eligibleAt = this.nextEligibleAt.get(brain.id) ?? 0;
        if (eligibleAt > this.now()) {
          earliestEligibleAt = Math.min(earliestEligibleAt ?? eligibleAt, eligibleAt);
          continue;
        }
        const startedAt = this.now();
        this.activeBrainId = brain.id;
        this.activeSince = startedAt;
        this.activeController = new AbortController();
        this.updateStatus(
          "running",
          "An organic prompt-free neural cycle is running.",
          brain.id,
          true
        );
        const result = await this.actions.idle(
          brain.id,
          this.minimumIdleSeconds,
          this.activeController.signal
        );
        this.consecutiveFailures = 0;
        this.failureBackoffUntil = 0;
        const completedAt = this.now();
        const occupiedMs = Math.max(1, completedAt - startedAt);
        const dutyCooldownMs = Math.max(
          this.intervalMs,
          occupiedMs * ((1 - this.maxDutyCycle) / this.maxDutyCycle)
        );
        const workerCooldownMs = Math.max(
          0,
          Number(result.retryAfterSeconds ?? 0) * 1_000
        );
        this.nextEligibleAt.set(
          brain.id,
          // An acknowledged completion must not erase a newer user-cancel
          // quiet window reserved while this cycle was still in flight.
          Math.max(this.nextEligibleAt.get(brain.id) ?? 0,
            completedAt + Math.max(dutyCooldownMs, workerCooldownMs))
        );
        this.lastCycleAt = completedAt;
        this.activeBrainId = undefined;
        this.activeSince = undefined;
        const nextAt = this.nextEligibleAt.get(brain.id);
        this.updateStatus(
          result.reason === "foreground-work"
            ? "paused-foreground"
            : "waiting",
          result.reason === "foreground-work"
            ? "Foreground work preempted optional cognition."
            : result.reason === "instance-unloaded" ? "Instance is unloaded; Active Mode waits for explicit Load."
            : result.reason === "no-pending-replay" ? "Connected Mini has no queued learning to replay."
            : result.reason === "no-idle-memory" ? "Connected Mini has no eligible idle memory to rehearse."
            : result.reason === "idle-learning-disabled" ? "Connected Mini idle replay waits for Online Learning."
            : "Waiting for the next idle cycle.",
          undefined,
          false,
          nextAt
        );
        return result;
      }
      this.updateStatus(
        deferredPhase,
        deferredDetail,
        undefined,
        false,
        earliestEligibleAt
      );
      return undefined;
    } catch (error) {
      this.consecutiveFailures += 1;
      const failureCooldownMs = Math.min(
        5 * 60_000,
        this.intervalMs * 2 ** Math.min(8, this.consecutiveFailures - 1)
      );
      this.failureBackoffUntil = this.now() + failureCooldownMs;
      this.activeBrainId = undefined;
      this.activeSince = undefined;
      this.updateStatus(
        "backoff",
        "Neural worker recovery is cooling down.",
        undefined,
        false,
        this.failureBackoffUntil
      );
      // Report the first failure and then only exponentially spaced recovery
      // attempts. A stopped/restarting worker must not create a 12-second log
      // storm or monopolize startup while the same persistent state recovers.
      this.onError?.(error instanceof Error ? error : new Error(String(error)));
      return undefined;
    } finally {
      this.activeBrainId = undefined;
      this.activeSince = undefined;
      this.ticking = false;
      this.activeController = undefined;
    }
  }
}

interface IdleOwnerLane {
  scheduler: OwnedIdleCognitionScheduler;
  summary: BrainSummary;
  run?: Promise<IdleCycleResult | undefined>;
  unsubscribe: () => void;
}

/** Independent optional lanes; neural/host admission remains in actions.idle. */
export class IdleCognitionScheduler {
  private readonly lanes = new Map<string, IdleOwnerLane>();
  private readonly listeners = new Set<IdleCognitionStatusListener>();
  private readonly cycleOwner = new AsyncLocalStorage<string>();
  private timer?: NodeJS.Timeout;
  private startupTimer?: NodeJS.Timeout;
  private scanning = false;
  private epoch = 0;
  private stopped = false;
  private readonly now: () => number;
  private readonly intervalMs: number;
  private readonly maxDutyCycle: number;
  private currentStatus: IdleCognitionSchedulerStatus;

  constructor(private readonly repository: IdleBrainRepository,
    private readonly actions: IdleActionController,
    private readonly options: IdleCognitionSchedulerOptions = {}) {
    this.now = options.now ?? Date.now;
    this.intervalMs = Math.max(1_000, Math.round(options.intervalMs ?? 12_000));
    this.maxDutyCycle = Math.max(.01, Math.min(1, options.maxDutyCycle ?? 1));
    this.currentStatus = { phase: "stopped", detail: "Background cognition is stopped.",
      cancellable: false, maxDutyCycle: this.maxDutyCycle, updatedAt: this.now() };
  }

  start(): void {
    if (this.timer || this.startupTimer) return;
    this.stopped = false;
    for (const lane of this.lanes.values()) lane.scheduler.setAdmissionOpen(true);
    this.publish({ phase: "startup-delay", detail: "Waiting for startup and recovery work." });
    this.startupTimer = setTimeout(() => {
      this.startupTimer = undefined;
      void this.tick();
      this.timer = setInterval(() => void this.tick(), this.intervalMs);
      this.timer.unref();
    }, Math.max(0, Math.round(this.options.startupDelayMs ?? Math.max(30_000, this.intervalMs))));
    this.startupTimer.unref();
  }

  stop(): void {
    if (this.timer) clearInterval(this.timer);
    if (this.startupTimer) clearTimeout(this.startupTimer);
    this.timer = this.startupTimer = undefined;
    this.stopped = true;
    this.epoch += 1; // A pending catalog read cannot launch work after stop.
    for (const lane of this.lanes.values()) lane.scheduler.setAdmissionOpen(false);
    this.publish({ phase: "stopped", detail: "Background cognition is stopped." });
  }

  status(): IdleCognitionSchedulerStatus {
    return { ...this.currentStatus,
      activeBrainIds: [...(this.currentStatus.activeBrainIds ?? [])],
      activeModeBrainIds: [...(this.currentStatus.activeModeBrainIds ?? [])] };
  }

  onStatus(listener: IdleCognitionStatusListener): () => void {
    this.listeners.add(listener); listener(this.status());
    return () => this.listeners.delete(listener);
  }

  private publish(override?: Pick<IdleCognitionSchedulerStatus, "phase" | "detail">): void {
    const states = [...this.lanes.values()].map(lane => lane.scheduler.status());
    const running = states.filter(state => state.activeBrainId);
    const enabled = states.flatMap(state => state.activeModeBrainId ? [state.activeModeBrainId] : []);
    const priorities: IdleCognitionSchedulerPhase[] = ["cancelling", "running", "paused-initialization",
      "paused-training", "paused-self-wait", "paused-foreground", "backoff", "waiting", "paused-inactive", "stopped"];
    const representative = priorities.map(phase => states.find(state => state.phase === phase)).find(Boolean);
    const lastCycles = states.flatMap(state => state.lastCycleAt === undefined ? [] : [state.lastCycleAt]);
    const eligible = states.flatMap(state => state.nextEligibleAt === undefined ? [] : [state.nextEligibleAt]);
    const fallback = { phase: "waiting" as const, detail: "No ready minds are available." };
    const display = override ?? (this.stopped
      ? { phase: "stopped" as const, detail: "Background cognition is stopped." }
      : representative ?? fallback);
    this.currentStatus = {
      phase: display.phase,
      detail: running.length > 1 && !override && !this.stopped
        ? `${running.length} minds have independent background cycles. ${display.detail}` : display.detail,
      ...(running[0]?.activeBrainId ? { activeBrainId: running[0].activeBrainId } : {}),
      activeBrainIds: running.map(state => state.activeBrainId!),
      ...(enabled[0] ? { activeModeBrainId: enabled[0] } : {}), activeModeBrainIds: enabled,
      ...(running[0]?.activeSince === undefined ? {} : { activeSince: running[0].activeSince }),
      ...(lastCycles.length ? { lastCycleAt: Math.max(...lastCycles) } : {}),
      ...(eligible.length ? { nextEligibleAt: Math.min(...eligible) } : {}),
      cancellable: running.some(state => state.cancellable), maxDutyCycle: this.maxDutyCycle, updatedAt: this.now()
    };
    for (const listener of this.listeners) listener(this.status());
  }

  private lane(summary: BrainSummary): IdleOwnerLane {
    const existing = this.lanes.get(summary.id);
    if (existing) { existing.summary = summary; return existing; }
    // Do not give a lane a full catalog: even stale or malformed eligibility
    // can never redirect it to another saved identity.
    const lane = { summary, unsubscribe: () => undefined } as IdleOwnerLane;
    lane.scheduler = new OwnedIdleCognitionScheduler({
      list: async () => [lane.summary],
      get: async id => {
        if (id !== summary.id) throw new Error("Background cognition owner changed.");
        return this.repository.get(id);
      }
    }, this.actions, this.options, summary.id);
    this.lanes.set(summary.id, lane);
    lane.unsubscribe = lane.scheduler.onStatus(() => this.publish());
    return lane;
  }

  reserveForegroundAfterCancel(brainId: string, cooldownMs?: number): void {
    const id = brainId.trim();
    if (!id) return;
    this.lane({ id } as BrainSummary).scheduler.reserveForegroundAfterCancel(id, cooldownMs);
  }

  /** Scoped switches interrupt only that owner; tray/quit without an id waits for all. */
  async cancelActive(brainId?: string): Promise<boolean> {
    if (!brainId) this.epoch += 1;
    const targets = brainId ? [this.lane({ id: brainId } as BrainSummary)]
      : [...this.lanes.values()];
    const results = await Promise.all(targets.map(async lane => {
      lane.scheduler.reserveForegroundAfterCancel(lane.summary.id);
      const run = lane.run;
      const interrupted = await lane.scheduler.cancelActive();
      // The supervisor's preemption acknowledgement is not completion of
      // permissioned action/commit cleanup. Retain ownership until it settles.
      // A permissioned activity-off action can be part of this very cycle.
      // Let its receipt finish instead of awaiting itself. Other callers wait.
      if (this.cycleOwner.getStore() !== lane.summary.id) await run;
      return interrupted;
    }));
    return results.some(Boolean);
  }

  async tick(): Promise<IdleCycleResult | undefined> {
    if (this.stopped || this.scanning) return undefined;
    this.scanning = true;
    const epoch = this.epoch;
    const launched: Promise<IdleCycleResult | undefined>[] = [];
    try {
      const brains = await this.repository.list();
      if (epoch !== this.epoch || this.stopped) return undefined;
      const present = new Set(brains.map(brain => brain.id));
      for (const [id, lane] of this.lanes) {
        if (present.has(id) || lane.run) continue;
        lane.unsubscribe(); this.lanes.delete(id);
      }
      for (const summary of brains) {
        const lane = this.lane(summary);
        if (lane.run) continue;
        const run = this.cycleOwner.run(summary.id, () => lane.scheduler.tick());
        lane.run = run;
        launched.push(run);
        void run.finally(() => { if (lane.run === run) lane.run = undefined; this.publish(); });
      }
      this.publish();
    } catch (error) {
      this.options.onError?.(error instanceof Error ? error : new Error(String(error)));
      this.publish({ phase: "backoff", detail: "Saved minds could not be inspected; background work waits." });
    } finally {
      // Only enumeration is serialized. A slow/paused/failing A must not
      // prevent later ticks from admitting ready B through the shared ledger.
      this.scanning = false;
    }
    return (await Promise.all(launched)).find(result => result !== undefined);
  }
}
