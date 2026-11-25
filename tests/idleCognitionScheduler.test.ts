import { describe, expect, it, vi } from "vitest";
import { IdleCognitionScheduler } from "../src/main/idleCognitionScheduler";
import type {
  BrainDocument,
  BrainSummary,
  IdleCycleResult
} from "../src/shared/types";

function brain(id: string, enabled: boolean): BrainDocument {
  return {
    id,
    config: { idleCognition: enabled }
  } as unknown as BrainDocument;
}

function summary(id: string): BrainSummary {
  return { id } as BrainSummary;
}

describe("IdleCognitionScheduler", () => {
  it("honors a voluntary wait without making the brain busy or changing Active Mode", async () => {
    let waiting = true;
    const document = brain("waiting", true);
    const actions = { idle: vi.fn(async () => ({ brainId: "waiting", ran: false, actions: [] })), isBusy: vi.fn(() => false) };
    const scheduler = new IdleCognitionScheduler({ list: async () => [summary("waiting")], get: async () => document }, actions,
      { isSelfWaiting: () => waiting });
    await scheduler.tick(); expect(actions.idle).not.toHaveBeenCalled();
    expect(scheduler.status().phase).toBe("paused-self-wait");
    expect(document.config.idleCognition).toBe(true); expect(actions.isBusy()).toBe(false);
    waiting = false; await scheduler.tick(); expect(actions.idle).toHaveBeenCalledOnce();
  });

  it("does not spread one brain's saved wait into a peer's optional lane", async () => {
    const actions = { idle: vi.fn(async (id: string) => ({ brainId: id, ran: false, actions: [] })) };
    const scheduler = new IdleCognitionScheduler({ list: async () => [summary("a"), summary("b")], get: async id => brain(id, true) }, actions,
      { isSelfWaiting: id => id === "a" });
    await scheduler.tick(); expect(actions.idle).toHaveBeenCalledExactlyOnceWith("b", expect.any(Number), expect.any(AbortSignal));
  });
  it("delays the first startup cycle so recovery and Build can claim the worker", async () => {
    vi.useFakeTimers();
    try {
      const repository = {
        list: vi.fn().mockResolvedValue([summary("startup")]),
        get: vi.fn().mockResolvedValue(brain("startup", true))
      };
      const actions = {
        idle: vi.fn().mockResolvedValue({
          brainId: "startup",
          ran: false,
          reason: "cooldown",
          actions: []
        })
      };
      const scheduler = new IdleCognitionScheduler(repository, actions, {
        intervalMs: 1_000,
        startupDelayMs: 5_000
      });

      scheduler.start();
      await vi.advanceTimersByTimeAsync(4_999);
      expect(repository.list).not.toHaveBeenCalled();
      expect(actions.idle).not.toHaveBeenCalled();

      await vi.advanceTimersByTimeAsync(1);
      await vi.waitFor(() => expect(actions.idle).toHaveBeenCalledOnce());
      scheduler.stop();
    } finally {
      vi.useRealTimers();
    }
  });

  it("does not enter prompt-free cognition while foreground initialization is busy", async () => {
    let initializationBusy = true;
    const repository = {
      list: vi.fn().mockResolvedValue([summary("existing")]),
      get: vi.fn().mockResolvedValue(brain("existing", true))
    };
    const cycle: IdleCycleResult = {
      brainId: "existing",
      ran: false,
      reason: "cooldown",
      actions: []
    };
    const actions = { idle: vi.fn().mockResolvedValue(cycle) };
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      isInitializationBusy: () => initializationBusy
    });

    await expect(scheduler.tick()).resolves.toBeUndefined();
    expect(repository.list).toHaveBeenCalledOnce();
    expect(actions.idle).not.toHaveBeenCalled();

    initializationBusy = false;
    await expect(scheduler.tick()).resolves.toBe(cycle);
    expect(actions.idle).toHaveBeenCalledOnce();
  });

  it("skips an identity whose persisted Active Mode is off", async () => {
    const documents = new Map([["legacy", brain("legacy", false)]]);
    const repository = {
      list: vi.fn().mockResolvedValue([summary("legacy")]),
      get: vi.fn(async (id: string) => documents.get(id)!)
    };
    const actions = { idle: vi.fn() };
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      minimumIdleSeconds: 73
    });

    await expect(scheduler.tick()).resolves.toBeUndefined();
    expect(actions.idle).not.toHaveBeenCalled();
    expect(scheduler.status()).toMatchObject({
      phase: "paused-inactive",
      detail: "Active Mode is off for every mind."
    });
  });

  it("independently schedules every enabled owner", async () => {
    let clock = 0;
    const documents = new Map([
      ["newest", brain("newest", true)],
      ["older", brain("older", true)]
    ]);
    const repository = {
      list: vi.fn().mockResolvedValue([summary("newest"), summary("older")]),
      get: vi.fn(async (id: string) => documents.get(id)!)
    };
    const actions = {
      idle: vi.fn(async (brainId: string): Promise<IdleCycleResult> => ({
        brainId,
        ran: false,
        reason: "cooldown",
        actions: []
      }))
    };
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      intervalMs: 1_000,
      now: () => clock
    });

    await scheduler.tick();
    clock = 2_000;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledTimes(4);
    expect(actions.idle).toHaveBeenNthCalledWith(1, "newest", 6, expect.any(AbortSignal));
    expect(actions.idle).toHaveBeenNthCalledWith(2, "older", 6, expect.any(AbortSignal));
    expect(scheduler.status().activeModeBrainId).toBe("newest");
    expect(scheduler.status().activeModeBrainIds).toEqual(["newest", "older"]);
  });

  it("keeps a ready peer eligible while another owner is initializing", async () => {
    const initializing = brain("initializing-owner", true);
    initializing.readiness = {
      state: "initializing",
      startedAt: "2026-09-12T00:00:00.000Z",
      attempt: 1
    };
    const documents = new Map([
      [initializing.id, initializing],
      ["legacy-second-owner", brain("legacy-second-owner", true)]
    ]);
    const repository = {
      list: vi.fn().mockResolvedValue([
        summary(initializing.id),
        summary("legacy-second-owner")
      ]),
      get: vi.fn(async (id: string) => documents.get(id)!)
    };
    const actions = { idle: vi.fn(async (brainId: string) => ({ brainId, ran: false, actions: [] })) };
    const scheduler = new IdleCognitionScheduler(repository, actions);

    await expect(scheduler.tick()).resolves.toMatchObject({ brainId: "legacy-second-owner" });
    expect(actions.idle).toHaveBeenCalledOnce();
    expect(actions.idle).toHaveBeenCalledWith("legacy-second-owner", 6, expect.any(AbortSignal));
    expect(scheduler.status()).toMatchObject({
      phase: "paused-initialization",
      activeModeBrainId: initializing.id
    });
  });

  it("does not overlap slow neural idle cycles", async () => {
    let release = (_value: IdleCycleResult): void => undefined;
    const pending = new Promise<IdleCycleResult>((resolve) => {
      release = resolve;
    });
    const repository = {
      list: vi.fn().mockResolvedValue([summary("active")]),
      get: vi.fn().mockResolvedValue(brain("active", true))
    };
    const actions = { idle: vi.fn().mockReturnValue(pending) };
    const scheduler = new IdleCognitionScheduler(repository, actions);

    const first = scheduler.tick();
    await vi.waitFor(() => expect(actions.idle).toHaveBeenCalledOnce());
    await expect(scheduler.tick()).resolves.toBeUndefined();
    release({ brainId: "active", ran: false, reason: "cooldown", actions: [] });
    await expect(first).resolves.toMatchObject({ reason: "cooldown" });
  });

  it("does not create repeated organic actions while approval or execution is pending", async () => {
    const repository = {
      list: vi.fn().mockResolvedValue([summary("active")]),
      get: vi.fn().mockResolvedValue(brain("active", true))
    };
    const actions = {
      idle: vi.fn(),
      isBusy: vi.fn().mockReturnValue(true)
    };
    const scheduler = new IdleCognitionScheduler(repository, actions);

    await expect(scheduler.tick()).resolves.toBeUndefined();
    expect(actions.isBusy).toHaveBeenCalledWith("active");
    expect(actions.idle).not.toHaveBeenCalled();
  });

  it("does not turn learning activity into a Ponder cycle", async () => {
    let clock = 1_000;
    const repository = {
      list: vi.fn().mockResolvedValue([summary("active")]),
      get: vi.fn().mockResolvedValue(brain("active", true))
    };
    const actions = { idle: vi.fn() };
    const isLearning = vi.fn().mockReturnValue(true);
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      minimumIdleSeconds: 30,
      now: () => clock,
      isLearning
    });

    await expect(scheduler.tick()).resolves.toBeUndefined();
    expect(isLearning).toHaveBeenCalledWith("active");
    expect(actions.idle).not.toHaveBeenCalled();

    isLearning.mockReturnValue(false);
    clock += 29_999;
    await scheduler.tick();
    expect(actions.idle).not.toHaveBeenCalled();
    clock += 2;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledOnce();
  });

  it("keeps always-active cognition inside a wall-time duty budget", async () => {
    let clock = 0;
    const repository = {
      list: vi.fn().mockResolvedValue([summary("active")]),
      get: vi.fn().mockResolvedValue(brain("active", true))
    };
    const actions = {
      idle: vi.fn(async () => {
        clock += 100;
        return { brainId: "active", ran: true, actions: [] };
      })
    };
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      intervalMs: 1_000,
      maxDutyCycle: 0.1,
      now: () => clock
    });

    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledOnce();

    // The 100 ms neural cycle is followed by at least the scheduler interval,
    // keeping the prompt-free loop bounded even when repeatedly ticked.
    clock = 999;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledOnce();

    clock = 1_100;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledTimes(2);
  });

  it("allows default and explicitly full-duty Active work to resume at the interval after a long completed cycle", async () => {
    for (const maxDutyCycle of [undefined, 1]) {
      let clock = 0;
      const repository = { list: vi.fn().mockResolvedValue([summary("active")]), get: vi.fn().mockResolvedValue(brain("active", true)) };
      const actions = { idle: vi.fn(async () => { clock += 60_000; return { brainId: "active", ran: true, actions: [] }; }) };
      const scheduler = new IdleCognitionScheduler(repository, actions, { intervalMs: 1_000, now: () => clock,
        ...(maxDutyCycle === undefined ? {} : { maxDutyCycle }) });

      await scheduler.tick();
      expect(scheduler.status()).toMatchObject({ maxDutyCycle: 1, lastCycleAt: 60_000, nextEligibleAt: 61_000 });
      clock = 60_999;
      await scheduler.tick(); expect(actions.idle).toHaveBeenCalledOnce();
      clock = 61_000;
      await scheduler.tick(); expect(actions.idle).toHaveBeenCalledTimes(2);
      expect(scheduler.status().lastCycleAt).toBe(121_000);
    }
  });

  it("continues honoring an explicitly fractional host policy after a long Active cycle", async () => {
    let clock = 0;
    const repository = { list: vi.fn().mockResolvedValue([summary("active")]), get: vi.fn().mockResolvedValue(brain("active", true)) };
    const actions = { idle: vi.fn(async () => { clock += 20_000; return { brainId: "active", ran: true, actions: [] }; }) };
    const scheduler = new IdleCognitionScheduler(repository, actions, { intervalMs: 1_000, maxDutyCycle: .25, now: () => clock });

    await scheduler.tick();
    expect(scheduler.status()).toMatchObject({ maxDutyCycle: .25, lastCycleAt: 20_000, nextEligibleAt: 80_000 });
    clock = 79_999;
    await scheduler.tick(); expect(actions.idle).toHaveBeenCalledOnce();
    clock = 80_000;
    await scheduler.tick(); expect(actions.idle).toHaveBeenCalledTimes(2);
  });

  it("honors a longer neural cooldown returned by the worker", async () => {
    let clock = 0;
    const repository = {
      list: vi.fn().mockResolvedValue([summary("active")]),
      get: vi.fn().mockResolvedValue(brain("active", true))
    };
    const actions = {
      idle: vi.fn().mockResolvedValue({
        brainId: "active",
        ran: false,
        reason: "cooldown",
        retryAfterSeconds: 30,
        actions: []
      })
    };
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      intervalMs: 1_000,
      now: () => clock
    });

    await scheduler.tick();
    clock = 29_999;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledOnce();
    clock = 30_001;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledTimes(2);
  });

  it("reserves the cancelled brain for an immediate foreground retry", async () => {
    let clock = 10_000;
    const repository = {
      list: vi.fn().mockResolvedValue([summary("cancelled")]),
      get: vi.fn().mockResolvedValue(brain("cancelled", true))
    };
    const actions = {
      idle: vi.fn().mockResolvedValue({
        brainId: "cancelled",
        ran: false,
        reason: "cooldown",
        actions: []
      })
    };
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      intervalMs: 1_000,
      postCancelCooldownMs: 60_000,
      now: () => clock
    });

    scheduler.reserveForegroundAfterCancel("cancelled");
    await scheduler.tick();
    expect(actions.idle).not.toHaveBeenCalled();

    clock += 59_999;
    await scheduler.tick();
    expect(actions.idle).not.toHaveBeenCalled();

    clock += 2;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledOnce();
  });

  it("backs off exponentially when the neural worker is unavailable", async () => {
    let clock = 0;
    const repository = {
      list: vi.fn().mockResolvedValue([summary("active")]),
      get: vi.fn().mockResolvedValue(brain("active", true))
    };
    const actions = {
      idle: vi.fn().mockRejectedValue(new Error("worker unavailable"))
    };
    const onError = vi.fn();
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      intervalMs: 1_000,
      now: () => clock,
      onError
    });

    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledOnce();
    expect(onError).toHaveBeenCalledOnce();

    clock = 999;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledOnce();
    clock = 1_001;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledTimes(2);

    // The second failure doubles the cooldown instead of retrying every tick.
    clock = 2_500;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledTimes(2);
    clock = 3_002;
    await scheduler.tick();
    expect(actions.idle).toHaveBeenCalledTimes(3);
  });

  it("publishes visible running state and cancels only the optional worker request", async () => {
    let clock = 10_000;
    let finish = (_value: IdleCycleResult): void => undefined;
    const pending = new Promise<IdleCycleResult>((resolve) => {
      finish = resolve;
    });
    const repository = {
      list: vi.fn().mockResolvedValue([summary("resident")]),
      get: vi.fn().mockResolvedValue(brain("resident", true))
    };
    const preemptBackground = vi.fn().mockResolvedValue(undefined);
    const scheduler = new IdleCognitionScheduler(
      repository,
      { idle: vi.fn().mockReturnValue(pending) },
      { preemptBackground, now: () => clock }
    );
    const statuses: string[] = [];
    scheduler.onStatus((status) => statuses.push(status.phase));

    const cycle = scheduler.tick();
    await vi.waitFor(() => expect(scheduler.status().phase).toBe("running"));
    expect(scheduler.status()).toMatchObject({
      activeBrainId: "resident",
      activeModeBrainId: "resident",
      cancellable: true,
      maxDutyCycle: 1
    });

    let cancelled = false;
    const cancellation = scheduler.cancelActive().then(value => { cancelled = true; return value; });
    await vi.waitFor(() => expect(preemptBackground).toHaveBeenCalledOnce());
    expect(cancelled).toBe(false);
    expect(preemptBackground).toHaveBeenCalledOnce();
    expect(preemptBackground).toHaveBeenCalledWith("resident");
    expect(scheduler.status().phase).toBe("cancelling");

    clock = 11_000;
    finish({
      brainId: "resident",
      ran: false,
      reason: "foreground-work",
      actions: []
    });
    await expect(cycle).resolves.toMatchObject({ reason: "foreground-work" });
    await expect(cancellation).resolves.toBe(true);
    expect(scheduler.status()).toMatchObject({
      phase: "paused-foreground",
      cancellable: false,
      nextEligibleAt: 70_000
    });
    expect(statuses).toEqual(
      expect.arrayContaining(["stopped", "running", "cancelling", "paused-foreground"])
    );
  });

  it("exposes training and initialization preemption as operational state", async () => {
    let initializationBusy = true;
    let learning = false;
    const repository = {
      list: vi.fn().mockResolvedValue([summary("resident")]),
      get: vi.fn().mockResolvedValue(brain("resident", true))
    };
    const actions = { idle: vi.fn() };
    const scheduler = new IdleCognitionScheduler(repository, actions, {
      isInitializationBusy: () => initializationBusy,
      isLearning: () => learning
    });

    await scheduler.tick();
    expect(scheduler.status().phase).toBe("paused-initialization");
    initializationBusy = false;
    learning = true;
    await scheduler.tick();
    expect(scheduler.status()).toMatchObject({
      phase: "paused-training",
      cancellable: false
    });
    expect(actions.idle).not.toHaveBeenCalled();
  });

  it("admits a ready peer while another cycle remains in flight and scopes its cancellation", async () => {
    let clock = 0;
    const releases = new Map<string, (result: IdleCycleResult) => void>();
    const signals = new Map<string, AbortSignal>();
    const repository = { list: async () => [summary("slow"), summary("peer")],
      get: async (id: string) => brain(id, true) };
    const actions = { idle: vi.fn((id: string, _seconds?: number, signal?: AbortSignal) => {
      signals.set(id, signal!);
      return new Promise<IdleCycleResult>(resolve => releases.set(id, resolve));
    }) };
    const preemptBackground = vi.fn(async () => undefined);
    const scheduler = new IdleCognitionScheduler(repository, actions, { now: () => clock, intervalMs: 1000, preemptBackground });
    const first = scheduler.tick();
    await vi.waitFor(() => expect(releases.size).toBe(2));
    expect(scheduler.status().activeBrainIds).toEqual(["slow", "peer"]);
    releases.get("peer")!({ brainId: "peer", ran: true, actions: [] });
    await vi.waitFor(() => expect(scheduler.status().activeBrainIds).toEqual(["slow"]));
    clock = 1001;
    const second = scheduler.tick();
    await vi.waitFor(() => expect(actions.idle).toHaveBeenCalledTimes(3));
    expect(actions.idle.mock.calls.map(call => call[0])).toEqual(["slow", "peer", "peer"]);
    const cancellation = scheduler.cancelActive("slow");
    await vi.waitFor(() => expect(preemptBackground).toHaveBeenCalledExactlyOnceWith("slow"));
    expect(signals.get("slow")!.aborted).toBe(true);
    expect(signals.get("peer")!.aborted).toBe(false);
    releases.get("slow")!({ brainId: "slow", ran: false, reason: "foreground-work", actions: [] });
    await cancellation;
    releases.get("peer")!({ brainId: "peer", ran: true, actions: [] });
    await Promise.all([first, second]);
  });

  it("keeps initialization, training, foreground and failure backoff owner-scoped", async () => {
    let clock = 0;
    const ids = ["initializing", "training", "busy", "failed", "ready"];
    const actions = { isBusy: (id: string) => id === "busy", idle: vi.fn(async (id: string) => {
      if (id === "failed") throw new Error("one worker failed");
      return { brainId: id, ran: true, actions: [] };
    }) };
    const scheduler = new IdleCognitionScheduler({ list: async () => ids.map(summary), get: async id => brain(id, true) }, actions,
      { now: () => clock, intervalMs: 1000, isInitializationBusy: id => id === "initializing",
        isLearning: id => id === "training" });
    await scheduler.tick();
    clock = 1001; await scheduler.tick();
    clock = 2002; await scheduler.tick();
    expect(actions.idle.mock.calls.map(call => call[0])).toEqual(["failed", "ready", "failed", "ready", "ready"]);
  });

  it("does not deadlock a permissioned action disabling its own optional cycle", async () => {
    let scheduler: IdleCognitionScheduler;
    const preemptBackground = vi.fn(async () => undefined);
    const actions = { idle: vi.fn(async (id: string, _seconds?: number, signal?: AbortSignal) => {
      await scheduler.cancelActive(id);
      expect(signal!.aborted).toBe(true);
      return { brainId: id, ran: true, actions: [] };
    }) };
    scheduler = new IdleCognitionScheduler({ list: async () => [summary("self")], get: async () => brain("self", true) }, actions, { preemptBackground });
    await expect(scheduler.tick()).resolves.toMatchObject({ brainId: "self", ran: true });
    expect(preemptBackground).toHaveBeenCalledExactlyOnceWith("self");
  });

  it("does not dispatch after stop while a saved document is still being read", async () => {
    let release = (_value: BrainDocument): void => undefined;
    const pending = new Promise<BrainDocument>(resolve => { release = resolve; });
    const repository = { list: async () => [summary("pending")], get: vi.fn(() => pending) };
    const actions = { idle: vi.fn() };
    const scheduler = new IdleCognitionScheduler(repository, actions);
    const tick = scheduler.tick();
    await vi.waitFor(() => expect(repository.get).toHaveBeenCalledOnce());
    scheduler.stop();
    release(brain("pending", true));
    await tick;
    expect(actions.idle).not.toHaveBeenCalled();
    expect(scheduler.status().phase).toBe("stopped");
  });

  it("global shutdown cancellation awaits every owned cycle", async () => {
    const releases = new Map<string, (result: IdleCycleResult) => void>();
    const actions = { idle: (id: string) => new Promise<IdleCycleResult>(resolve => releases.set(id, resolve)) };
    const preemptBackground = vi.fn(async () => undefined);
    const scheduler = new IdleCognitionScheduler({ list: async () => [summary("a"), summary("b")], get: async id => brain(id, true) }, actions, { preemptBackground });
    const tick = scheduler.tick();
    await vi.waitFor(() => expect(releases.size).toBe(2));
    scheduler.stop();
    let settled = false;
    const cancellation = scheduler.cancelActive().then(() => { settled = true; });
    await vi.waitFor(() => expect(preemptBackground).toHaveBeenCalledTimes(2));
    releases.get("a")!({ brainId: "a", ran: false, actions: [] });
    await Promise.resolve(); expect(settled).toBe(false);
    releases.get("b")!({ brainId: "b", ran: false, actions: [] });
    await Promise.all([tick, cancellation]);
    expect(settled).toBe(true);
    expect(scheduler.status().phase).toBe("stopped");
  });
});
