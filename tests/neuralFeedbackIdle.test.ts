import { randomUUID } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import {
  BackgroundRequestDeferredError,
  ENGINE_REQUEST_NO_DEADLINE,
  type EngineSupervisor
} from "../src/main/engineSupervisor";
import { DEFAULT_CONFIG } from "../src/shared/types";

describe("organic worker cognition and neural feedback service", () => {
  let temporaryRoot: string;
  let repository: BrainRepository;

  beforeEach(async () => {
    temporaryRoot = await mkdtemp(join(tmpdir(), "omni-feedback-test-"));
    repository = new BrainRepository(join(temporaryRoot, "brains"));
    await repository.initialize();
  });

  afterEach(async () => {
    await rm(temporaryRoot, { recursive: true, force: true });
  });

  it("sends response feedback to worker STDP without mutating the desktop graph", async () => {
    const brain = await repository.create({
      ...DEFAULT_CONFIG,
      name: "Feedback brain"
    });
    const message = {
      id: randomUUID(),
      role: "brain" as const,
      content: "A learned response.",
      createdAt: new Date().toISOString(),
      traceId: "trace-feedback"
    };
    brain.messages.push(message);
    brain.synapses.desktop = {
      id: "desktop",
      sourceId: "a",
      targetId: "b",
      effectiveWeight: 1,
      stability: 0.4,
      plasticity: 1,
      uses: 2,
      lastUpdatedAt: new Date(0).toISOString()
    };
    await repository.save(brain);
    const tryRequest = vi.fn().mockResolvedValue({
      direction: "down",
      stdp: { stdp_update: 0.5, plasticity_events: 12 },
      synapseChecksumBefore: "a".repeat(64),
      synapseChecksumAfter: "b".repeat(64),
      rewardModel: false,
      rlhf: false,
      metrics: { plasticityEvents: 12 }
    });
    const service = new BrainService(
      repository,
      { tryRequest } as unknown as EngineSupervisor
    );

    const updated = await service.feedback({
      brainId: brain.id,
      messageId: message.id,
      direction: "down"
    });

    expect(tryRequest).toHaveBeenCalledWith(
      "feedback",
      {
        brainId: brain.id,
        config: brain.config,
        storagePath: repository.brainDirectory(brain.id),
        messageId: message.id,
        traceId: message.traceId,
        text: message.content,
        direction: "down"
      },
      120_000
    );
    expect(updated.synapses.desktop).toEqual(brain.synapses.desktop);
    expect(updated.counters.plasticityEvents).toBe(12);
    expect(updated.journal?.at(-1)).toMatchObject({
      kind: "learning",
      summary: "Integrated down feedback through neural STDP."
    });
  });

  it("normalizes worker-proposed idle actions as organic and exposes only enabled tools", async () => {
    const brain = await repository.create({
      ...DEFAULT_CONFIG,
      name: "Idle brain",
      idleCognition: true
    });
    const requestWorker = vi.fn().mockResolvedValue({
      brainId: brain.id,
      ran: true,
      actions: [
        {
          kind: "imagine",
          toolId: "modality.imagine",
          action: "generate",
          arguments: { modality: "image", conceptIds: ["assembly-a"] },
          confidence: 0.91
        }
      ],
      metrics: { plasticityEvents: 7 }
    });
    const service = new BrainService(
      repository,
      { request: requestWorker } as unknown as EngineSupervisor
    );

    // This is a no-engine protocol fixture, not an implicit model Load.
    vi.spyOn(service.instanceLifecycle, "canRun").mockReturnValue(true);
    vi.spyOn(service, "preflightStart").mockResolvedValue(undefined);

    const result = await service.idleCycle(brain.id, 0);

    expect(result).toMatchObject({
      ran: true,
      actions: [
        {
          kind: "imagine",
          source: "organic",
          toolId: "modality.imagine",
          action: "generate"
        }
      ]
    });
    const workerParams = requestWorker.mock.calls[0]?.[1] as {
      toolSchemas: Array<{ id: string; grant: string }>;
    };
    expect(workerParams.toolSchemas.some((schema) => schema.id === "source.self-modify")).toBe(
      false
    );
    expect(workerParams.toolSchemas).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ id: "modality.imagine", grant: "auto" }),
        expect.objectContaining({ id: "brain.history", grant: "auto" })
      ])
    );
    expect(requestWorker).toHaveBeenCalledWith(
      "idle_cycle",
      expect.objectContaining({ brainId: brain.id, minimumIdleSeconds: 0 }),
      ENGINE_REQUEST_NO_DEADLINE,
      expect.any(AbortSignal),
      "background",
      expect.objectContaining({ brainId: brain.id, owner: "idle", requestId: expect.stringMatching(/^idle-/) })
    );
  });

  it("persists a prompt-free organic talk action in the continuous chat", async () => {
    const brain = await repository.create({
      ...DEFAULT_CONFIG,
      name: "Spontaneous brain",
      idleCognition: true
    });
    const requestWorker = vi.fn().mockResolvedValue({
      brainId: brain.id,
      ran: true,
      trace: {
        id: "idle-trace",
        createdAt: new Date().toISOString(),
        mode: "ponder",
        seed: 17,
        promptTokenCount: 0,
        hiddenBehavioralPrompt: false,
        activeAssemblyIds: ["assembly-a"],
        organicState: {},
        liquidControls: {},
        stdpUpdate: 0.01,
        spikeRate: 0.2,
        rehearsal: {
          loss: 0.4,
          reconstructionLoss: 0.2,
          temporalLoss: 0.1,
          stabilityLoss: 0.1
        },
        parameterChecksumBefore: "a".repeat(64),
        parameterChecksumAfter: "b".repeat(64),
        parameterDeltaNorm: 0.2,
        actionPolicyScores: {
          talk: 0.93,
          tool: 0.01,
          imagine: 0.01,
          agent: 0.01,
          ponder: 0.01,
          learn: 0.01,
          evolve: 0.01,
          stop: 0.01
        },
        proposedActionKinds: ["talk"],
        note: "Measured prompt-free activity."
      },
      actions: [
        {
          kind: "talk",
          arguments: {
            message: "I wonder whether these two memories share a pattern.",
            promptTokenCount: 0,
            organic: true
          },
          confidence: 0.93
        }
      ],
      metrics: { plasticityEvents: 8 }
    });
    const service = new BrainService(
      repository,
      { request: requestWorker } as unknown as EngineSupervisor
    );

    const result = await service.idleCycle(brain.id, 0);
    const reloaded = await repository.get(brain.id);
    const conversation = await repository.conversationPage(brain.id);

    expect(result.actions).toEqual([
      expect.objectContaining({ kind: "talk", source: "organic" })
    ]);
    expect(reloaded.messages).toEqual([]);
    expect(reloaded.conversation).toMatchObject({ messageCount: 1 });
    expect(conversation.entries.at(-1)?.message).toMatchObject({
      role: "brain",
      content: "I wonder whether these two memories share a pattern.",
      traceId: "idle-trace",
      runtime: "adaptive-core"
    });
    expect(reloaded.journal?.at(-1)).toMatchObject({
      kind: "reflection",
      summary: "Spoke from prompt-free idle cognition."
    });
  });

  it("treats foreground preemption as an expected idle yield without hiding worker errors", async () => {
    const brain = await repository.create({
      ...DEFAULT_CONFIG,
      name: "Yielding idle brain",
      idleCognition: true
    });
    const requestWorker = vi.fn().mockRejectedValue(
      new BackgroundRequestDeferredError("idle_cycle")
    );
    const service = new BrainService(
      repository,
      { request: requestWorker } as unknown as EngineSupervisor
    );

    await expect(service.idleCycle(brain.id, 0)).resolves.toEqual({
      brainId: brain.id,
      ran: false,
      reason: "foreground-work",
      actions: []
    });

    requestWorker.mockRejectedValueOnce(new Error("real worker crash"));
    await expect(service.idleCycle(brain.id, 0)).rejects.toThrow("real worker crash");
  });

  it("projects an exact completed idle job only once when the worker result is delivered again", async () => {
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Idle receipt fixture", idleCognition: true });
    const jobId = "a".repeat(32), traceId = "b".repeat(32), createdAt = "2026-10-28T00:00:00.000Z";
    const requestWorker = vi.fn().mockResolvedValue({ brainId: brain.id, ran: true,
      trace: { id: traceId, createdAt, idleSpeech: { jobId, promptFree: true, cognitionRepeated: false,
        generatedTokens: 521, stopReason: "learned-boundary" } },
      actions: [{ kind: "talk", arguments: { message: "The actual completed idle result.", idleJobId: jobId,
        promptTokenCount: 0, organic: true } }] });
    const service = new BrainService(repository, { request: requestWorker } as unknown as EngineSupervisor);
    // Explicit protocol fixture admission, not an implicit engine/model Load.
    vi.spyOn(service.instanceLifecycle, "canRun").mockReturnValue(true);
    vi.spyOn(service, "preflightStart").mockResolvedValue(undefined);
    await service.idleCycle(brain.id, 0);
    await service.idleCycle(brain.id, 0);
    const page = await repository.conversationPage(brain.id);
    expect(page.entries.filter((entry) => entry.message?.id === jobId)).toHaveLength(1);
    expect(page.entries.find((entry) => entry.message?.id === jobId)?.message).toMatchObject({ createdAt, traceId });
    expect(await repository.journalById(brain.id, `idle-speech:${jobId}`)).toMatchObject({
      id: `idle-speech:${jobId}`, createdAt, kind: "reflection" });
    requestWorker.mockResolvedValue({ brainId: brain.id, ran: true,
      trace: { id: traceId, createdAt, idleSpeech: { jobId, promptFree: true, cognitionRepeated: false,
        generatedTokens: 521, stopReason: "learned-boundary" } },
      actions: [{ kind: "talk", arguments: { message: "Different result under the same source.", idleJobId: jobId } }] });
    await expect(service.idleCycle(brain.id, 0)).rejects.toThrow("idempotency conflict");
    expect((await repository.conversationPage(brain.id)).entries.filter((entry) => entry.message?.id === jobId)).toHaveLength(1);
  });

  it("refuses an idle action whose job does not match its measured completion trace", async () => {
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Idle source mismatch fixture", idleCognition: true });
    const requestWorker = vi.fn().mockResolvedValue({ brainId: brain.id, ran: true,
      trace: { id: "b".repeat(32), createdAt: "2026-10-28T00:00:00.000Z",
        idleSpeech: { jobId: "a".repeat(32), promptFree: true, cognitionRepeated: false, generatedTokens: 9,
          stopReason: "learned-boundary" } },
      actions: [{ kind: "talk", arguments: { message: "Not that job.", idleJobId: "c".repeat(32) } }] });
    const service = new BrainService(repository, { request: requestWorker } as unknown as EngineSupervisor);
    vi.spyOn(service.instanceLifecycle, "canRun").mockReturnValue(true);
    vi.spyOn(service, "preflightStart").mockResolvedValue(undefined);
    await expect(service.idleCycle(brain.id, 0)).rejects.toThrow("exact original job/trace");
    expect((await repository.conversationPage(brain.id)).entries).toEqual([]);
  });
});
