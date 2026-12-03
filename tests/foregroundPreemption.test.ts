import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import {
  BrainService,
  LARGE_FOREGROUND_LOAD_TIMEOUT_MS,
  STANDARD_FOREGROUND_LOAD_TIMEOUT_MS,
  foregroundLoadTimeoutMs
} from "../src/main/brainService";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { ENGINE_REQUEST_NO_DEADLINE } from "../src/main/engineSupervisor";
import { DEFAULT_CONFIG } from "../src/shared/types";
import { loadFixtureInstance } from "./fixtures/loadedInstance";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";

describe("same-brain foreground preemption", () => {
  it("claims the worker before chat waits on the repository write lock", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-foreground-writer-"));
    let release!: () => void;
    let drained: Promise<unknown> | undefined;
    try {
      const repository = new BrainRepository(join(root, "brains"));
      await repository.initialize();
      const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Foreground lock fixture" });
      const claimForeground = vi.fn(async () => undefined);
      const requestStream = vi.fn(async () => ({ text: "hi" }));
      const service = new BrainService(repository, { claimForeground, requestStream,
        request: vi.fn(async () => ({})) } as unknown as EngineSupervisor);
      await loadFixtureInstance(service, brain.id);
      let entered!: () => void;
      const started = new Promise<void>(resolve => { entered = resolve; });
      const held = new Promise<void>(resolve => { release = resolve; });
      const writer = withBrainWrite(repository, brain.id, async () => { entered(); await held; });
      await started;
      const chat = service.chat(brain.id, "hello");
      drained = Promise.allSettled([writer, chat]);
      await vi.waitFor(() => expect(claimForeground).toHaveBeenCalledOnce());
      expect(requestStream).not.toHaveBeenCalled();
      release(); await writer;
      await expect(chat).resolves.toMatchObject({ brainMessage: { content: "hi" } });
    } finally {
      release?.();
      await drained;
      await rm(root, { recursive: true, force: true });
    }
  });

  it("gives a large persisted substrate a bounded 30-minute cold-load window", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-load-timeout-"));
    const engineDirectory = join(root, "engine");
    await mkdir(engineDirectory);
    try {
      await writeFile(
        join(engineDirectory, "brain.json"),
        JSON.stringify({
          substrate: { persistence: { shardCount: 9_456 } }
        }),
        "utf8"
      );
      await expect(foregroundLoadTimeoutMs(root)).resolves.toBe(
        LARGE_FOREGROUND_LOAD_TIMEOUT_MS
      );

      await writeFile(
        join(engineDirectory, "brain.json"),
        JSON.stringify({
          substrate: { persistence: { shardCount: 64 } }
        }),
        "utf8"
      );
      await expect(foregroundLoadTimeoutMs(root)).resolves.toBe(
        STANDARD_FOREGROUND_LOAD_TIMEOUT_MS
      );
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it("runs the complete online-learning chat turn without a wall-clock deadline", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-chat-deadline-"));
    try {
      const repository = new BrainRepository(join(root, "brains"));
      await repository.initialize();
      const brain = await repository.create({
        ...DEFAULT_CONFIG,
        name: "Online chat deadline fixture"
      });
      const controller = new AbortController();
      const request = vi.fn(async () => ({}));
      const requestStream = vi.fn(async () => ({ text: "hi" }));
      const engine = {
        claimForeground: vi.fn(async () => undefined),
        request,
        requestStream
      } as unknown as EngineSupervisor;
      const service = new BrainService(repository, engine);
      await loadFixtureInstance(service, brain.id);

      await expect(
        service.chat(brain.id, "hello", controller.signal)
      ).resolves.toMatchObject({
        humanMessage: { content: "hello" },
        brainMessage: { content: "hi" }
      });
      expect(requestStream).toHaveBeenCalledWith(
        "chat",
        expect.objectContaining({
          brainId: brain.id,
          input: "hello",
          storagePath: repository.brainDirectory(brain.id)
        }),
        expect.any(Function),
        ENGINE_REQUEST_NO_DEADLINE,
        controller.signal,
        expect.any(String),
        "foreground",
        expect.objectContaining({
          owner: "chat",
          requestId: expect.any(String),
          turnId: expect.any(String)
        })
      );
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });
});
