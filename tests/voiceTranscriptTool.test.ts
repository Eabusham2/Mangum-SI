import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { ToolExecutor } from "../src/main/toolExecutor";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import type { ToolExecutionContext } from "../src/main/learningExecutionContext";
import type { ToolInvocation, ToolPermissionLevel } from "../src/shared/types";

it("saves a native transcript through the real tool dispatcher without giving it to a reviewer or learner", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-native-voice-transcript-")), brainId = "voice-owner", turnId = "voice-turn";
  await mkdir(join(root, brainId));
  const source = { brainId, turnId, utteranceId: "mic-one", inputSha256: "a".repeat(64) };
  const toolId = "studio.voice-transcript", words = "Sí, mañana a las nueve.";
  const invocation: ToolInvocation = { brainId, toolId, action: "save", arguments: { text: words } };
  const record = vi.fn(async () => undefined), learner = vi.fn(async () => undefined), snapshot = vi.fn();
  let level: ToolPermissionLevel = "auto";
  const service = { repository: { brainDirectory: () => join(root, brainId) },
    listToolPermissions: async () => [{ toolId, label: "Save voice transcript", level, revision: 1, updatedAt: new Date(0).toISOString() }],
    onToolPermissionChanged: () => undefined, authorizeInlineImagination: async () => undefined,
    queueCompletedToolExecution: learner } as unknown as BrainService;
  const executor = new ToolExecutor(service, {} as RuntimeJobManager);
  executor.setActionReviewer({ snapshot, onConfigurationChanged: () => () => undefined } as unknown as Parameters<ToolExecutor["setActionReviewer"]>[0]);
  try {
    expect(await executor.execute(invocation)).toMatchObject({ state: "failed", error: expect.stringContaining("native microphone") });
    const context: ToolExecutionContext = { actionEventId: "transcript-event", nativeActionId: "b".repeat(32), chatTurnId: turnId,
      currentVoiceTranscriptSource: () => source };
    expect(await executor.execute({ ...invocation, arguments: { text: words, turnId: "forged" } }, undefined, turnId, record, context))
      .toMatchObject({ state: "failed" });
    const saved = await executor.execute(invocation, undefined, turnId, record, context);
    expect(saved, saved.error).toMatchObject({ state: "complete", output: {
      format: "omni-voice-transcript", version: 1, ...source, text: words } });
    expect(record).toHaveBeenCalledWith(expect.objectContaining({ state: "complete", output: expect.objectContaining({ text: words }) }));
    level = "off";
    expect(await executor.execute(invocation, undefined, turnId, record, context)).toMatchObject({ state: "failed", error: expect.stringContaining("disabled") });
    expect(learner).not.toHaveBeenCalled();
    expect(snapshot).not.toHaveBeenCalled();
  } finally {
    executor.cancel(brainId); await rm(root, { recursive: true, force: true });
  }
});
