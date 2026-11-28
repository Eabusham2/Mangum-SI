import { createHash, randomUUID } from "node:crypto";
import { lstat, mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { readRecoveredMiniInlineArtifact } from "../src/main/chatOutputCustody";
import { CompletedActionEvidenceStore } from "../src/main/completedActionEvidence";
import { BrainService } from "../src/main/brainService";
import { MediaArtifactRegistry } from "../src/main/mediaArtifactRegistry";
import type { SavedMiniConnectedSource } from "../src/main/miniConnectedRuntimePlan";
import { nativeToolInvocationSha256, persistAuthorizedToolIntent, readUnresolvedNativeToolIntent } from "../src/main/toolIntentJournal";

const sha = (bytes: Buffer | string) => createHash("sha256").update(bytes).digest("hex");

it.each(["complete", "failed"] as const)("recovers actually committed Mini media after a %s Main read without a Worker", async retainedState => {
  const temporary = await realpath(await mkdtemp(join(tmpdir(), "omni-mini-inline-")));
  const brainId = "fixture", directory = join(temporary, brainId), engine = join(directory, "engine");
  const chatTurnId = "original-turn", nativeActionId = "a".repeat(32), actionEventId = "original-event";
  const graph = "b".repeat(64), executionId = randomUUID(), startedAt = "2026-06-01T00:00:00.000Z";
  const finishedAt = "2026-06-01T00:00:01.000Z", jobId = "original-job";
  const invocation = { brainId, toolId: "modality.imagine", action: "generate",
    arguments: { modality: "image", prompt: "private original", chatTurnId, neuralActionId: nativeActionId } };
  const binding = { brainId, chatTurnId, nativeActionId, actionEventId, invocationSha256: nativeToolInvocationSha256(invocation),
    format: "omni-main-native-tool-intent" as const, version: 1 as const };
  const metadata = JSON.stringify({ format: "omni-mini-connected-engine", formatVersion: 1, brain_id: brainId, architectureSha256: graph });
  const source = { brainId, selectedRootSha256: sha(metadata), descriptor: { sha256: graph, formatVersion: 9, graphId: brainId } } as SavedMiniConnectedSource;
  const file = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAANUlEQVR4nGMsqO1SxwZYLCws4BxkNuODt7+w6mCUUDUibBSygWgSCB7jgbO3sNvxg1UIqwQAfkokXtMgbtUAAAAASUVORK5CYII=", "base64");
  const relative = `artifacts/${sha(file)}.png`, artifact = join(engine, relative);
  const admit = vi.fn(async () => undefined);
  const media = new MediaArtifactRegistry(() => directory), afterRestart = new MediaArtifactRegistry(() => directory);
  try {
    await mkdir(join(engine, "artifacts"), { recursive: true });
    await writeFile(join(engine, "brain.json"), metadata);
    await persistAuthorizedToolIntent(directory, invocation, { id: executionId, requestId: "request",
      startedAt, permission: "auto", permissionRevision: "revision", nativeEffect: binding });
    const intent = (await readUnresolvedNativeToolIntent(directory, invocation, binding, admit))!;
    expect(intent.executionId).toBe(executionId);
    await expect(readRecoveredMiniInlineArtifact(directory, source, intent, "image", { admit })).resolves.toBeUndefined();
    await expect(readRecoveredMiniInlineArtifact(directory, source, { ...intent }, "image", { admit })).rejects.toThrow(/actual previously authorized/);
    const receiptDirectory = join(engine, ".mini-connected-inline-receipts");
    await mkdir(receiptDirectory);
    const output = { brainId, modality: "image", mimeType: "image/png", artifactSha256: sha(file), neuralActionId: nativeActionId,
      generatedDuringChat: true, seed: 8 };
    await writeFile(artifact, file);
    const info = await lstat(artifact, { bigint: true });
    const receipt = { format: "omni-mini-connected-inline-artifact", version: 1, executionId, intentSha256: intent.intentSha256, binding,
      architectureSha256: graph, attentionEpoch: 0, jobId, artifactPath: relative, artifactBytes: file.length,
      artifactIdentity: [info.dev, info.ino, info.mtimeNs].map(String), output, finishedAt };
    const receiptPath = join(receiptDirectory, `${executionId}.json`);
    await writeFile(receiptPath, JSON.stringify(receipt));
    const store = new CompletedActionEvidenceStore(engine, brainId, admit);
    const recover = async (original: typeof intent) => {
      const proof = await readRecoveredMiniInlineArtifact(directory, source, original, "image", { admit });
      return proof && { id: original.executionId, toolId: invocation.toolId, action: invocation.action, state: "complete" as const,
        startedAt: original.startedAt, finishedAt: proof.finishedAt, output: proof.output };
    };
    const owner = { turnId: chatTurnId, neuralActionId: nativeActionId };
    await expect(store.recoverNativeEffect(invocation, owner, recover)).resolves.toMatchObject({ id: executionId, finishedAt,
      output: { ...output, path: artifact } });
    await expect(store.recoverNativeEffect({ ...invocation, arguments: { ...invocation.arguments, prompt: "another" } }, owner, recover))
      .rejects.toThrow(/changed its operands/);
    const service = { actionEvidenceStore: () => store, mediaArtifacts: media, currentChatAttentionEpoch: async () => 0,
      repository: { automaticLearningTurnAllowed: async () => true, assertUnlearningSnapshotAllowed: async () => undefined,
        get: async () => ({}), connectedMiniChatSource: () => source, brainDirectory: () => directory, admitMetadataTransfer: admit } };
    const recoverInMain = (registry: MediaArtifactRegistry) => BrainService.prototype.recoverCompletedNativeEffect.call(
      { ...service, mediaArtifacts: registry } as unknown as BrainService, invocation, owner);
    const first = (await recoverInMain(media))!;
    expect(first).toMatchObject({ id: executionId, output: { jobId, mediaUrl: expect.stringMatching(/^omni-media:/) } });
    expect(first.output).not.toHaveProperty("path");
    await store.stageTool(invocation, retainedState === "complete" ? first : { ...first, state: "failed", output: undefined,
      recoveredEffectReceipt: undefined, dispatchStarted: true, error: "The already published result lost its acknowledgement." }, chatTurnId, actionEventId);
    const reopened = await recoverInMain(afterRestart);
    expect(reopened).toMatchObject({ id: executionId, startedAt, finishedAt, output: { jobId, mediaUrl: expect.stringMatching(/^omni-media:/) } });
    expect(reopened?.output).not.toEqual(first.output); // original file, new Main request lease
    expect((await afterRestart.listArtifacts(brainId)).artifacts).toHaveLength(1);
    await writeFile(receiptPath, JSON.stringify({ ...receipt, attentionEpoch: 1 }));
    await expect(store.recoverNativeEffect(invocation, owner, recover)).rejects.toThrow(/epoch/);
    await writeFile(receiptPath, JSON.stringify(receipt));
    await writeFile(artifact, Buffer.alloc(file.length, 13));
    await expect(store.recoverNativeEffect(invocation, owner, recover)).rejects.toThrow(/artifact checksum/);
    expect(admit).toHaveBeenCalled();
  } finally { media.dispose(); afterRestart.dispose(); await rm(temporary, { recursive: true, force: true }); }
});
