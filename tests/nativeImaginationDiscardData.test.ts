/** DATA/negative approval-brand and real journal-file components only.
 * Synthetic targets/permissions/admission callbacks do not qualify an OS user
 * decision, loaded Worker, producer EXIT, actual discard or physical RCC.
 */
import { createHash, randomUUID } from "node:crypto";
import { lstat, mkdir, mkdtemp, readFile, readdir, realpath, rm, statfs, truncate } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { checkedNativeImaginationDiscardTarget, checkedNativeImaginationDiscardAck, nativeImaginationDiscardTargetJson } from "../src/shared/nativeImaginationDiscard";
import { NativeImaginationDiscardApproval, requireNativeImaginationDiscardApproval } from "../src/main/nativeImaginationDiscardApproval";
import { persistAuthorizedToolIntent, finishOriginalAuthorizedPlainToolIntent, nativeToolInvocationSha256 } from "../src/main/toolIntentJournal";
import type { ToolInvocation } from "../src/shared/types";

const sha = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
function targetData() {
  const raw = { format: "omni-ultra-native-media-discard-target" as const, version: 1 as const, brainId: "fixture",
    streamId: "original-turn", neuralActionId: "a".repeat(32), ownerNonce: "b".repeat(32), operationId: "c".repeat(64),
    intentSha256: "d".repeat(64), authorizationExecutionId: "11111111-2222-4333-8444-555555555555",
    discardNonce: "e".repeat(32), temporaryFiles: 2, temporaryBytes: 17,
    preservedArtifactFiles: 1, preservedArtifactBytes: 64, targetSha256: "0".repeat(64) };
  return checkedNativeImaginationDiscardTarget({ ...raw, targetSha256: sha(nativeImaginationDiscardTargetJson(raw)) });
}

async function withJournal(run: (owner: string) => Promise<void>) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-native-discard-data-")));
  let succeeded = false;
  try {
    const disk = await statfs(root);
    if (disk.bavail * disk.bsize < 1024 ** 3) throw new Error("Actual component disk is below its 1GiB diagnostic floor.");
    const owner = join(root, "fixture"); await mkdir(owner);
    await run(owner); succeeded = true;
  } finally {
    console.info("NATIVE_DISCARD_DATA_TREE", JSON.stringify({ root, retained: !succeeded, neuralAuthority: false }));
    if (succeeded) await rm(root, { recursive: true });
  }
}
const invocationData = (): ToolInvocation => ({ brainId: "fixture", toolId: "modality.imagine",
  action: "discard-retained-data", arguments: { target: targetData() } });
const permissionData = (id: string) => ({ id, requestId: "synthetic-discard-request", startedAt: "2026-11-01T00:00:00.000Z",
  permission: "ask" as const, permissionRevision: "synthetic-test-DATA-not-operator-approval" });

it("canonicalizes only the closed target DATA and binds the acknowledgement to its exact original operation", () => {
  const target = targetData(), shuffled = Object.fromEntries(Object.entries(target).reverse());
  expect(JSON.stringify(checkedNativeImaginationDiscardTarget(shuffled))).toBe(JSON.stringify(target));
  expect(sha(nativeImaginationDiscardTargetJson(target))).toBe(target.targetSha256);
  expect(Object.isFrozen(target)).toBe(true);
  expect(() => checkedNativeImaginationDiscardTarget({ ...target, confirmed: true })).toThrow("closed original");
  expect(() => checkedNativeImaginationDiscardTarget({ ...target, temporaryBytes: Number.MAX_SAFE_INTEGER + 1 })).toThrow("exact retained operation");
  const executionId = randomUUID(), ack = { format: "omni-ultra-native-media-discarded", version: 1,
    brainId: target.brainId, streamId: target.streamId, neuralActionId: target.neuralActionId, ownerNonce: target.ownerNonce,
    operationId: target.operationId, discardNonce: target.discardNonce, targetSha256: target.targetSha256,
    discardExecutionId: executionId, retiredFiles: 2, retiredBytes: 17 };
  expect(checkedNativeImaginationDiscardAck(ack, target, executionId)).toEqual(ack);
  expect(() => checkedNativeImaginationDiscardAck({ ...ack, discardNonce: "f".repeat(32) }, target, executionId)).toThrow("acknowledgement changed");
});

it("does not accept JSON or an overridden prototype method as an actual native operator decision", () => {
  const target = targetData();
  expect(() => Reflect.construct(NativeImaginationDiscardApproval, [{}, target])).toThrow("no caller-issued approval");
  const forged = Object.assign(Object.create(NativeImaginationDiscardApproval.prototype), { require: () => undefined });
  expect(forged instanceof NativeImaginationDiscardApproval).toBe(true);
  expect(() => requireNativeImaginationDiscardApproval(forged, target)).toThrow("actual operator decision");
  expect(() => requireNativeImaginationDiscardApproval({ confirmed: true, target }, target)).toThrow("actual operator decision");
});

it("finishes only an actual original plain journal receipt without rewriting or reissuing it", () => withJournal(async owner => {
  const invocation = invocationData(), executionId = randomUUID();
  const path = await persistAuthorizedToolIntent(owner, invocation, permissionData(executionId));
  const before = await readFile(path), admitted: number[] = [];
  await finishOriginalAuthorizedPlainToolIntent(owner, invocation, executionId, path, async bytes => { admitted.push(bytes); });
  expect(await readFile(path)).toEqual(before); expect(admitted).toHaveLength(2);
  expect(await readdir(join(owner, "engine", "operational-tool-intents"))).toEqual([`${executionId}.json`]);
  await expect(finishOriginalAuthorizedPlainToolIntent(owner, { ...invocation }, executionId, path, async () => undefined))
    .rejects.toThrow("no original privately retained");
}));

it("rejects real file growth during metadata admission before reading an unadmitted extent", () => withJournal(async owner => {
  const invocation = invocationData(), executionId = randomUUID();
  const path = await persistAuthorizedToolIntent(owner, invocation, permissionData(executionId));
  let admissions = 0;
  await expect(finishOriginalAuthorizedPlainToolIntent(owner, invocation, executionId, path, async () => {
    admissions++; await truncate(path, 2 * 1024 * 1024);
  })).rejects.toThrow("changed during metadata admission");
  expect(admissions).toBe(1); expect((await lstat(path)).size).toBe(2 * 1024 * 1024);
  expect(await readdir(join(owner, "engine", "operational-tool-intents"))).toEqual([`${executionId}.json`]);
}));

it("does not use plain completion to settle a native-effect claim protocol", () => withJournal(async owner => {
  const invocation = invocationData(), executionId = randomUUID();
  const nativeEffect = { format: "omni-main-native-tool-intent" as const, version: 1 as const, brainId: "fixture",
    chatTurnId: "synthetic-turn", nativeActionId: "f".repeat(32), actionEventId: "synthetic-action",
    invocationSha256: nativeToolInvocationSha256(invocation) };
  const path = await persistAuthorizedToolIntent(owner, invocation, { ...permissionData(executionId), nativeEffect });
  const before = await readFile(path);
  await expect(finishOriginalAuthorizedPlainToolIntent(owner, invocation, executionId, path, async () => undefined))
    .rejects.toThrow("cannot replace native claims");
  expect(await readFile(path)).toEqual(before);
  expect(await readdir(join(owner, "engine", "operational-tool-intents"))).toHaveLength(2);
}));

it("requires the entire reviewed temporary tally before acknowledging successful discard", () => {
  const target = targetData(), executionId = randomUUID();
  const ack = { format: "omni-ultra-native-media-discarded", version: 1, brainId: target.brainId, streamId: target.streamId,
    neuralActionId: target.neuralActionId, ownerNonce: target.ownerNonce, operationId: target.operationId, discardNonce: target.discardNonce,
    targetSha256: target.targetSha256, discardExecutionId: executionId, retiredFiles: target.temporaryFiles, retiredBytes: target.temporaryBytes };
  expect(checkedNativeImaginationDiscardAck(ack, target, executionId).retiredBytes).toBe(target.temporaryBytes);
  for (const changed of [{ retiredFiles: 1 }, { retiredFiles: 3 }, { retiredBytes: 16 }, { retiredBytes: 18 }]) {
    expect(() => checkedNativeImaginationDiscardAck({ ...ack, ...changed }, target, executionId)).toThrow("acknowledgement changed");
  }
  const rawEmpty = { ...target, temporaryFiles: 0, temporaryBytes: 0 };
  const empty = checkedNativeImaginationDiscardTarget({ ...rawEmpty, targetSha256: sha(nativeImaginationDiscardTargetJson(rawEmpty)) });
  expect(checkedNativeImaginationDiscardAck({ ...ack, targetSha256: empty.targetSha256, retiredFiles: 0, retiredBytes: 0 }, empty, executionId).retiredFiles).toBe(0);
});
