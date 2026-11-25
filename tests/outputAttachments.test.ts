/** Owned temporary files and fake host authority only; no engine/brain creation. */
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { BrainRepository } from "../src/main/brainRepository";
import { TaskAttachmentService } from "../src/main/taskAttachmentService";
import { FileToolService, FileToolEffectError, type FileToolContext } from "../src/main/fileToolService";
import type { ChatOutputAttachmentReceipt } from "../src/shared/taskAttachments";
import { mergeTaskAttachmentWorkspace, rekeyTaskAttachmentWorkspace, validateTaskAttachmentWorkspace } from "../src/main/taskAttachmentPortability";

vi.mock("../src/main/streamingZip", () => ({ ensureDiskReserve: vi.fn(async () => undefined) }));
let root: string, files: FileToolService, attachments: TaskAttachmentService, allowed: boolean;
let afterPublish: (() => void) | undefined;
const digest = (value: string) => createHash("sha256").update(value).digest("hex");
const context = (): FileToolContext => ({ chatTurnId: "current-turn", policyRevision: "policy-1", assertCurrent: async () => {
  if (!allowed) throw new Error("Current file permission is Off");
} });
beforeEach(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "omni-output-attachment-"))); allowed = true; afterPublish = undefined;
  attachments = new TaskAttachmentService({ get: async (id: string) => {
    if (id !== "fixture") throw new Error("Wrong fixture owner"); return { id };
  }, brainDirectory: () => root } as unknown as BrainRepository);
  files = new FileToolService({ root: async () => root, readTask: (...args) => attachments.readForTurn(...args),
    attachmentPermission: async () => "current-task-policy", assertTaskSource: async () => undefined,
    checkResources: async () => undefined, reserveWrite: async () => undefined,
    publishOutput: async (...args) => { const result = await attachments.publishOutputFile(...args); afterPublish?.(); return result; } });
});
afterEach(async () => { await files.close(); await rm(root, { recursive: true, force: true }); });
const attach = async (path: string, requestId = "output-request", signal = new AbortController().signal) =>
  await files.execute("fixture", "attach", { path }, requestId, signal, context()) as ChatOutputAttachmentReceipt;

it("retains output bytes separately from immutable human input and saves only the exact retained copy", async () => {
  const human = await attachments.stageBytes("fixture", { requestId: "input", data: Buffer.from("human input"), displayName: "input.txt",
    mimeType: "text/plain", kind: "file", source: { kind: "local-file", selectedAt: new Date().toISOString() } });
  await attachments.bindToTurn("fixture", "current-turn", [human.id]);
  const path = join(root, "generated.txt"); await writeFile(path, "generated report");
  const result = await attach(path);
  expect(result).toMatchObject({ format: "omni-chat-output-attachment", brainId: "fixture", turnId: "current-turn", ingestionStarted: false, parametersChanged: false,
    attachment: { state: "bound", displayName: "generated.txt", contentSha256: digest("generated report") } });
  expect(result.bindingTurnId).not.toBe(result.turnId);
  expect((await attachments.handlesForTurn("fixture", "current-turn")).map(value => value.id)).toEqual([human.id]);
  expect(JSON.stringify(result)).not.toContain(root);
  await writeFile(path, "changed original"); allowed = false;
  const saved = join(root, "user-chosen-copy.txt");
  await attachments.saveRetainedCopy("fixture", result.attachment.id, result.attachment.contentSha256, saved);
  expect(await readFile(saved, "utf8")).toBe("generated report");
  await expect(attach(path, "off-request")).rejects.toThrow("Off");
  await expect(attachments.saveRetainedCopy("fixture", result.attachment.id, result.attachment.contentSha256, saved)).rejects.toThrow("not overwritten");
  expect(await readFile(saved, "utf8")).toBe("generated report");
});

it("reuses identical output requests but rejects changed bytes, forged hashes, foreign owners and symbolic sources", async () => {
  const path = join(root, "report.txt"); await writeFile(path, "original");
  const first = await attach(path), second = await attach(path);
  expect(second.attachment).toEqual(first.attachment);
  await expect(attachments.saveRetainedCopy("fixture", first.attachment.id, "a".repeat(64), join(root, "wrong.txt"))).rejects.toThrow("exact retained");
  await expect(attachments.saveRetainedCopy("other", first.attachment.id, first.attachment.contentSha256, join(root, "wrong.txt"))).rejects.toThrow("owner");
  await writeFile(path, "modified"); await expect(attach(path)).rejects.toThrow("different immutable");
  const alias = join(root, "alias.txt"); await symlink(path, alias);
  await expect(attach(alias, "link")).rejects.toThrow("symbolic");
  await expect(files.execute("fixture", "attach", { path }, "no-turn", new AbortController().signal, { ...context(), chatTurnId: undefined })).rejects.toThrow("owning chat turn");
});

it("attaches a selected current-task file without ingestion and rejects tampered retained bytes on save", async () => {
  const input = await attachments.stageBytes("fixture", { requestId: "input", data: Buffer.from("selected bytes"), displayName: "selected.txt",
    mimeType: "text/plain", kind: "file", source: { kind: "local-file", selectedAt: new Date().toISOString() } });
  await attachments.bindToTurn("fixture", "current-turn", [input.id]);
  const result = await files.execute("fixture", "attach", { attachmentId: input.id }, "selected-output", new AbortController().signal, context()) as ChatOutputAttachmentReceipt;
  expect(result.attachment.id).not.toBe(input.id); expect(result.attachment.contentSha256).toBe(input.contentSha256);
  await writeFile(join(root, "attachments", "blobs", `${input.contentSha256}.data`), "tampered bytes");
  await expect(attachments.saveRetainedCopy("fixture", result.attachment.id, result.attachment.contentSha256, join(root, "tampered-copy.txt"))).rejects.toThrow();
});

it("keeps an actual publication receipt if Stop arrives after the immutable output was bound", async () => {
  const path = join(root, "complete.txt"), controller = new AbortController(); await writeFile(path, "already saved");
  afterPublish = () => controller.abort(new Error("late Stop"));
  let failure: unknown; try { await attach(path, "late-stop", controller.signal); } catch (error) { failure = error; }
  expect(failure).toBeInstanceOf(FileToolEffectError);
  const receipt = (failure as FileToolEffectError).receipt;
  expect(receipt).toMatchObject({ attachmentPublished: true, ingestionStarted: false });
  const result = receipt as unknown as ChatOutputAttachmentReceipt;
  await attachments.saveRetainedCopy("fixture", result.attachment.id, result.attachment.contentSha256, join(root, "stopped-copy.txt"));
  expect(await readFile(join(root, "stopped-copy.txt"), "utf8")).toBe("already saved");
});

it("preserves a genuinely empty output file", async () => {
  const path = join(root, "empty.txt"); await writeFile(path, ""); const result = await attach(path);
  expect(result.attachment.bytes).toBe(0);
  await attachments.saveRetainedCopy("fixture", result.attachment.id, result.attachment.contentSha256, join(root, "empty-copy.txt"));
  expect((await readFile(join(root, "empty-copy.txt"))).length).toBe(0);
  expect(await validateTaskAttachmentWorkspace(root, "fixture")).toBe(true);
});

it("attaches multiple files under one turn using separate host action identities", async () => {
  const firstPath = join(root, "one.txt"), secondPath = join(root, "two.txt");
  await writeFile(firstPath, "one"); await writeFile(secondPath, "two");
  const signal = new AbortController().signal;
  const first = await files.execute("fixture", "attach", { path: firstPath }, "same-turn-correlation", signal, { ...context(), actionId: "first-action" }) as ChatOutputAttachmentReceipt;
  const second = await files.execute("fixture", "attach", { path: secondPath }, "same-turn-correlation", signal, { ...context(), actionId: "second-action" }) as ChatOutputAttachmentReceipt;
  expect(first.turnId).toBe(second.turnId); expect(first.bindingTurnId).not.toBe(second.bindingTurnId);
  expect(first.requestId).toBe("first-action"); expect(second.requestId).toBe("second-action");
});

it("keeps copied and merged output review exact without activating retired model file access", async () => {
  const path = join(root, "portable.txt"); await writeFile(path, "saved output only"); const receipt = await attach(path);
  const copied = join(root, "copied"), merged = join(root, "merged"); await mkdir(copied); await mkdir(merged);
  await cp(join(root, "attachments"), join(copied, "attachments"), { recursive: true });
  await rekeyTaskAttachmentWorkspace(copied, "fixture", "copy-owner");
  const copyService = new TaskAttachmentService({ get: async () => ({ id: "copy-owner" }), brainDirectory: () => copied } as unknown as BrainRepository);
  const copiedHandle = await copyService.outputHandleForUser("copy-owner", receipt);
  expect(copiedHandle.id).toBe(receipt.attachment.id); expect(copiedHandle.brainId).toBe("copy-owner");
  // Merge consumes its already-rekeyed parent snapshot and keeps source provenance dormant.
  await rekeyTaskAttachmentWorkspace(copied, "copy-owner", "merged-owner");
  await mergeTaskAttachmentWorkspace(copied, merged, "merged-owner", "fixture");
  const mergedService = new TaskAttachmentService({ get: async () => ({ id: "merged-owner" }), brainDirectory: () => merged } as unknown as BrainRepository);
  const retained = await mergedService.outputHandleForUser("merged-owner", receipt);
  expect(retained.state).toBe("retired"); expect(retained.id).not.toBe(receipt.attachment.id);
  await expect(mergedService.readForTurn("merged-owner", receipt.bindingTurnId, retained.id)).rejects.toThrow("exact chat task");
  await mergedService.saveRetainedCopy("merged-owner", retained.id, retained.contentSha256, join(root, "merged-copy.txt"));
  expect(await readFile(join(root, "merged-copy.txt"), "utf8")).toBe("saved output only");
  await expect(mergedService.outputHandleForUser("merged-owner", { ...receipt, requestId: "forged" })).rejects.toThrow("exact binding");
});
