/** Actual closed host files/SQLite with synthetic native-context callbacks. No brain/model/decoder is constructed. */
import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { chromium, expect as browserExpect } from "@playwright/test";
import { TaskAttachmentStore } from "../src/main/taskAttachmentStore";
import { TaskContinuationScopeStore } from "../src/main/taskContinuationScope";
import { snapshotLearningWorkspace, adoptLearningWorkspace } from "../src/main/learningWorkspacePortability";
import { mergeTaskAttachmentWorkspace, rekeyTaskAttachmentWorkspace, validateTaskAttachmentWorkspace } from "../src/main/taskAttachmentPortability";
import { InheritedTaskFiles, pairedInheritedTaskFileApproval } from "../src/main/inheritedTaskFiles";
import { InheritedTaskFileReviewStore, hasInheritedTaskFileReviews } from "../src/main/inheritedTaskFileReviewStore";
import { inheritedTaskFileClosure, inheritedTaskFileHash, type InheritedTaskFileNativeContext } from "../src/main/inheritedTaskFileClosure";
import { TaskAttachmentReadVerifier } from "../src/main/taskAttachmentReadVerifier";
import { DEFAULT_CONFIG, type BrainDocument, type ToolPermissionRecord } from "../src/shared/types";
import type { InstanceLifecycleState } from "../src/shared/instanceLifecycle";
import type { InstanceResumeAttachment } from "../src/shared/instanceLifecycleApi";
import type { InheritedTaskFileReview } from "../src/shared/inheritedTaskFiles";
import { MobileGateway } from "../src/main/mobileGateway";
import { BrainService } from "../src/main/brainService";
import { chatTurnKey } from "../src/shared/chatTurnKey";
import { ToolExecutor } from "../src/main/toolExecutor";
import type { RuntimeJobManager } from "../src/main/brainService";
import type { BrainRepository } from "../src/main/brainRepository";
import { TaskAttachmentService } from "../src/main/taskAttachmentService";
import { TaskContinuationAttachments } from "../src/main/taskContinuationAttachments";

const roots: string[] = [], time = "2026-10-13T00:00:00.000Z";
const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
afterEach(async () => { vi.restoreAllMocks(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

async function fixture(warm = false, permissionLevel: ToolPermissionRecord["level"] = "ask", folder = false, media = false) {
  const temporary = await mkdtemp(join(tmpdir(), "omni-inherited-file-review-")); roots.push(temporary);
  const sourceBrainId = "source-parent", brainId = "destination-owner";
  const source = join(temporary, "source"), root = join(temporary, brainId);
  await Promise.all([mkdir(join(source, "engine"), { recursive: true }), mkdir(join(root, "engine"), { recursive: true })]);
  const sourceStore = new TaskAttachmentStore(source, sourceBrainId);
  const stage = async (name: string, turnId?: string) => {
    if (folder && name === "task") {
      const selected = join(temporary, "task-input-folder"); await mkdir(join(selected, "nested"), { recursive: true });
      await writeFile(join(selected, "nested", "note.txt"), "original task folder bytes");
      const [handle] = await sourceStore.stagePaths(`source-${name}`, [{ path: selected }], "folder");
      if (turnId) await sourceStore.bindToTurn(turnId, [handle!.id]);
      return handle!;
    }
    const handle = await sourceStore.stageBytes(`source-${name}`, { data: Buffer.from(`original ${name} bytes`), displayName: `${name}${media && name === "task" ? ".png" : ".txt"}`,
      kind: media && name === "task" ? "image" : "file", mimeType: media && name === "task" ? "image/png" : "text/plain",
      source: { kind: "local-file", originalPath: `/private/original/${name}.txt`, selectedAt: time } });
    if (turnId) await sourceStore.bindToTurn(turnId, [handle.id]); return handle;
  };
  const file = await stage("task", "source-task"), history = await stage("history", "other-task"), unsent = await stage("unsent");
  let earlier: Awaited<ReturnType<typeof stage>> | undefined;
  if (warm) {
    earlier = await stage("earlier", "earlier-task");
    new TaskContinuationScopeStore(TaskAttachmentStore.databasePath(source), sourceBrainId).transfer({ brainId: sourceBrainId,
      predecessorTurnId: "earlier-task", successorTurnId: "source-task", predecessorInputSha256: sha("earlier-task"), successorInputSha256: sha("source-task"), attentionEpoch: 3 });
  }
  const sourceMetadata = Buffer.from(JSON.stringify({ brain_id: sourceBrainId })); await writeFile(join(source, "engine", "brain.json"), sourceMetadata);
  const archive = await snapshotLearningWorkspace(source, join(temporary, "sealed-workspace"), sourceBrainId);
  const stageRoot = join(temporary, "stage"); await mkdir(stageRoot);
  await adoptLearningWorkspace(archive!, stageRoot, brainId);
  await mergeTaskAttachmentWorkspace(stageRoot, root, brainId, sourceBrainId, undefined, new Map([["source-task", "root-task"]]));
  const parent = join(root, "merge", "parents", sourceBrainId); await mkdir(join(parent, "engine"), { recursive: true });
  await writeFile(join(parent, "engine", "brain.json"), sourceMetadata);
  await cp(archive!.root, join(parent, "portable-learning-workspace"), { recursive: true });
  const inventory = await readFile(join(parent, "portable-learning-workspace", "inventory.sqlite3"));
  const generationSha256 = sha("synthetic registered generation"), descriptorSha256 = sha("synthetic registered descriptor");
  await writeFile(join(root, "merge", "parents.jsonl"), [
    { format: "omni-full-merge-parent-index", formatVersion: 1, parents: [{ brainId: sourceBrainId, generationSha256 }] },
    { parentId: sourceBrainId, path: "engine/brain.json", sha256: sha(sourceMetadata), bytes: sourceMetadata.length },
    { parentId: sourceBrainId, path: "portable-learning-workspace/inventory.sqlite3", sha256: sha(inventory), bytes: inventory.length }
  ].map(value => JSON.stringify(value)).join("\n") + "\n");
  await writeFile(join(root, "engine", "brain.json"), JSON.stringify({ brain_id: brainId, connected_regions: { sha256: descriptorSha256,
    regions: [{ regionId: "registered-region", parentId: sourceBrainId, enginePath: `merge/parents/${sourceBrainId}/engine`,
      metadataSha256: sha(sourceMetadata), generationSha256 }] } }));
  const context: InheritedTaskFileNativeContext = { brainId, executionId: sha("synthetic native execution"), frontier: { checkpointId: "c".repeat(32), turnId: "root-task",
    inputSha256: sha("source-task"), lastStreamSequence: 7, sampledTokens: 3, publishedTokens: 2,
    phase: "native-text-token-boundary", exactSupportedResume: true }, inputSha256: sha("source-task"), sourceBrainId,
    sourceTurnId: "source-task", sourceAttentionEpoch: 3, rootAttentionEpoch: 0, descriptorSha256,
    regionPath: ["registered-region"], sourceManifestSha256: sha("synthetic source manifest"), sourceBindingId: sha("synthetic source binding") };
  let active = false, epoch = 0, permissionRevision = 1;
  const permissions = async () => [{ toolId: "task.attachments", label: "Task files", level: permissionLevel, updatedAt: time, revision: permissionRevision }] as ToolPermissionRecord[];
  const nativeContext = vi.fn(async () => ({ ...structuredClone(context), rootAttentionEpoch: epoch }));
  const verifier = new TaskAttachmentReadVerifier({ strongLocalChangeTimes: async () => true });
  const options = { root: () => root, context: nativeContext, permissions, rootEpoch: async () => epoch,
    assertActive: (value: InheritedTaskFileNativeContext) => {
      if (!active || value.brainId !== brainId || value.executionId !== context.executionId || value.inputSha256 !== context.inputSha256) throw new Error("No actual current inherited execution");
    }, verifier };
  const files = new InheritedTaskFiles(options);
  const alias = (id: string) => inheritedTaskFileHash({ parentBrainId: sourceBrainId, attachmentId: id });
  const approve = async () => {
    const review = await files.prepare({ brainId, executionId: context.executionId });
    if (!review) throw new Error("Fixture has no task files");
    const receipt = await files.approve({ brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 });
    await files.enter({ ...structuredClone(context), rootAttentionEpoch: epoch }); active = true;
    return { review, receipt };
  };
  return { temporary, source, root, parent, brainId, sourceBrainId, sourceStore, file, earlier, history, unsent, files, context, options,
    nativeContext, verifier, alias, approve, setActive: (value: boolean) => { active = value; }, setEpoch: (value: number) => { epoch = value; },
    changePermission: () => { permissionRevision++; } };
}

interface PairedResumePage { id: string; disclosure: string; page: number; pageCount: number; pageSha256: string; }

async function pairedResume(f: Awaited<ReturnType<typeof fixture>>, consent: (review: InheritedTaskFileReview, signal: AbortSignal) => Promise<boolean>) {
  const { brainId, executionId, frontier, sourceBrainId } = f.context;
  const brain: BrainDocument = { schemaVersion: 1, releaseFormat: "stable-1.0", id: brainId, name: "Merged fixture",
    createdAt: time, updatedAt: time, readiness: { state: "ready", startedAt: time, completedAt: time },
    lineage: { rootId: brainId, generation: 0 }, config: DEFAULT_CONFIG, concepts: {}, synapses: {}, ideas: [], workingMemory: [],
    liquidState: { values: [], timeConstants: [], lastUpdatedAt: time }, messages: [], traces: [], trainingSources: [],
    counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 } };
  const presentation: InstanceResumeAttachment = { brainId, inheritedExecutionId: executionId, frontier,
    input: "saved private input", publishedText: "Saved prefix.", hostAttached: false, priorActions: [] };
  const lifecycle: InstanceLifecycleState = { brainId, phase: "loaded", revision: 1, autoLoad: false, learnedRuntimeResident: true,
    updatedAt: time, pausedJobIds: [], reconnect: [], resumeCompatibility: { compatible: true }, inheritedExecutions: {
      format: "omni-connected-execution-queue", pending: 1, rootMutationHeld: true, activeExecutionId: null, minimumContextTokens: 1,
      entries: [{ id: executionId, turnId: frontier.turnId, parentId: sourceBrainId, status: "queued", backend: "cpu", publishedText: presentation.publishedText }]
    } };
  const resume = vi.fn(async (): Promise<never> => { throw new Error("A review must never start a reply."); });
  const inheritedPresentation = vi.fn(async () => presentation);
  const gateway = new MobileGateway({ root: f.temporary, list: async () => [{ id: brainId, name: brain.name, updatedAt: time,
    preset: "whole-brain", runtime: "adaptive-core", concepts: 0, synapses: 0, activeMode: true, generation: 0 }], get: async () => brain }, {
    instanceStatus: async () => lifecycle, instanceResumePresentation: async () => null,
    instanceInheritedResumePresentation: inheritedPresentation, ingestPaths: async () => [], loadInstance: resume, unloadInstance: resume
  }, Object.assign(new EventEmitter(), { sendMobileTurn: resume, cancel: () => 0 }), () => false, undefined, resume,
  undefined, undefined, undefined, {
    prepare: f.files.prepare.bind(f.files), approve: pairedInheritedTaskFileApproval(f.files, () => {}),
    consent: async (review, _label, signal) => await consent(review, signal) ? () => {} : undefined
  });
  const pairing = await gateway.startPairing({ allowLan: false });
  const base = `http://127.0.0.1:${pairing.port}`;
  const paired = await fetch(`${base}/v1/pair`, { method: "POST", headers: { "content-type": "application/json", connection: "close" },
    body: JSON.stringify({ code: pairing.code, deviceName: "Paired review fixture" }) });
  const { token } = await paired.json() as { token: string };
  const headers = { authorization: `Bearer ${token}`, connection: "close", "content-type": "application/json" };
  const path = `${base}/v1/brains/${brainId}/resume`;
  const post = (url: string, body: unknown) => fetch(url, { method: "POST", headers, body: JSON.stringify(body) });
  const confirm = (route: string, page: PairedResumePage, extra: Record<string, unknown> = {}) => post(`${path}/${route}`,
    { reviewId: page.id, pageSha256: page.pageSha256, confirmed: true, ...extra });
  return { gateway, lifecycle, presentation, inheritedPresentation, resume, inspect: () => fetch(path, { headers }),
    controls: () => fetch(path.replace(/resume$/, "lifecycle"), { headers }),
    reconnect: (page: PairedResumePage, extra: Record<string, unknown> = {}) => confirm("connection-review", page, extra),
    continue: () => post(path, { turnId: frontier.turnId, checkpointId: frontier.checkpointId, executionId }),
    reviewTurn: (page: PairedResumePage, extra: Record<string, unknown> = {}) => confirm("review", page, extra),
    request: (page: PairedResumePage, extra: Record<string, unknown> = {}) => confirm("file-review", page, extra) };
}

it("discloses one exact paired reconnect and never replays a saved action or starts the reply", async () => {
  const f = await fixture();
  await f.approve();
  const client = await pairedResume(f, async () => false);
  const record = { id: "mcp:connection:saved-app", kind: "remote-session" as const,
    label: "private registered label /local/path", reason: "https://private.invalid/acct", permissionRequired: true };
  const exact = { revision: "a".repeat(64), label: "Saved app", endpoint: "https://private.invalid/local-path" };
  const approve = vi.fn(async () => { throw new Error("Paired reconnects use the exact disclosed page."); });
  const reconnect = vi.fn(async (_id: string, _server: string, _revision: string, guard: { assertCurrent(): Promise<void> }) => {
    await guard.assertCurrent();
    client.lifecycle.reconnect = [];
    return true;
  });
  client.presentation.companionResuspensionSha256 = "b".repeat(64);
  client.lifecycle.inheritedExecutions!.entries[0]!.status = "suspended";
  client.lifecycle.reconnect = [record];
  client.gateway.attachCompanionSavedConnectionReview?.({ inspect: async () => exact, consent: approve, reconnect });
  try {
    const response = await client.inspect();
    expect(response.status).toBe(200);
    const preview = await response.json() as { reconnectReview: PairedResumePage };
    expect(preview).toEqual({ schemaVersion: 1, resume: null, reconnectReview: {
      id: expect.any(String), disclosure: expect.any(String), page: 1, pageCount: 1, pageSha256: expect.stringMatching(/^[a-f0-9]{64}$/),
      route: "connection-review"
    } });
    expect(JSON.parse(preview.reconnectReview.disclosure)).toMatchObject({ serverId: "saved-app", source: exact });
    expect(reconnect).not.toHaveBeenCalled();
    const lifecycle = await (await client.controls()).text();
    expect(lifecycle).not.toContain("private.invalid");
    expect(lifecycle).not.toContain("/local/path");
    expect((await client.continue()).status).toBe(409);
    expect((await client.reconnect(preview.reconnectReview, { serverId: "injected" })).status).toBe(400);
    expect((await client.reconnect(preview.reconnectReview, { pageSha256: "0".repeat(64) })).status).toBe(409);
    const original = client.presentation.companionResuspensionSha256;
    client.presentation.companionResuspensionSha256 = "c".repeat(64);
    expect((await client.reconnect(preview.reconnectReview)).status).toBe(409);
    expect(reconnect).not.toHaveBeenCalled();
    client.presentation.companionResuspensionSha256 = original;
    client.lifecycle.reconnect = [{ ...record, id: "mcp:subscription:saved-app:unavailable" }];
    const subscription = await (await client.inspect()).json();
    expect(subscription).toMatchObject({ resume: null, turnReview: { disclosure: expect.stringContaining("mcp:subscription:") } });
    expect((await client.continue()).status).toBe(409);
    client.lifecycle.reconnect = [record];
    const currentPreview = await (await client.inspect()).json() as typeof preview;
    expect(await (await client.reconnect(currentPreview.reconnectReview)).json()).toEqual({ schemaVersion: 1, status: "reconnected" });
    expect(reconnect).toHaveBeenCalledWith(f.brainId, "saved-app", exact.revision, expect.any(Object));
    expect(approve).not.toHaveBeenCalled();
    expect(reconnect).toHaveBeenCalledTimes(1);
    expect((await client.reconnect(currentPreview.reconnectReview)).status).toBe(409);
    expect(client.resume).not.toHaveBeenCalled();
    const { turnReview } = await (await client.inspect()).json() as { turnReview: PairedResumePage };
    expect(JSON.parse(turnReview.disclosure)).toMatchObject({ input: "saved private input", publishedText: "Saved prefix." });
    expect(await (await client.reviewTurn(turnReview)).json()).toEqual({ schemaVersion: 1, status: "approved" });
    expect(await (await client.inspect()).json()).toMatchObject({ resume: { turnId: f.context.frontier.turnId } });
  } finally { await client.gateway.stop(); }
});

describe("paired inherited task file review", () => {
  it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("asks before requesting Studio reviews and leaves Resume as a separate browser action", async () => {
    const f = await fixture();
    const studio = vi.fn(async () => true);
    const client = await pairedResume(f, studio);
    const pairing = await client.gateway.startPairing({ allowLan: false });
    const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME });
    try {
      const page = await browser.newPage();
      await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
      await page.getByLabel("One-time code").fill(pairing.code);
      await page.getByRole("button", { name: "Pair", exact: true }).click();
      const status = page.getByRole("status");
      await browserExpect(status).toHaveText("Connected to Studio.");
      const resume = page.getByRole("button", { name: "Resume saved reply", exact: true });
      let confirm = false;
      page.on("dialog", async dialog => { if (confirm) await dialog.accept(); else await dialog.dismiss(); });
      await resume.click();
      await browserExpect(status).toHaveText("The saved reply is still paused.", { timeout: 2000 });
      expect(studio).not.toHaveBeenCalled();

      confirm = true;
      await resume.click();
      await browserExpect(status).toHaveText("Studio approved the retained files. Choose Resume saved reply to continue.", { timeout: 2000 });
      expect(studio).toHaveBeenCalledTimes(1);
      client.lifecycle.inheritedExecutions!.entries[0]!.status = "suspended";
      client.presentation.companionResuspensionSha256 = "b".repeat(64);
      client.lifecycle.reconnect = [{ id: "mcp:connection:fixture", kind: "remote-session", permissionRequired: true,
        label: "Private fixture app", reason: "https://example.invalid/setup" }];
      client.gateway.attachCompanionSavedConnectionReview({ inspect: async () => ({ revision: "c".repeat(64), label: "Private fixture app",
        endpoint: "https://example.invalid/setup" }), consent: async () => () => {}, reconnect: async (_id, _server, _revision, guard) => {
        await guard.assertCurrent(); client.lifecycle.reconnect = []; return true;
      } });
      await resume.click();
      await browserExpect(status).toHaveText("Studio restored the app connection. Choose Resume saved reply to check the checkpoint again.", { timeout: 2000 });
      expect(client.resume).not.toHaveBeenCalled();
    } finally { await browser.close(); await client.gateway.stop(); }
  }, 10_000);

  it("discloses the exact retained manifest, then requires separate paired turn review before resume", async () => {
    const f = await fixture(false, "off", false, true);
    const studio = vi.fn(async () => { throw new Error("Paired retained files use exact manifest pages."); });
    const client = await pairedResume(f, studio);
    try {
      const reviewResponse = await client.inspect();
      expect(reviewResponse.status).toBe(200);
      const summary = await reviewResponse.json() as { fileReview: PairedResumePage & { fileCount: number } };
      expect(summary).toEqual({ schemaVersion: 1, resume: null, fileReview: { id: expect.any(String), fileCount: 1,
        disclosure: expect.any(String), page: 1, pageCount: 1, pageSha256: expect.stringMatching(/^[a-f0-9]{64}$/) } });
      expect(JSON.parse(summary.fileReview.disclosure)).toMatchObject({ executionId: f.context.executionId,
        files: [{ displayName: "task.png", contentSha256: f.file.contentSha256 }] });
      expect(summary.fileReview.disclosure).not.toContain("/private/original");
      expect((await client.continue()).status).toBe(409);
      expect((await client.request(summary.fileReview, { choice: "approve" })).status).toBe(409);
      expect((await client.request(summary.fileReview, { confirmed: false })).status).toBe(409);
      expect((await client.request(summary.fileReview, { pageSha256: "0".repeat(64) })).status).toBe(409);
      expect((await f.files.prepare(f.context))?.state).toBe("review-required");
      expect(await (await client.request(summary.fileReview)).json()).toEqual({ schemaVersion: 1, status: "approved" });
      expect((await client.request(summary.fileReview)).status).toBe(409);
      const { turnReview } = await (await client.inspect()).json() as { turnReview: PairedResumePage };
      expect(JSON.parse(turnReview.disclosure)).toMatchObject({ input: "saved private input", publishedText: "Saved prefix." });
      expect((await client.continue()).status).toBe(409);
      expect(await (await client.reviewTurn(turnReview)).json()).toEqual({ schemaVersion: 1, status: "approved" });
      expect(await (await client.inspect()).json()).toEqual({ schemaVersion: 1, resume: {
        executionId: f.context.executionId, turnId: f.context.frontier.turnId, checkpointId: f.context.frontier.checkpointId
      } });
      expect(client.resume).not.toHaveBeenCalled();
      expect(studio).not.toHaveBeenCalled();
    } finally { await client.gateway.stop(); }
  });

  it("rejects a changed queue head after disclosure without replaying prior effects", async () => {
    const f = await fixture();
    const client = await pairedResume(f, async () => { throw new Error("No desktop callback in paired review."); });
    try {
      client.presentation.priorActions = [{ kind: "tool", source: "brain", toolId: "fixture.private",
        action: "previous", arguments: { label: "secret tool detail" } }];
      const disclosed = await client.inspect();
      expect(disclosed.status).toBe(200);
      const { fileReview } = await disclosed.json() as { fileReview: PairedResumePage };
      expect(fileReview.disclosure).not.toContain("secret tool detail");
      client.lifecycle.inheritedExecutions!.activeExecutionId = f.context.executionId;
      expect((await client.request(fileReview)).status).toBe(409);
      expect((await f.files.prepare(f.context))?.state).toBe("review-required");
      expect(client.resume).not.toHaveBeenCalled();
    } finally { await client.gateway.stop(); }
  });

  it.each(["queue head", "saved input", "resuspension proof"] as const)("cannot publish file adoption if the %s changes during final file verification", async change => {
    const f = await fixture();
    const client = await pairedResume(f, async () => { throw new Error("No desktop callback in paired review."); });
    try {
      const { fileReview } = await (await client.inspect()).json() as { fileReview: PairedResumePage };
      const original = f.nativeContext.getMockImplementation()!;
      let verificationReads = 0;
      f.nativeContext.mockImplementation(async () => {
        if (++verificationReads === 2) {
          if (change === "queue head") client.lifecycle.inheritedExecutions!.activeExecutionId = f.context.executionId;
          else if (change === "saved input") client.presentation.input = "a newer saved private input";
          else client.presentation.companionResuspensionSha256 = "d".repeat(64);
        }
        return original();
      });
      expect((await client.request(fileReview)).status).toBe(409);
      expect(verificationReads).toBe(2);
      expect((await f.files.prepare(f.context))?.state).toBe("review-required");
      expect(client.resume).not.toHaveBeenCalled();
    } finally { await client.gateway.stop(); }
  });

  it("cannot publish adoption after the pairing is revoked during final file verification", async () => {
    const f = await fixture();
    const client = await pairedResume(f, async () => { throw new Error("No desktop callback in paired review."); });
    try {
      const { fileReview } = await (await client.inspect()).json() as { fileReview: PairedResumePage };
      const paired = (await client.gateway.status()).devices[0]!;
      const original = f.nativeContext.getMockImplementation()!;
      let verificationReads = 0;
      f.nativeContext.mockImplementation(async () => {
        if (++verificationReads === 2) await client.gateway.revoke(paired.id);
        return original();
      });
      expect((await client.request(fileReview)).status).toBe(409);
      expect(verificationReads).toBe(2);
      expect((await f.files.prepare(f.context))?.state).toBe("review-required");
      expect(client.resume).not.toHaveBeenCalled();
    } finally { await client.gateway.stop(); }
  });

  it("cannot publish adoption if the queue changes while the final saved presentation is awaited", async () => {
    const f = await fixture();
    const client = await pairedResume(f, async () => { throw new Error("No desktop callback in paired review."); });
    try {
      const { fileReview } = await (await client.inspect()).json() as { fileReview: PairedResumePage };
      let presentationReads = 0;
      client.inheritedPresentation.mockImplementation(async () => {
        const presentation = structuredClone(client.presentation);
        if (++presentationReads === 2) {
          await Promise.resolve();
          client.lifecycle.inheritedExecutions = { ...client.lifecycle.inheritedExecutions!, activeExecutionId: f.context.executionId };
        }
        return presentation;
      });
      expect((await client.request(fileReview)).status).toBe(409);
      expect(presentationReads).toBe(2);
      expect((await f.files.prepare(f.context))?.state).toBe("review-required");
      expect(client.resume).not.toHaveBeenCalled();
    } finally { await client.gateway.stop(); }
  });
});

describe("reviewed inherited task file adoption and retired custody reads", () => {
  it("the production paired adapter fails closed without both review guards and checks pairing last", async () => {
    const f = await fixture(), review = (await f.files.prepare(f.context))!;
    const request = { brainId: f.brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 };
    const approve = pairedInheritedTaskFileApproval(f.files, () => {});
    expect(() => approve(request)).toThrow(/paired retained-file review authority/);
    expect(() => approve(request, () => {})).toThrow(/paired retained-file review authority/);
    let paired = true, verified = false;
    await expect(approve(request, () => { if (!paired) throw new Error("Pairing ended at publication"); }, async () => {
      verified = true;
      await Promise.resolve();
      paired = false;
    })).rejects.toThrow(/Pairing ended at publication/);
    expect(verified).toBe(true);
    expect(new InheritedTaskFileReviewStore(TaskAttachmentStore.databasePath(f.root), f.brainId).approved(review)).toBeUndefined();
  });

  it("rejects a source replacement during the final asynchronous paired queue check without publishing an adoption", async () => {
    const f = await fixture(), review = (await f.files.prepare(f.context))!;
    const request = { brainId: f.brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 };
    const approve = pairedInheritedTaskFileApproval(f.files, () => {});
    await expect(approve(request, () => {}, async () => {
      await writeFile(join(f.parent, "portable-learning-workspace", "blobs", `${f.file.contentSha256}.data`), Buffer.alloc(f.file.bytes, 120));
    })).rejects.toThrow(/source closure changed/);
    expect(new InheritedTaskFileReviewStore(TaskAttachmentStore.databasePath(f.root), f.brainId).approved(review)).toBeUndefined();
  });

  it("inspects only explicitly approved inherited media under Off without retagging its retired custody", async () => {
    const f = await fixture(false, "off", false, true);
    const repository = { get: async () => ({ id: f.brainId }), brainDirectory: () => f.root } as unknown as BrainRepository;
    const facade = new TaskContinuationAttachments(repository, new TaskAttachmentService(repository), f.options.rootEpoch);
    facade.setInheritedTaskFiles(f.files);
    const service = { repository, listToolPermissions: f.options.permissions, authorizeInlineImagination: vi.fn(async () => undefined),
      queueCompletedToolExecution: vi.fn(async () => undefined) } as unknown as BrainService;
    const tools = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() });
    vi.spyOn(tools as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    tools.setTaskAttachmentService(facade);
    const invocation = { brainId: f.brainId, toolId: "task.attachments", action: "inspect", arguments: { attachmentId: f.alias(f.file.id) } };
    const context = { actionEventId: "media-action", chatTurnId: "root-task" };
    await expect(tools.execute(invocation, undefined, "before-review", undefined, context)).resolves.toMatchObject({ state: "failed" });
    const { review } = await f.approve();
    const result = await tools.execute(invocation, undefined, "approved-media", undefined, context);
    expect(result, result.error).toMatchObject({ state: "complete", output: { turnId: "root-task", actionEventId: "media-action",
      attachment: { brainId: f.brainId, turnId: "source-task", attachmentId: f.alias(f.file.id), kind: "image" },
      inheritedTask: { executionId: f.context.executionId, reviewSha256: review.reviewSha256, custody: "retired",
        originalBinding: { brainId: f.sourceBrainId, turnId: "source-task", attachmentId: f.file.id } },
      observation: { state: "pending-native-perception", parametersChanged: false, rawSourceTextInjected: false } } });
    const database = new DatabaseSync(TaskAttachmentStore.databasePath(f.root), { readOnly: true });
    try { expect(database.prepare("SELECT state,turn_id FROM attachments WHERE id=?").get(f.alias(f.file.id)))
      .toEqual(expect.objectContaining({ state: "retired", turn_id: null })); } finally { database.close(); }
    f.files.finish(f.brainId, "root-task");
    await expect(tools.execute(invocation, undefined, "after-finish", undefined, context)).resolves.toMatchObject({ state: "failed" });
  });

  it("reads only approved imported folder members through continuation and Off-policy fences", async () => {
    const f = await fixture(false, "off", true);
    const repository = { get: async () => ({ id: f.brainId }), brainDirectory: () => f.root } as unknown as BrainRepository;
    const facade = new TaskContinuationAttachments(repository, new TaskAttachmentService(repository), f.options.rootEpoch);
    facade.setInheritedTaskFiles(f.files);
    const service = { repository, listToolPermissions: f.options.permissions,
      authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined) } as unknown as BrainService;
    const tools = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() });
    vi.spyOn(tools as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    tools.setTaskAttachmentService(facade);
    const invocation = { brainId: f.brainId, toolId: "task.attachments", action: "read",
      arguments: { attachmentId: f.alias(f.file.id), entryPath: "nested/note.txt" } };
    const context = { actionEventId: "saved-folder-read", chatTurnId: "root-task" };
    try {
      expect((await tools.execute(invocation, undefined, "folder-before-review", undefined, context)).state).toBe("failed");
      const { review } = await f.approve();
      expect(review.permission.level).toBe("off");
      await rm(join(f.temporary, "task-input-folder"), { recursive: true });
      expect(await tools.execute(invocation, undefined, "folder-after-review", undefined, context))
        .toMatchObject({ state: "complete", output: { content: "original task folder bytes",
          folder: { cursorUnit: "bytes", entryPath: "nested/note.txt" }, inheritedTask: { custody: "retired" } } });
      expect((await tools.execute({ ...invocation, arguments: { ...invocation.arguments, entryPath: "../outside" } },
        undefined, "folder-escape", undefined, context)).state).toBe("failed");
      expect((await tools.execute({ ...invocation, toolId: "system.files", arguments: { path: "/private/unselected" } },
        undefined, "folder-no-host-grant", undefined, context)).state).toBe("failed");
      await f.files.revoke({ brainId: f.brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 });
      expect((await tools.execute(invocation, undefined, "folder-revoked", undefined, context)).state).toBe("failed");
      expect(await validateTaskAttachmentWorkspace(f.root, f.brainId)).toBe(true);
    } finally { tools.cancel(f.brainId); }
  });

  it("dispatches Off-only saved-file exceptions through real ToolExecutor fences, not an argument token", async () => {
    const f = await fixture(false, "off"), execute = vi.fn(async (brainId, turnId, action, args, signal) => {
      if (action !== "read") throw new Error("Fixture supports the actual saved read only");
      return f.files.read(brainId, turnId, args.attachmentId, 0, 64, signal);
    });
    const service = { repository: { brainDirectory: () => f.root }, listToolPermissions: f.options.permissions,
      authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined) } as unknown as BrainService;
    const tools = new ToolExecutor(service, {} as RuntimeJobManager, undefined, { execute: vi.fn() });
    vi.spyOn(tools as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    tools.setTaskAttachmentService({ execute, reviewedAccess: (...args) => f.files.reviewedAccess(...args) });
    const invocation = { brainId: f.brainId, toolId: "task.attachments", action: "read", arguments: { attachmentId: f.alias(f.file.id) } };
    const context = { actionEventId: "saved-file-read", chatTurnId: "root-task" };
    try {
      expect((await tools.execute(invocation, undefined, "before-review", undefined, context)).state).toBe("failed");
      const { review } = await f.approve();
      const result = await tools.execute(invocation, undefined, "after-review", undefined, context);
      expect(result.error).toBeUndefined();
      expect(result).toMatchObject({ state: "complete", output: { content: "original task bytes" } });
      expect(execute).toHaveBeenCalledTimes(1);
      expect((await tools.execute({ ...invocation, arguments: { ...invocation.arguments, chatTurnId: "root-task", reviewSha256: review.reviewSha256 } },
        undefined, "forged-arguments")).state).toBe("failed");
      expect((await tools.execute({ ...invocation, toolId: "system.files", action: "read", arguments: { path: "/private/original/task.txt" } },
        undefined, "host-path", undefined, context)).state).toBe("failed");
      await f.files.revoke({ brainId: f.brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 });
      expect((await tools.execute(invocation, undefined, "after-revoke", undefined, context)).state).toBe("failed");
      expect(execute).toHaveBeenCalledTimes(1);
    } finally { tools.cancel(f.brainId); }
  });
  it("permits only explicitly reviewed saved copies while Off without opening original paths or other history", async () => {
    const f = await fixture(false, "off");
    expect(await f.files.reviewedAccess(f.brainId, "root-task", "read", { attachmentId: f.alias(f.file.id) })).toBeUndefined();
    const { review, receipt } = await f.approve();
    expect(review.permission.level).toBe("off"); expect(receipt.permissionsChanged).toBe(false);
    const access = await f.files.reviewedAccess(f.brainId, "root-task", "read", { attachmentId: f.alias(f.file.id) });
    expect(access?.revision).toMatch(/^[a-f0-9]{64}$/);
    await expect(f.files.read(f.brainId, "root-task", f.alias(f.file.id))).resolves.toMatchObject({ content: "original task bytes" });
    expect(await f.files.reviewedAccess(f.brainId, "root-task", "read", { attachmentId: f.alias(f.history.id) })).toBeUndefined();
    expect(await f.files.reviewedAccess(f.brainId, "root-task", "write", { path: "/private/original/task.txt" })).toBeUndefined();
    expect(await f.files.reviewedAccess(f.brainId, "different-task", "read", { attachmentId: f.alias(f.file.id) })).toBeUndefined();
    f.changePermission();
    await expect(f.files.reviewedAccess(f.brainId, "root-task", "read", { attachmentId: f.alias(f.file.id) })).rejects.toThrow(/current file permission/);
  });
  it("prepares without granting or writing review rows, disclosing only the real original task and no private path", async () => {
    const f = await fixture(), review = await f.files.prepare({ brainId: f.brainId, executionId: f.context.executionId });
    expect(review?.state).toBe("review-required"); expect(review?.files.map(file => file.attachmentId)).toEqual([f.alias(f.file.id)]);
    expect(JSON.stringify(review)).not.toContain("/private/original"); expect(review?.sourceAttentionEpoch).toBe(3); expect(review?.rootAttentionEpoch).toBe(0);
    const database = new DatabaseSync(TaskAttachmentStore.databasePath(f.root), { readOnly: true });
    try { expect(hasInheritedTaskFileReviews(database)).toBe(false); expect(database.prepare("SELECT COUNT(*) AS n FROM attachments WHERE state='bound'").get()?.n).toBe(0); } finally { database.close(); }
    await expect(f.files.enter(f.context)).rejects.toMatchObject({ code: "INHERITED_TASK_FILE_ADOPTION_REQUIRED" });
    await expect(f.files.read(f.brainId, "root-task", f.alias(f.file.id))).rejects.toThrow(/not disclosed and adopted/);
  });

  it("explicit approval reads exact retired bytes while original bindings/rows stay unchanged and no inline native RPC occurs", async () => {
    const f = await fixture(), before = await readFile(TaskAttachmentStore.databasePath(f.source));
    const { review } = await f.approve(), nativeCalls = f.nativeContext.mock.calls.length;
    const result = await f.files.read(f.brainId, "root-task", f.alias(f.file.id), 0, 10);
    expect(result).toMatchObject({ content: "original t", encoding: "utf8", attachment: { id: f.alias(f.file.id), state: "retired", ingestionStarted: false, parametersChanged: false },
      inheritedTask: { originalBinding: { brainId: f.sourceBrainId, turnId: "source-task", attachmentId: f.file.id }, custody: "retired", reviewSha256: review.reviewSha256 } });
    expect(result.attachment).not.toHaveProperty("turnId"); expect(f.nativeContext.mock.calls.length).toBe(nativeCalls);
    expect(await readFile(TaskAttachmentStore.databasePath(f.source))).toEqual(before);
    const db = new DatabaseSync(TaskAttachmentStore.databasePath(f.root), { readOnly: true });
    try { expect(db.prepare("SELECT state,turn_id FROM attachments WHERE id=?").get(f.alias(f.file.id))).toEqual({ state: "retired", turn_id: null }); } finally { db.close(); }
    await expect(f.files.read(f.brainId, "root-task", f.alias(f.history.id))).rejects.toThrow(/not disclosed/);
    await expect(f.files.read(f.brainId, "root-task", f.alias(f.unsent.id))).rejects.toThrow(/not disclosed/);
    expect(await validateTaskAttachmentWorkspace(f.root, f.brainId)).toBe(true);
  });

  it("combines only the source task's own and authentically inherited warm files from the closed original registry", async () => {
    const f = await fixture(true), { review } = await f.approve();
    expect(review.files.map(file => file.attachmentId).sort()).toEqual([f.alias(f.file.id), f.alias(f.earlier!.id)].sort());
    await expect(f.files.read(f.brainId, "root-task", f.alias(f.earlier!.id))).resolves.toMatchObject({ content: "original earlier bytes",
      inheritedTask: { originalBinding: { turnId: "earlier-task" } } });
    expect((await f.files.references(f.brainId, "root-task"))[0]).toMatchObject({ format: "omni-inherited-task-file-reference", custody: "retired" });
  });

  it("rejects changed native checkpoint, current policy revision, and review hash before adoption", async () => {
    const f = await fixture(), review = (await f.files.prepare({ brainId: f.brainId, executionId: f.context.executionId }))!;
    await expect(f.files.approve({ brainId: f.brainId, reviewId: review.reviewId, reviewSha256: "0".repeat(64) })).rejects.toThrow(/unavailable or changed/);
    f.context.frontier.checkpointId = "d".repeat(32);
    await expect(f.files.approve({ brainId: f.brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 })).rejects.toThrow(/changed while review/);
    f.context.frontier.checkpointId = "c".repeat(32); f.changePermission();
    await expect(f.files.approve({ brainId: f.brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 })).rejects.toThrow(/changed while review/);
  });

  it("recovers an exact lost approval ACK without duplicate receipts or restoring a changed grant", async () => {
    const f = await fixture(), review = (await f.files.prepare({ brainId: f.brainId, executionId: f.context.executionId }))!;
    const request = { brainId: f.brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 };
    const first = await f.files.approve(request); expect(await f.files.approve(request)).toEqual(first);
    expect((await f.files.prepare({ brainId: f.brainId, executionId: f.context.executionId }))?.state).toBe("approved");
    const db = new DatabaseSync(TaskAttachmentStore.databasePath(f.root), { readOnly: true });
    try { expect(db.prepare("SELECT COUNT(*) AS n FROM inherited_task_file_reviews").get()?.n).toBe(1); } finally { db.close(); }
    f.changePermission(); await expect(f.files.approve(request)).rejects.toThrow(/changed while review/);
  });

  it("withholds bytes after approval revocation during an awaited exact-FD operation", async () => {
    const f = await fixture(), { review } = await f.approve(), real = f.verifier.withVerifiedFile.bind(f.verifier);
    vi.spyOn(f.verifier, "withVerifiedFile").mockImplementationOnce(async (...args) => {
      const result = await real(...args); await f.files.revoke({ brainId: f.brainId, reviewId: review.reviewId, reviewSha256: review.reviewSha256 }); return result;
    });
    await expect(f.files.read(f.brainId, "root-task", f.alias(f.file.id))).rejects.toThrow(/lease has ended/);
  });

  it("rejects stopped/unloaded task ownership, Fresh, and changed current permission without native writer re-entry", async () => {
    const f = await fixture(); await f.approve(); const calls = f.nativeContext.mock.calls.length;
    f.setActive(false); await expect(f.files.read(f.brainId, "root-task", f.alias(f.file.id))).rejects.toThrow(/actual current inherited/);
    f.setActive(true); f.setEpoch(1); await expect(f.files.read(f.brainId, "root-task", f.alias(f.file.id))).rejects.toThrow(/Fresh attention/);
    f.setEpoch(0); f.changePermission(); await expect(f.files.read(f.brainId, "root-task", f.alias(f.file.id))).rejects.toThrow(/current file permission/);
    expect(f.nativeContext.mock.calls.length).toBe(calls);
  });

  it("rejects a changed immutable original blob instead of silently trusting matching manifest metadata", async () => {
    const f = await fixture(), path = join(f.parent, "portable-learning-workspace", "blobs", `${f.file.contentSha256}.data`);
    await writeFile(path, Buffer.from("x".repeat(f.file.bytes)));
    await expect(f.files.prepare({ brainId: f.brainId, executionId: f.context.executionId })).rejects.toThrow(/integrity validation/);
  });

  it("preserves original accepted source turn and audio/text SHA during safe retired-handle projection", async () => {
    const f = await fixture(); await f.approve(); const handles = (await f.files.handles(f.brainId, "root-task"))!;
    const message = { id: "saved-original-human", role: "human" as const, turnId: "source-task", content: "source-task", createdAt: time,
      inputReceipt: { committed: true as const, turnId: "source-task", inputSha256: f.context.inputSha256, humanMessageId: "saved-original-human", afterimageId: "afterimage",
        createdAt: time, attentionEpoch: 3 } };
    const projected = f.files.projectMessage(message, handles)!;
    expect(projected.turnId).toBe("source-task"); expect(projected.inputReceipt?.inputSha256).toBe(message.inputReceipt.inputSha256);
    expect(projected.taskAttachmentIds).toEqual([f.alias(f.file.id)]); expect(handles[0]!.state).toBe("retired");
    expect(() => f.files.projectMessage({ ...message, turnId: "unrelated" }, handles)).toThrow(/original accepted input/);
  });

  it("copies/recovery retain approval audit as dormant without granting files or changing original review bytes", async () => {
    const f = await fixture(), { review, receipt } = await f.approve();
    const archive = await snapshotLearningWorkspace(f.root, join(f.temporary, "review-archive"), f.brainId), copyRoot = join(f.temporary, "review-copy"); await mkdir(copyRoot);
    await adoptLearningWorkspace(archive!, copyRoot, "copied-owner");
    const copied = new DatabaseSync(TaskAttachmentStore.databasePath(copyRoot), { readOnly: true });
    try { const row = copied.prepare("SELECT state,body_json,receipt_json FROM inherited_task_file_reviews").get()!;
      expect(row.state).toBe("dormant"); expect(JSON.parse(String(row.body_json)).reviewId).toBe(review.reviewId);
      expect(JSON.parse(String(row.receipt_json))).toEqual(receipt); } finally { copied.close(); }
    expect(await validateTaskAttachmentWorkspace(copyRoot, "copied-owner")).toBe(true);
    await rekeyTaskAttachmentWorkspace(f.root, f.brainId, f.brainId);
    await expect(f.files.read(f.brainId, "root-task", f.alias(f.file.id))).rejects.toThrow(/revoked or replaced/);
    expect(new InheritedTaskFileReviewStore(TaskAttachmentStore.databasePath(f.root), f.brainId).approved(review)).toBeUndefined();
  });

  it("preserves exact task files through nested merge source closures without widening to direct-parent history", async () => {
    const f = await fixture(); const { receipt } = await f.approve();
    const outer = join(f.temporary, "outer"), stage = join(f.temporary, "outer-stage"), outerBrainId = "outer-owner";
    await Promise.all([mkdir(join(outer, "engine"), { recursive: true }), mkdir(stage)]);
    const archive = await snapshotLearningWorkspace(f.root, join(f.temporary, "inner-archive"), f.brainId);
    await adoptLearningWorkspace(archive!, stage, outerBrainId);
    await mergeTaskAttachmentWorkspace(stage, outer, outerBrainId, f.brainId);
    const parent = join(outer, "merge", "parents", f.brainId); await mkdir(join(outer, "merge", "parents"), { recursive: true });
    await cp(f.root, parent, { recursive: true }); await cp(archive!.root, join(parent, "portable-learning-workspace"), { recursive: true });
    const metadata = await readFile(join(parent, "engine", "brain.json")), inventory = await readFile(join(parent, "portable-learning-workspace", "inventory.sqlite3"));
    const generationSha256 = sha("outer synthetic generation"), descriptorSha256 = sha("outer synthetic descriptor");
    await writeFile(join(outer, "merge", "parents.jsonl"), [
      { format: "omni-full-merge-parent-index", formatVersion: 1, parents: [{ brainId: f.brainId, generationSha256 }] },
      { parentId: f.brainId, path: "engine/brain.json", sha256: sha(metadata), bytes: metadata.length },
      { parentId: f.brainId, path: "portable-learning-workspace/inventory.sqlite3", sha256: sha(inventory), bytes: inventory.length }
    ].map(row => JSON.stringify(row)).join("\n") + "\n");
    await writeFile(join(outer, "engine", "brain.json"), JSON.stringify({ brain_id: outerBrainId, connected_regions: { sha256: descriptorSha256,
      regions: [{ regionId: "outer-region", parentId: f.brainId, enginePath: `merge/parents/${f.brainId}/engine`, metadataSha256: sha(metadata), generationSha256 }] } }));
    const context = { ...structuredClone(f.context), brainId: outerBrainId, descriptorSha256, regionPath: ["outer-region", ...f.context.regionPath],
      frontier: { ...f.context.frontier, turnId: "outer-task" } };
    const closure = await inheritedTaskFileClosure(outer, context);
    expect(closure.files.map(file => file.disclosure.attachmentId)).toEqual([inheritedTaskFileHash({ parentBrainId: f.brainId, attachmentId: f.alias(f.file.id) })]);
    expect(closure.files[0]!.disclosure.originalBinding).toMatchObject({ brainId: f.sourceBrainId, turnId: "source-task", attachmentId: f.file.id });
    const db = new DatabaseSync(TaskAttachmentStore.databasePath(outer), { readOnly: true });
    try { const row = db.prepare("SELECT state,receipt_json FROM inherited_task_file_reviews").get()!;
      expect(row.state).toBe("dormant"); expect(JSON.parse(String(row.receipt_json))).toEqual(receipt); } finally { db.close(); }
    expect(await validateTaskAttachmentWorkspace(outer, outerBrainId)).toBe(true);
  });

  it("returns safe historical UI handles without exposing file bytes or granting a task lease", async () => {
    const f = await fixture(); const handles = await f.files.historicalFileHandlesForUser(f.brainId, [f.alias(f.file.id)]);
    expect(handles).toEqual([expect.objectContaining({ id: f.alias(f.file.id), state: "retired", ingestionStarted: false, parametersChanged: false })]);
    expect(JSON.stringify(handles)).not.toMatch(/source_json|relativePath|\/private\/original|original task bytes/);
    await expect(f.files.read(f.brainId, "root-task", handles[0]!.id)).rejects.toThrow(/not disclosed and adopted/);
    await expect(f.files.historicalFileHandlesForUser(f.brainId, [handles[0]!.id, handles[0]!.id])).rejects.toThrow(/Invalid historical/);
  });

  it("the production main owner hook refuses foreign, stopped, detached and unloaded execution tuples without a worker RPC", async () => {
    const f = await fixture(), main = Object.create(BrainService.prototype) as BrainService;
    const owner = { inheritedExecutionId: f.context.executionId, inputSha256: f.context.inputSha256, inputSignal: new AbortController().signal };
    const tuples = new Map([[chatTurnKey(f.brainId, "root-task"), owner]]);
    Object.defineProperty(main, "liveChatTurns", { value: tuples });
    const loaded = vi.fn(); Object.defineProperty(main, "requireInstanceLoaded", { value: loaded });
    expect(() => main.assertActiveInheritedTaskFileContext(f.context)).not.toThrow();
    expect(loaded).toHaveBeenCalledWith(f.brainId, "root-task");
    expect(() => main.assertActiveInheritedTaskFileContext({ ...f.context, executionId: sha("foreign source") })).toThrow(/current actual inherited/);
    const cancelled = new AbortController(); cancelled.abort(); owner.inputSignal = cancelled.signal;
    expect(() => main.assertActiveInheritedTaskFileContext(f.context)).toThrow(/current actual inherited/);
    owner.inputSignal = new AbortController().signal; tuples.delete(chatTurnKey(f.brainId, "root-task"));
    expect(() => main.assertActiveInheritedTaskFileContext(f.context)).toThrow(/current actual inherited/);
    tuples.set(chatTurnKey(f.brainId, "root-task"), { ...owner, detached: new Error("replacement") } as typeof owner);
    expect(() => main.assertActiveInheritedTaskFileContext(f.context)).toThrow(/current actual inherited/);
    loaded.mockImplementation(() => { throw new Error("Runtime unloaded"); });
    expect(() => main.assertActiveInheritedTaskFileContext(f.context)).toThrow(/unloaded/);
  });
});
