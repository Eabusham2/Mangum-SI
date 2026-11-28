/** Real tiny immutable files/SQLite, synthetic permissions only. No brain, decoder or learning runs. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Ajv from "ajv";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrainRepository } from "../src/main/brainRepository";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { reaffirmTaskMediaSelection, TaskAttachmentService } from "../src/main/taskAttachmentService";
import { TaskContinuationAttachments } from "../src/main/taskContinuationAttachments";
import { ToolExecutor } from "../src/main/toolExecutor";
import { declaredFileCapabilityPack } from "../src/main/fileCapabilityPack";
import { scopeTaskAttachmentSchema } from "../src/main/taskAttachmentSchemas";
import type { ChatTaskAttachmentKind, ChatTaskMediaSelection, ChatTaskAttachmentResolved } from "../src/shared/taskAttachments";
import { DEFAULT_CONFIG, type BrainDocument, type ToolPermissionRecord } from "../src/shared/types";
import type { ActionEvent, ChatResult, ToolExecutionResult } from "../src/shared/types";
import { publicMediaSelectionAction, publicMediaSelectionExecution, publicMediaSelectionResult } from "../src/main/taskMediaPresentation";

const roots: string[] = [], brainId = "media-owner", time = "2026-11-08T00:00:00.000Z";
const canonical = (value: unknown): string => Array.isArray(value) ? `[${value.map(canonical).join(",")}]`
  : value && typeof value === "object" ? `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${canonical((value as Record<string, unknown>)[key])}`).join(",")}}`
  : JSON.stringify(value);
const hash = (value: string) => createHash("sha256").update(value, "utf8").digest("hex");
afterEach(async () => { vi.restoreAllMocks(); for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

async function fixture() {
  const temporary = await mkdtemp(join(tmpdir(), "omni-task-media-selection-")); roots.push(temporary);
  const root = join(temporary, brainId); await mkdir(root);
  const repository = { get: async (id: string) => { if (id !== brainId) throw new Error("Wrong owner"); return { id }; },
    brainDirectory: () => root } as unknown as BrainRepository;
  const base = new TaskAttachmentService(repository);
  let epoch = 3;
  const facade = new TaskContinuationAttachments(repository, base, async () => epoch);
  const stage = async (name: string, kind: ChatTaskAttachmentKind, mimeType: string, turnId?: string) => {
    const file = await base.stageBytes(brainId, { requestId: `stage-${name}`, displayName: name, kind, mimeType,
      data: Buffer.from(`synthetic source bytes for ${name}`), source: { kind: "local-file", selectedAt: time } });
    if (turnId) await base.bindToTurn(brainId, turnId, [file.id]);
    return file;
  };
  return { root, repository, base, facade, stage, setEpoch: (value: number) => { epoch = value; } };
}

describe("explicit native task-media selection host boundary", () => {
  it("makes actual task IDs selectable by native argument heads without broadening grants or modifying the shared catalog", () => {
    const service = { externalToolSchemas: new Map() } as unknown as BrainService;
    const brain = { config: DEFAULT_CONFIG, toolPermissions: [{ toolId: "task.attachments", label: "Current task attachments", level: "ask", updatedAt: time }] } as BrainDocument;
    const original = BrainService.prototype.neuralToolSchemas.call(service, brain).find(value => value.id === "task.attachments")!;
    const snapshot = structuredClone(original);
    const files = [{ attachmentId: "image-id", kind: "image" }, { attachmentId: "document-id", kind: "file" }] as ChatTaskAttachmentResolved[];
    const scoped = scopeTaskAttachmentSchema(original, files);
    expect(scoped.grant).toBe("ask");
    const inspect = new Ajv({ strict: false }).compile(scoped.actionInputSchemas!.inspect!);
    expect(inspect({ attachmentId: "image-id" })).toBe(true);
    expect(inspect({ attachmentId: "document-id" })).toBe(false);
    expect(inspect({ attachmentId: "unrelated-history-id" })).toBe(false);
    const read = new Ajv({ strict: false }).compile(scoped.actionInputSchemas!.read!);
    expect(read({ attachmentId: "document-id" })).toBe(true);
    expect(read({ attachmentId: "unrelated-history-id" })).toBe(false);
    expect(original).toEqual(snapshot);
    expect(scopeTaskAttachmentSchema(original, files.slice(1)).actions).not.toContain("inspect");
  });
  it("publishes the builtin attachment routes to the actual native schema path without overriding Off", async () => {
    const service = { externalToolSchemas: new Map() } as unknown as BrainService;
    for (const level of ["auto", "ask", "off"] as const) {
      const brain = { config: DEFAULT_CONFIG, toolPermissions: [{ toolId: "task.attachments", label: "Current task attachments", level, updatedAt: time }] } as BrainDocument;
      const schema = BrainService.prototype.neuralToolSchemas.call(service, brain).find(value => value.id === "task.attachments");
      if (level === "off") expect(schema).toBeUndefined();
      else {
        expect(schema).toMatchObject({ actions: ["list", "read", "inspect"], grant: level });
        expect(schema?.actionInputSchemas?.inspect).toMatchObject({ type: "object", additionalProperties: false });
      }
    }
    const descriptions = await BrainService.prototype.describeTools.call({ ...service,
      repository: { get: async () => ({ config: DEFAULT_CONFIG }) },
      listToolPermissions: async () => [{ toolId: "task.attachments", label: "Current task attachments", level: "auto", updatedAt: time }] }, brainId);
    expect(descriptions.tools[0]).toMatchObject({ id: "task.attachments", source: "builtin", actions: ["list", "read", "inspect"] });
  });
  it.each([["image", "image/png"], ["audio", "audio/wav"], ["video", "video/mp4"]] as const)(
    "selects the complete immutable %s without reading a base64 page or claiming perception", async (kind, mimeType) => {
      const f = await fixture(), file = await f.stage(kind, kind, mimeType, "turn");
      const read = vi.spyOn(f.base, "readForTurn");
      const selection = await f.base.execute(brainId, "turn", "inspect", { attachmentId: file.id }, new AbortController().signal,
        { actionEventId: "owned-action" }) as ChatTaskMediaSelection;
      const { selectionSha256, ...body } = selection;
      expect(selectionSha256).toBe(hash(canonical(body)));
      expect(selection).toMatchObject({ format: "omni-task-media-selection", version: 1, brainId, turnId: "turn", actionEventId: "owned-action",
        attachment: { attachmentId: file.id, kind, mimeType, bytes: file.bytes, relativePath: `attachments/blobs/${file.contentSha256}.data` },
        observation: { state: "pending-native-perception", rawSourceTextInjected: false, parametersChanged: false } });
      expect(read).not.toHaveBeenCalled();
      expect(selection).not.toHaveProperty("content"); expect(selection).not.toHaveProperty("dataBase64");
      await expect(f.base.execute(brainId, "other-turn", "inspect", { attachmentId: file.id }, new AbortController().signal,
        { actionEventId: "foreign-action" })).rejects.toThrow(/exact chat task/);
    });

  it("rejects text, ranges, folder members, missing action identity, cancellation and changed bytes", async () => {
    const f = await fixture(), text = await f.stage("note", "file", "text/plain", "text-turn"), image = await f.stage("picture", "image", "image/png", "image-turn");
    const signal = new AbortController().signal;
    await expect(f.base.execute(brainId, "text-turn", "inspect", { attachmentId: text.id }, signal, { actionEventId: "action" })).rejects.toThrow(/whole attached/);
    for (const extra of [{ offset: 0 }, { maxBytes: 1 }, { entryPath: "image.png" }, { path: "/not/authority" }])
      await expect(f.base.execute(brainId, "image-turn", "inspect", { attachmentId: image.id, ...extra }, signal, { actionEventId: "action" })).rejects.toThrow(/whole selected/);
    await expect(f.base.execute(brainId, "image-turn", "inspect", { attachmentId: image.id }, signal)).rejects.toThrow(/action identity/);
    const stopped = new AbortController(); stopped.abort(new Error("Stopped"));
    await expect(f.base.execute(brainId, "image-turn", "inspect", { attachmentId: image.id }, stopped.signal, { actionEventId: "action" })).rejects.toThrow(/Stopped/);
    await writeFile(join(f.root, "attachments", "blobs", `${image.contentSha256}.data`), "changed source");
    await expect(f.base.execute(brainId, "image-turn", "inspect", { attachmentId: image.id }, signal, { actionEventId: "action" })).rejects.toThrow();
  });

  it("preserves original warm attachment custody while binding selection to the successor action", async () => {
    const f = await fixture(), file = await f.stage("warm-image", "image", "image/png", "original"), original = await f.base.resolveForTurn(brainId, "original", file.id);
    await f.facade.transfer({ brainId, predecessorTurnId: "original", successorTurnId: "successor", predecessorInputSha256: hash("original"),
      successorInputSha256: hash("successor"), attentionEpoch: 3 }, new AbortController().signal);
    const selected = await f.facade.execute(brainId, "successor", "inspect", { attachmentId: file.id }, new AbortController().signal,
      { actionEventId: "successor-action" }) as ChatTaskMediaSelection;
    expect(selected.turnId).toBe("successor"); expect(selected.attachment).toEqual(original);
    const args = { attachmentId: file.id }, context = { actionEventId: "successor-action" };
    await expect(reaffirmTaskMediaSelection(f.facade, brainId, "successor", args, context, selected, new AbortController().signal)).resolves.toBeUndefined();
    await expect(reaffirmTaskMediaSelection(f.facade, brainId, "successor", args, { actionEventId: "not-the-action" },
      selected, new AbortController().signal)).rejects.toThrow(/original.*selection/);
    expect(await f.base.listForTurn(brainId, "successor")).toEqual([]);
    f.setEpoch(4);
    await expect(reaffirmTaskMediaSelection(f.facade, brainId, "successor", args, context, selected, new AbortController().signal)).rejects.toThrow(/Fresh attention/);
    await expect(f.facade.execute(brainId, "successor", "inspect", { attachmentId: file.id }, new AbortController().signal,
      { actionEventId: "later-action" })).rejects.toThrow(/Fresh attention/);
  });

  it.each(["off", "ask", "auto"] as const)("preserves %s tool permission and forwards only trusted action/turn context", async level => {
    const f = await fixture(), file = await f.stage("permission-image", "image", "image/png", "turn");
    const service = { repository: f.repository, listToolPermissions: async () => [{ toolId: "task.attachments", level, updatedAt: time, revision: 1 }] as ToolPermissionRecord[],
      authorizeInlineImagination: vi.fn(async () => undefined), queueCompletedToolExecution: vi.fn(async () => undefined) } as unknown as BrainService;
    const executor = new ToolExecutor(service, {} as RuntimeJobManager); executor.setTaskAttachmentService(f.facade);
    vi.spyOn(executor as unknown as { audit(...args: unknown[]): Promise<void> }, "audit").mockResolvedValue(undefined);
    const dispatch = vi.spyOn(f.facade, "execute");
    const result = await executor.execute({ brainId, toolId: "task.attachments", action: "inspect", arguments: { attachmentId: file.id } }, undefined,
      "fixture-request", undefined, { actionEventId: "actual-action", chatTurnId: "turn" });
    if (level === "off") expect(result.state).toBe("failed");
    else if (level === "ask") expect(result.state).toBe("approval-required");
    else {
      expect(result.state, result.error).toBe("complete");
      expect(result).toMatchObject({ state: "complete", output: { actionEventId: "actual-action", brainId, turnId: "turn" } });
      expect(dispatch).toHaveBeenCalledWith(brainId, "turn", "inspect", { attachmentId: file.id }, expect.any(AbortSignal), { actionEventId: "actual-action" });
    }
    expect(dispatch).toHaveBeenCalledTimes(level === "auto" ? 1 : 0);
  });

  it("declares inspect in the baked file curriculum with schema-valid, nonexecuted examples", () => {
    const pack = declaredFileCapabilityPack(), schema = pack.schemas.find(value => value.id === "task.attachments")!;
    expect(schema.actions).toContain("inspect"); expect(schema.grant).toBe("auto");
    const validate = new Ajv({ strict: false }).compile(schema.actionInputSchemas.inspect!);
    const examples = pack.records.filter(record => record.toolId === "task.attachments" && record.action === "inspect");
    expect(examples).toHaveLength(3);
    for (const example of examples) expect(validate(example.arguments)).toBe(true);
    expect(pack.executedHostActions).toBe(false);
  });

  it.each([["task.attachments", "inspect", "omni-task-media-selection"], ["web.fetch", "inspect-image", "omni-web-image-selection"]])(
    "projects only %s selection paths from UI copies, retaining exact Main evidence", (toolId, action, format) => {
      const output = { format, version: 1, attachment: { attachmentId: "media", relativePath: "attachments/blobs/source.data", contentSha256: "a".repeat(64) },
        selectionSha256: "b".repeat(64), observation: { state: "pending-native-perception" } };
      const execution = { toolId, action, output } as unknown as ToolExecutionResult;
      const event = { action: { toolId, action }, execution } as ActionEvent;
      const result = { actionEvents: [event], brainMessage: { content: "exact reply" } } as ChatResult;
      const projected = publicMediaSelectionResult(result);
      expect(projected.actionEvents![0]!.execution!.output).toEqual({ ...output,
        attachment: { attachmentId: "media", contentSha256: "a".repeat(64) } });
      expect(projected.brainMessage).toBe(result.brainMessage);
      expect(result.actionEvents![0]).toBe(event); expect(event.execution).toBe(execution);
      expect(execution.output).toBe(output); expect(output.attachment.relativePath).toBe("attachments/blobs/source.data");
      expect(projected.actionEvents![0]!.execution!.output).not.toBe(output);
    });

  it("does not redact unrelated user data, other tools or mismatched execution routes", () => {
    const execution = { toolId: "task.attachments", action: "read", output: { attachment: { relativePath: "literal user data" } } } as unknown as ToolExecutionResult;
    expect(publicMediaSelectionExecution(execution)).toBe(execution);
    const event = { action: { toolId: "other", action: "inspect" }, execution } as ActionEvent;
    expect(publicMediaSelectionAction(event)).toBe(event);
    const result = { actionEvents: [event] } as ChatResult;
    expect(publicMediaSelectionResult(result)).toBe(result);
  });
});
