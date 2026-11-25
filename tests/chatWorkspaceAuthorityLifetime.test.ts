/** Real controller/executor/writer lifetimes with fake host metadata; no neural engine. */
import { mkdtemp, mkdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatActionController, type ActionChatService } from "../src/main/chatActionController";
import { ToolExecutor } from "../src/main/toolExecutor";
import { ChatWorkspaceControlService } from "../src/main/chatWorkspaceControlService";
import { assertResourceConfiguration, resourceConfigurationHash, type ResourceConfigurationGuard } from "../src/main/resourceConfigurationGuard";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import type { BrainService, RuntimeJobManager, NeuralChatStreamEvent } from "../src/main/brainService";
import type { BrainRepository } from "../src/main/brainRepository";
import { DEFAULT_CONFIG, type ActionEvent, type BrainConfig, type BrainDocument, type BrainSummary, type ChatResult, type ChatStreamEvent, type StructuredAction, type WorkingMemoryPlanRequest, type WorkingMemoryResourcePlan } from "../src/shared/types";
import type { ChatMergeParent, ChatMergeReceipt, ChatResourceOperation } from "../src/shared/chatWorkspaceControls";
import type { FullMergeProgress, FullMergeStartRequest } from "../src/shared/fullMerge";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
function deferred() { let resolve!: () => void; const promise = new Promise<void>(done => { resolve = done; }); return { promise, resolve }; }
async function setup() {
  const root = await mkdtemp(join(tmpdir(), "omni-control-lifetime-inert-")); roots.push(root);
  for (const id of ["one", "two"]) await mkdir(join(root, id));
  const documents = new Map(["one", "two"].map(id => [id, { id, name: id, createdAt: "2026-10-23T00:00:00Z", originChecksum: id,
    readiness: { state: "ready" }, messages: [], config: { ...structuredClone(DEFAULT_CONFIG), name: id, workingMemoryMode: "manual", contextWindowTokens: 4096 }
  } as unknown as BrainDocument]));
  const repository = { get: async (id: string) => structuredClone(documents.get(id)!),
    list: async () => [...documents.values()].map(value => ({ id: value.id, name: value.name, runtime: "adaptive-core" } as BrainSummary)),
    brainDirectory: (id: string) => join(root, id), prepareConfig: (value: BrainConfig) => structuredClone(value) } as unknown as BrainRepository;
  const releaseReply = deferred(); let choice: StructuredAction;
  let policyRevision = 1;
  const applied: BrainConfig[] = [], effects: ActionEvent[] = [], merged: FullMergeStartRequest[] = [];
  const service = {
    repository,
    listToolPermissions: async () => ["studio.resources", "studio.merge"].map(toolId => ({ toolId, level: "full", revision: policyRevision, updatedAt: "2026-10-23T00:00:00Z" })),
    authorizeInlineImagination: async () => undefined,
    queueCompletedToolExecution: async () => undefined,
    queueCompletedActionEvidence: async (_id: string, event: ActionEvent, output: unknown) => {
      effects.push(structuredClone({ ...event, execution: { ...event.execution!, output } })); return {};
    },
    recordConversationActions: async () => undefined,
    planWorkingMemory: async (request: WorkingMemoryPlanRequest) => ({ mode: request.mode, allowed: true, blockers: [], warnings: [],
      context: { selectedTokens: Number(request.requestedContextTokens), evidence: { contextOffloadBudgetBytes: 0 } },
      resources: { configuredMemorySpillBytes: 0, storagePoolMode: "auto", sharedStoragePoolBytes: 0 },
      offload: { residentMemoryItems: 64, estimatedSlowdownPercent: 0, benchmark: { storageBytesPerSecond: 1 } }
    } as unknown as WorkingMemoryResourcePlan),
    updateConfig: (id: string, config: BrainConfig, guard?: ResourceConfigurationGuard) => withBrainWrite(repository, id, async () => {
      await assertResourceConfiguration(documents.get(id)!.config, guard); await guard?.applying?.();
      await assertResourceConfiguration(documents.get(id)!.config, guard);
      applied.push(structuredClone(config)); documents.get(id)!.config = structuredClone(config); return structuredClone(documents.get(id)!);
    }, guard?.signal),
    chat: (id: string, _input: string, _signal?: AbortSignal, onStream?: (event: NeuralChatStreamEvent) => void) => withBrainWrite(repository, id, async () => {
      onStream?.({ type: "chat-action", sequence: 0, actionId: "a".repeat(32), action: choice });
      await releaseReply.promise;
      const at = "2026-10-23T00:00:00Z";
      return { brain: structuredClone(documents.get(id)!), humanMessage: { id: "human", role: "human", content: "Requested scoped change", createdAt: at },
        brainMessage: { id: "reply", role: "brain", content: "Prepared the requested change.", createdAt: at },
        trace: { id: "trace" }, proposedActions: [choice] } as ChatResult;
    }),
    idleCycle: async () => ({ brainId: "one", ran: true, actions: [{ kind: "tool", source: "organic", toolId: "studio.resources", action: "inspect", arguments: {} }] }),
    startFullMerge: (request: FullMergeStartRequest, guard?: () => Promise<void>) => withBrainWrite(repository, request.parentIds, async () => {
      await guard?.(); merged.push(structuredClone(request));
      return { operationId: request.operationId, targetBrainId: "fake-result", state: "complete", parents: [], filesDiscovered: 0,
        filesCopied: 0, logicalBytes: 0, copiedBytes: 0, uniqueBlobBytes: 0 } as FullMergeProgress;
    }),
    fullMergeStatus: async () => { throw new Error("No fixture operation is stored."); }
  } as unknown as BrainService & ActionChatService;
  const tools = new ToolExecutor(service, {} as RuntimeJobManager);
  // Outcome audit is not under test; the real executor's authority/cleanup is.
  vi.spyOn(tools as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
  const actions = new ChatActionController(service, tools, { start: vi.fn() });
  actions.on("event", (event: ActionEvent) => effects.push(structuredClone(event)));
  actions.on("stream", (event: ChatStreamEvent) => { if (event.type === "chat-action") effects.push(structuredClone(event.actionEvent)); });
  const controls = new ChatWorkspaceControlService(join(root, "control-receipts"), repository, service, async request => {
    if (request.parentIds.some(id => actions.isBusy(id))) throw new Error("Parent reply is still busy.");
  });
  tools.setWorkspaceControls(controls);
  const invoke = (toolId: string, action: string, args: Record<string, unknown> = {}) => tools.execute({ brainId: "one", toolId, action, arguments: args });
  const send = (toolId: string, action: string, args: Record<string, unknown>) => {
    choice = { kind: "tool", source: "brain", toolId, action, arguments: args, actionId: "a".repeat(32) };
    return actions.send("one", "Requested scoped change", undefined, "actual-proposing-turn");
  };
  const queuedEffect = async () => {
    await vi.waitFor(() => expect(effects.some(event => event.execution?.state === "complete" && event.execution.output !== undefined),
      JSON.stringify(effects.map(event => ({ state: event.state, error: event.error, execution: event.execution?.error })))).toBe(true));
    return effects.find(event => event.execution?.state === "complete" && event.execution.output !== undefined)!.execution!.output;
  };
  return { documents, controls, tools, actions, invoke, send, queuedEffect, releaseReply, applied, merged,
    revoke: () => { policyRevision += 1; } };
}

describe("chat workspace retained authority lifetime", () => {
  it.each([false, true])("rechecks retained settings authority after the real reply writer releases (revoked=%s)", async revoke => {
    const f = await setup();
    const reviewResult = await f.invoke("studio.resources", "review", { expectedConfigSha256: resourceConfigurationHash(f.documents.get("one")!.config),
      patch: { contextWindowTokens: 8192 } });
    expect(reviewResult.state).toBe("complete");
    const review = reviewResult.output as { reviewId: string; expectedConfigSha256: string };
    const reply = f.send("studio.resources", "apply", { reviewId: review.reviewId, expectedConfigSha256: review.expectedConfigSha256 });
    const queued = await f.queuedEffect() as ChatResourceOperation;
    expect(queued.state).toBe("queued"); expect(f.applied).toHaveLength(0);
    await vi.waitFor(() => expect(f.tools.hasPendingOrActive("one")).toBe(false));
    if (revoke) f.revoke();
    f.releaseReply.resolve(); await reply;
    await vi.waitFor(async () => expect((await f.controls.resourceStatus("one", queued.id)).state).toBe(revoke ? "failed" : "applied"));
    expect(f.applied).toHaveLength(revoke ? 0 : 1);
    expect(f.actions.isBusy("one")).toBe(false);
  });

  it("allows trusted human confirmation after the real proposing turn and tool execution finish", async () => {
    const f = await setup(), inspected = await f.invoke("studio.merge", "parents");
    const parents = (inspected.output as { parents: ChatMergeParent[] }).parents.map(({ name: _name, ...value }) => value);
    const reply = f.send("studio.merge", "prepare", { parents, name: "Human review" });
    const receipt = await f.queuedEffect() as ChatMergeReceipt;
    const review = await f.controls.mergeReview("one", receipt.id);
    const request: FullMergeStartRequest = { operationId: review.operationId, parentIds: receipt.parentIds,
      name: review.config.name, config: review.config, hardwareTier: review.hardwareTier,
      accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } };
    await expect(f.controls.confirmMerge("one", receipt.id, request)).rejects.toThrow("busy");
    f.releaseReply.resolve(); await reply;
    expect(f.actions.isBusy("one")).toBe(false); expect(f.tools.hasPendingOrActive("one")).toBe(false);
    expect(await f.controls.confirmMerge("one", receipt.id, request)).toMatchObject({ state: "complete", progress: { targetBrainId: "fake-result" } });
    expect(f.merged).toHaveLength(1);
  });

  it("uses an optional-cycle owner id accepted by the real ToolExecutor validator", async () => {
    const f = await setup(), execute = vi.spyOn(f.tools, "execute");
    const result = await f.actions.idle("one", 0, new AbortController().signal);
    expect(result.actionEvents?.[0]).toMatchObject({ state: "complete", execution: { state: "complete" } });
    expect(execute.mock.calls[0]![2]).toMatch(/^active-cycle-[a-f0-9-]+$/);
  });
});
