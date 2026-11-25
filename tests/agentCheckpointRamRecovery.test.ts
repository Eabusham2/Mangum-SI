import { createHash, createHmac } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ChatStreamEvent } from "../src/shared/types";
import { agentOutputFixture } from "./fixtures/agentOutput";
import { installAgentOutputReview } from "./fixtures/agentOutputReview";
import { chatOutputRamCanonical, type ChatOutputRamReviewBody } from "../src/shared/chatOutputRam";

vi.mock("node:os", async original => ({ ...await original<typeof import("node:os")>(), freemem: () => 2 * 1024 ** 3 }));

const fixtures: Array<Awaited<ReturnType<typeof agentOutputFixture>>> = [];
afterEach(async () => { for (const fixture of fixtures.splice(0).reverse()) await fixture.close(); });

describe("reviewing RAM for a held Best Work checkpoint", () => {
  it.each(["lost Worker ACK", "failed configuration save"] as const)("preserves the held child across %s and resumes once", async failure => {
    const mib = 1024 ** 2;
    const f = await agentOutputFixture({ checkpointStart: true, parentRamBudgetBytes: 192 * mib });
    fixtures.push(f);
    // Match production composition: per-brain loaded workers and no legacy
    // committed-output native Start opt-in. Only authenticated held Start is on.
    vi.spyOn(f.service.engine, "independentBrainWorkers", "get").mockReturnValue(true);
    f.tools.setAgentParentTransferEnabled(false);
    const turnId = f.p.owner.turnId;
    await installAgentOutputReview(f, 384 * mib);
    let allocationLimited = false;
    const oldEpoch = f.p.registry.activeRuntimeEpoch("brain")!;
    const key = "7".repeat(64), policy = "8".repeat(64);
    let sourceSha = "", beforeReviewEpoch = oldEpoch, sourceAttempts = 0;
    const tokens: string[] = [];
    const applied: ChatOutputRamReviewBody["kind"][] = [];
    // Inert Worker transport only. Main allocates the real reviewed row and
    // signs its exact body; unchanged Worker ACK validation is exercised.
    const transport = f.service.engine as unknown as { loadedOwnerSerialRequest(method: string,
      params: Record<string, unknown>, deadline: number, signal: AbortSignal | undefined,
      context: { beforeDispatch?: () => void | Promise<void> }): Promise<unknown> };
    vi.spyOn(transport, "loadedOwnerSerialRequest").mockImplementation(async (method, params, _deadline, _signal, context) => {
      await context.beforeDispatch?.();
      if (method === "best_work_checkpoint_ram_source") {
        sourceAttempts++;
        expect(params.source).toEqual({ kind: "selected-start", turnId, checkpointId: "c".repeat(32), actionId: "a".repeat(32), inheritedExecutionId: null });
        sourceSha = createHash("sha256").update(chatOutputRamCanonical(params)).digest("hex");
        beforeReviewEpoch = f.p.registry.activeRuntimeEpoch("brain")!;
        return { format: "omni-best-work-checkpoint-ram-source-ack", version: 1, brainId: "brain",
          sourceSha256: sourceSha, policySha256: policy, reviewKey: key, workerPid: f.p.child.pid!,
          budget: 192 * mib, epoch: beforeReviewEpoch, mainPid: process.pid, mainSession: f.p.registry.inventorySession };
      }
      if (method !== "best_work_checkpoint_review_ram") throw new Error("Unexpected fixture Worker call.");
      const token = String(params.reviewToken); tokens.push(token);
      const row = f.p.db.prepare("SELECT body_json,body_mac FROM chat_output_ram_reviews WHERE token=?").get(token)!;
      const body = JSON.parse(String(row.body_json)) as ChatOutputRamReviewBody;
      applied.push(body.kind);
      expect(row.body_mac).toBe(createHmac("sha256", Buffer.from(key, "hex")).update(String(row.body_json)).digest("hex"));
      const kind = failure === "failed configuration save" && tokens.length === 1 ? "restoration" : "increase";
      expect(body).toMatchObject({ kind, sourceSha256: sourceSha, policySha256: policy, oldEpoch: beforeReviewEpoch,
        newEpoch: f.p.registry.activeRuntimeEpoch("brain"), oldBudget: 192 * mib,
        newBudget: (kind === "restoration" ? 192 : 384) * mib });
      expect(f.workerRequests.map(request => request.method)).toEqual(["chat"]);
      if (failure === "lost Worker ACK" && tokens.length === 1) throw new Error("Simulated lost Worker review acknowledgement.");
      if (kind === "increase") { expect(body.ramPercent).toBe(90); allocationLimited = false; }
      else {
        const saved = (await f.service.repository.get("brain")).config;
        expect(body.ramPercent).toBe(saved.systemRamMode === "manual" ? saved.systemRamSharePercent : 0);
      }
      return { format: "omni-best-work-checkpoint-ram-review-ack", version: 1, brainId: "brain", kind: body.kind,
        reviewToken: token, sourceSha256: sourceSha, epoch: body.newEpoch, budget: body.newBudget };
    });
    f.beforeChildReturn(() => { allocationLimited = true; });
    f.service.setChatOutputSourceMemoryReading(async () => {
      const reading = await f.p.measure();
      return allocationLimited ? { ...reading, ownerMaximumBytes: reading.residency.ownerResidentBytes.brain! } : reading;
    });
    let held!: (event: ChatStreamEvent) => void;
    const notification = new Promise<ChatStreamEvent>(resolve => { held = resolve; });
    f.actions.on("stream", (event: ChatStreamEvent) => {
      if (event.type === "chat-output-recovery" && event.turnId === turnId && event.state === "held") held(event);
    });
    const outcome = f.run().then(result => ({ kind: "complete" as const, result }),
      error => ({ kind: "failed" as const, error }));
    const first = await Promise.race([notification.then(event => ({ kind: "held" as const, event })), outcome]);
    expect(first.kind, first.kind === "failed" ? String(first.error) : undefined).toBe("held");
    expect(first).toMatchObject({ event: { recoveryKind: "best-work-agent-ram", brainId: "brain", turnId } });
    expect(f.workerRequests.map(row => row.method)).toEqual(["chat"]);
    expect(f.workerRequests[0]!.params.bestWorkDeferredStart).toBe(true);
    expect(sourceAttempts).toBe(1); // Same loaded Worker capability before any child copied.
    const config = (await f.service.repository.get("brain")).config;
    const requested = { ...config, systemRamMode: "manual" as const, systemRamSharePercent: 90 };
    await expect(f.service.updateConfig("brain", requested, undefined, { bestWorkRamTurnId: "a-different-turn" })).rejects.toThrow(/match/);
    await expect(f.service.updateConfig("brain", requested)).rejects.toThrow(/scoped RAM/);
    await expect(f.service.updateConfig("brain", { ...requested, contextWindowTokens: config.contextWindowTokens + 256 }, undefined,
      { bestWorkRamTurnId: turnId })).rejects.toThrow(/RAM ceiling increase only/);
    expect(tokens).toEqual([]);
    if (failure === "failed configuration save")
      vi.spyOn(f.service.repository, "save").mockRejectedValueOnce(new Error("Simulated configuration save failure."));
    await expect(f.service.updateConfig("brain", requested, undefined, { bestWorkRamTurnId: turnId }))
      .rejects.toThrow(failure === "lost Worker ACK" ? /lost Worker/ : /configuration save failure/);
    expect(f.workerRequests.map(row => row.method)).toEqual(["chat"]);
    if (failure === "failed configuration save") {
      expect(f.p.registry.status().activeRuntimeBudgets).toContainEqual(expect.objectContaining({ brainId: "brain", budgetBytes: 192 * mib }));
      expect((await f.service.repository.get("brain")).config).toEqual(config);
    }
    const reviewed = await f.service.updateConfig("brain", requested, undefined, { bestWorkRamTurnId: turnId });
    expect(reviewed.config).toMatchObject(requested);
    expect(tokens).toHaveLength(2);
    if (failure === "lost Worker ACK") {
      expect(tokens[1]).toBe(tokens[0]); expect(applied).toEqual(["increase", "increase"]);
    } else {
      expect(tokens[1]).not.toBe(tokens[0]); expect(applied).toEqual(["restoration", "increase"]);
    }
    const result = await outcome;
    expect(result.kind, result.kind === "failed" ? String(result.error) : undefined).toBe("complete");
    expect(f.workerRequests.map(row => row.method)).toEqual(["chat", "resume_chat"]);
    expect(f.workerRequests[1]!.observations).toHaveLength(1);
    expect(f.childSend).toHaveBeenCalledOnce(); expect(f.checkpointCopy).toHaveBeenCalledOnce();
    await f.finish();
  }, 16_000);

  it("reports a real unavailable-checkpoint failure without creating a child or a recovery scope", async () => {
    const f = await agentOutputFixture({ checkpointStart: true });
    fixtures.push(f);
    vi.spyOn(f.service.engine, "independentBrainWorkers", "get").mockReturnValue(true);
    f.tools.setAgentParentTransferEnabled(false);
    vi.spyOn(f.service.engine, "queryBestWorkCheckpointRamSource").mockRejectedValueOnce(new Error("Original Worker checkpoint proof is unavailable."));
    const result = await f.run();
    expect(f.workerRequests[0]!.params.bestWorkDeferredStart).toBe(true);
    const event = result.actionEvents?.[0];
    expect(event?.execution).toMatchObject({ state: "failed", error: "Original Worker checkpoint proof is unavailable." });
    expect(f.workerRequests.map(row => row.method)).toEqual(["chat", "resume_chat"]);
    expect(f.workerRequests[1]!.observations).toHaveLength(1);
    expect(f.workerRequests[1]!.params.pendingNoResultActions).toEqual([]);
    expect(f.checkpointCopy).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled(); expect(f.scopes).toEqual([]);
    await f.finish();
  }, 8_000);
});
