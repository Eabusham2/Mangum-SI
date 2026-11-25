import { createHash, randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { AgentParentOutputPending } from "../src/main/agentOutputTransfer";
import { chatOutputCustodyFor } from "../src/main/chatOutputCustody";
import { chatOutputRamCanonical } from "../src/shared/chatOutputRam";
import type { ActionEvent, ChatStreamEvent } from "../src/shared/types";
import { agentOutputFixture } from "./fixtures/agentOutput";

vi.mock("node:os", async original => ({ ...await original<typeof import("node:os")>(), freemem: () => 2 * 1024 ** 3 }));

it("does not settle an approved checkpoint Start without a result when its original child copy fails", async () => {
  const f = await agentOutputFixture({ checkpointStart: true });
  // Deliberately keep the unresolved exact owners and their evidence. Neither
  // deleting the fixture nor force-releasing the child would prove settlement.
  vi.spyOn(f.service.engine, "independentBrainWorkers", "get").mockReturnValue(true);
  f.tools.setAgentParentTransferEnabled(false);
  await f.service.repository.updateToolPermission("brain", "agent.fork", "Agent", "ask", { requestId: randomUUID() });

  const turnId = f.p.owner.turnId, checkpoint = join(f.p.brainDirectory, "engine", ".execution", "active.json");
  const transport = f.service.engine as unknown as { loadedOwnerSerialRequest(method: string,
    params: Record<string, unknown>, deadline: number, signal: AbortSignal, context: { beforeDispatch?: () => void }): Promise<unknown> };
  vi.spyOn(transport, "loadedOwnerSerialRequest").mockImplementation(async (method, params, _deadline, _signal, context) => {
    if (method !== "best_work_checkpoint_ram_source") throw new Error(`Unexpected fixture Worker call: ${method}`);
    await context.beforeDispatch?.();
    return { format: "omni-best-work-checkpoint-ram-source-ack", version: 1, brainId: "brain",
      sourceSha256: createHash("sha256").update(chatOutputRamCanonical(params)).digest("hex"),
      policySha256: "8".repeat(64), reviewKey: "7".repeat(64), workerPid: f.p.child.pid!,
      epoch: f.p.registry.activeRuntimeEpoch("brain"), mainPid: process.pid, mainSession: f.p.registry.inventorySession,
      budget: f.p.registry.status().activeRuntimeBudgets.find(row => row.brainId === "brain")?.budgetBytes };
  });
  const copyFault = new Error("Fixture cannot read the original parent memory during child copy.");
  let originalCheckpoint: Buffer | undefined, copyFailures = 0;
  f.beforeChildReturn(async () => { originalCheckpoint = await readFile(checkpoint); });
  f.service.setChatOutputSourceMemoryReading(async brainId => {
    if (brainId !== "brain") throw new Error("Foreign fixture memory request.");
    if (originalCheckpoint) { copyFailures++; throw copyFault; }
    return f.p.measure();
  });

  let requestApproval!: (event: ActionEvent) => void, enteredRecovery!: () => void;
  const proposed = new Promise<ActionEvent>(resolve => { requestApproval = resolve; });
  const recovery = new Promise<{ recovery: true }>(resolve => { enteredRecovery = () => resolve({ recovery: true }); });
  f.actions.on("stream", (event: ChatStreamEvent) => {
    if (event.turnId !== turnId) return;
    if (event.type === "chat-action" && event.actionEvent.state === "approval-required") requestApproval(event.actionEvent);
    if (event.type === "chat-output-recovery" && f.workerRequests.some(row => row.method === "resume_chat")) enteredRecovery();
  });
  const parent = f.run().then(result => ({ result }), error => ({ error }));
  const pending = await Promise.race([proposed.then(event => ({ event })), parent]);
  expect(pending).toHaveProperty("event.execution.approvalToken", expect.any(String));
  if (!("event" in pending)) throw new Error("Parent did not request approval for its selected Start.");
  expect(f.checkpointCopy).not.toHaveBeenCalled();
  expect(f.childSend).not.toHaveBeenCalled();
  const approval = { brainId: "brain", actionEventId: pending.event.id, approvalToken: pending.event.execution!.approvalToken! };
  const approved = await f.actions.approveAction(approval).then(value => ({ value }), error => ({ error }));
  // A wrongly resumed fixture can get stuck on a second, unrelated output
  // recovery. Its recovery event lets this test report the forbidden request.
  const outcome = await Promise.race([parent, recovery]);

  expect(copyFailures, "value" in approved ? approved.value.actionEvent.error : String(approved.error)).toBeGreaterThan(0);
  expect(f.workerRequests.map(row => ({ method: row.method, noResult: row.params.pendingNoResultActions }))).toEqual([
    { method: "chat", noResult: undefined }
  ]);
  expect(approved).toHaveProperty("error", expect.any(AgentParentOutputPending));
  if (!("error" in approved) || !(approved.error instanceof AgentParentOutputPending)) throw new Error("Original copy failure was not returned.");
  expect(outcome).toHaveProperty("error", expect.any(AgentParentOutputPending));
  if (!("error" in outcome)) throw new Error("The originating turn did not receive the pending copy error.");
  expect(outcome.error).toBe(approved.error);
  expect(approved.error.operationError).toBe(copyFault);
  expect(approved.error.scope).toBe(f.scopes[0]);
  await expect(f.actions.approveAction(approval)).rejects.toThrow(/unavailable|expired/);
  expect(f.fork).not.toHaveBeenCalled();
  expect(f.checkpointCopy).toHaveBeenCalledOnce();
  expect(f.childSend).toHaveBeenCalledOnce();
  expect(f.nativeStop).not.toHaveBeenCalled();
  expect(await readFile(checkpoint)).toEqual(originalCheckpoint);
  expect(f.closed).toEqual([]);
  expect(f.scopes[0]?.parentCheckpoint).toEqual({ brainId: "brain", turnId, actionId: "a".repeat(32), checkpointId: "c".repeat(32) });
  expect(f.children).toHaveLength(1);
  const child = f.children[0]!;
  expect(child.result.brainMessage.content).toBe(" \n€𐐀 unchanged child\t");
  const childCore = chatOutputCustodyFor(child.result);
  expect(childCore?.delivery()).toMatchObject({ brainId: child.result.brain.id, turnId: child.f.owner.turnId });
  childCore!.requireResult(child.result);
}, 8_000);
