/** Real Main scheduler, reply framing, registry and custody over inert pipes.
 * The saved reply and process inventory are synthetic, not Worker proof. */
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { EventEmitter } from "node:events";
import { afterEach, expect, it, vi } from "vitest";
import { issueChatOutputReceiveExpectation } from "../src/main/chatOutputCustody";
import { checkedChatOutputReceiveBegin } from "../src/main/chatOutputReceive";
import { EngineSupervisor, ENGINE_REQUEST_NO_DEADLINE } from "../src/main/engineSupervisor";
import { EngineSupervisorPool } from "../src/main/engineSupervisorPool";
import { issueMiniPrimaryKvResumeReceipt, MiniPrimaryKvResumeReceipt } from "../src/main/miniPrimaryKvResumeReceipt";
import { chatCanonical, chatHash, chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";

const brainId = "mini-resume-brain", turnId = "mini-resume-turn", checkpointId = "a".repeat(32);
type Wire = { id: string; method: string; params: Record<string, unknown> };
class ReceiptPipe extends EventEmitter {
  readonly pid = process.pid + 10000;
  killed = false;
  exitCode: number | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: () => undefined });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: () => undefined });
  readonly requests: Wire[] = [];
  readonly stdin = { writable: true, write: (line: string, callback?: (error?: Error) => void) => {
    const request = JSON.parse(line) as Wire;
    this.requests.push(request); callback?.(); queueMicrotask(() => this.emit("request", request)); return true;
  } };
  frame(params: unknown) { this.line({ jsonrpc: "2.0", method: "chat_output_receive", params }); }
  response(id: string, result: unknown) { this.line({ jsonrpc: "2.0", id, result }); }
  private line(value: unknown) { this.stdout.emit("data", `${JSON.stringify(value)}\n`); }
}
const cleanups: (() => Promise<void>)[] = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); });

async function fixture() {
  const pipe = new ReceiptPipe(), child = pipe as unknown as ChildProcessWithoutNullStreams;
  const source = await chatReceiveFixture({ brainId, turnId, child, bind: false });
  cleanups.push(async () => { await source.close(); pipe.exitCode = 0; pipe.emit("close", 0, null); });
  const expectation = issueChatOutputReceiveExpectation({ owners: source.owners, ownerKey: "actual-main-entry", owner: source.owner,
    originalMethod: "resume_chat", brainDirectory: source.brainDirectory, registry: source.registry, memoryReading: source.measure });
  source.track(() => expectation.retryCleanup());
  let readPolicy: (() => Promise<void>) | undefined, supervisor!: EngineSupervisor;
  const pool = new EngineSupervisorPool({ appPath: source.root, readAccelerationEnabled: async () => { await readPolicy?.(); return false; } },
    { createSupervisor: (_brainId, options, role) => {
      supervisor = new EngineSupervisor(options, role);
      (supervisor as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(child);
      return supervisor;
    } });
  pool.setChatOutputReceiveAdmission((begin, _pid, requireCurrent) => source.reserve(begin.bodyBytes, requireCurrent));
  pool.holdInstanceDispatch(brainId);
  const resumed = pool.request("resume_chat", { brainId, streamId: turnId, checkpointId, storagePath: source.brainDirectory },
    ENGINE_REQUEST_NO_DEADLINE, undefined, "foreground", { requestId: "main-resume-activity", brainId, turnId, owner: "chat",
      label: "Resume primary Mini fixture", chatOutputReceive: expectation });
  void resumed.catch(() => undefined);
  await vi.waitFor(() => expect(pipe.requests).toHaveLength(1));
  const { id } = pipe.requests[0]!;
  expect(pipe.requests[0]).toMatchObject({ method: "resume_chat", params: { checkpointId, streamId: turnId } });
  const row = source.build(id), delivery = { ...row.delivery, originalMethod: "resume_chat" as const };
  const body = Buffer.from(row.body.toString("utf8").replace(chatCanonical(row.delivery), chatCanonical(delivery)));
  const begin = checkedChatOutputReceiveBegin({ ...row.begin, delivery, bodyBytes: body.length, bodyRawSha256: chatHash(body) });
  pipe.frame(begin);
  await vi.waitFor(() => expect(pipe.requests).toHaveLength(2));
  const control = pipe.requests[1]!, receiveId = String(control.params.receiveId);
  expect(control).toMatchObject({ method: "chat_output_receive_control", params: { requestId: id, status: "ready" } });
  pipe.response(control.id, { format: "omni-chat-output-receive-control-ack", version: 1, requestId: id, receiveId, status: "requested" });
  transferChatFrames({ delivery, body, begin }, receiveId, params => pipe.frame(params));
  const reply = pool.chatOutputReceiveSource(brainId, await resumed);
  source.track(() => pool.endChatOutputReceive(reply.target));
  const base = { brainId, turnId, checkpointId, workerPid: pipe.pid, reply,
    requireCurrent: () => { reply.require(); } };
  const permit = issueMiniPrimaryKvResumeReceipt(base), signal = new AbortController().signal;
  const ack = (auth?: Parameters<EngineSupervisor["acknowledgeChatOutputDelivery"]>[3]) =>
    pool.acknowledgeChatOutputDelivery(delivery, source.brainDirectory, signal, auth);
  return { pool, supervisor, pipe, reply, delivery, base, permit, ack, signal, storage: source.brainDirectory,
    onPolicy(operation: () => Promise<void>) { readPolicy = operation; } };
}

it("receipts only the original primary-KV Resume on its still-held same Worker", async () => {
  const f = await fixture();
  await expect(f.ack()).rejects.toThrow(/waits for its current loaded execution boundary/i);
  f.pool.setTrustedBackendRequestProvider(async (_method, params) => ({ ...params, injectedSettings: true }));
  f.pipe.once("request", (wire: Wire) => f.pipe.response(wire.id,
    { ...f.delivery, format: "omni-chat-result-delivery-receipt-ack", retired: true }));
  await expect(f.ack(f.permit)).resolves.toBeUndefined();
  expect(f.pipe.requests).toHaveLength(3);
  const wire = f.pipe.requests[2]!;
  expect(wire.method).toBe("chat_result_delivery_receipt");
  expect(wire.params).toEqual({ ...f.delivery, format: "omni-chat-result-delivery-receipt", storagePath: f.storage });
  await expect(f.ack()).rejects.toThrow(/waits for its current loaded execution boundary/i);
  expect(f.pipe.requests).toHaveLength(3);
  expect(f.pool.pidForBrain(brainId)).toBe(f.pipe.pid);
  expect(f.pipe.killed).toBe(false);
});

it("rejects a forged permit, foreign checkpoint/child, and a changed receipt wire while held", async () => {
  const f = await fixture();
  const forged = Object.assign(Object.create(MiniPrimaryKvResumeReceipt.prototype), { ...f.base, requireCurrent() {} });
  await expect(f.ack(forged)).rejects.toThrow(/actual Main issuance/i);
  await expect(f.ack(issueMiniPrimaryKvResumeReceipt({ ...f.base, checkpointId: "b".repeat(32) })))
    .rejects.toThrow(/same-Worker Resume custody/i);
  await expect(f.pool.acknowledgeChatOutputDelivery({ ...f.delivery, parentSha256: "b".repeat(64) }, f.storage, f.signal, f.permit))
    .rejects.toThrow(/changed the exact original reply target/i);
  const transport = f.supervisor as unknown as { child: unknown }, original = transport.child;
  transport.child = new ReceiptPipe(); // Same numeric PID does not make a replacement the original child.
  try { await expect(f.ack(f.permit)).rejects.toThrow(/same-Worker Resume custody/i); }
  finally { transport.child = original; }
  expect(f.pipe.requests).toHaveLength(2);
});

it("rechecks the primary-KV Resume permit after async policy and before stdin", async () => {
  const f = await fixture();
  let current = true, beginRead!: () => void, finishRead!: () => void;
  const reading = new Promise<void>(resolve => { beginRead = resolve; });
  const gate = new Promise<void>(resolve => { finishRead = resolve; });
  f.onPolicy(async () => { beginRead(); await gate; });
  const permit = issueMiniPrimaryKvResumeReceipt({ ...f.base,
    requireCurrent: () => { if (!current) throw new Error("Fixture lost its pinned RAM epoch while reading policy."); } });
  const receipt = f.ack(permit), refused = expect(receipt).rejects.toThrow(/lost its pinned RAM epoch/i);
  // A missing bypass rejects before policy; don't leave the RED test waiting.
  const phase = await Promise.race([reading.then(() => "reading"), receipt.then(() => "settled", () => "settled")]);
  current = false; finishRead();
  await refused;
  expect(phase).toBe("reading");
  expect(f.pipe.requests).toHaveLength(2);
});
