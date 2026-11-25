/** Real Main issuer/row/Supervisor over controlled process pipes. Synthetic
 * turn/worker ACK/inventory; Python policy adoption has its separate proof. */
import { EventEmitter } from "node:events";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EngineSupervisor, EngineRequestError, ENGINE_REQUEST_NO_DEADLINE } from "../src/main/engineSupervisor";
import { ChatOutputRamAuthority } from "../src/main/chatOutputCustody";
import { ChatOutputRamReview } from "../src/main/sharedResourceRegistry";
import { chatOutputRamCanonical } from "../src/shared/chatOutputRam";
import { chatReceiveFixture } from "./fixtures/chatOutputReceive";

class Pipe extends EventEmitter {
  pid = process.pid + 10000; killed = false; exitCode: number | null = null;
  stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  stdin = { writable: true, write: vi.fn((_line: string, done?: (error?: Error) => void) => { done?.(); return true; }) };
  kill = vi.fn(() => false);
  reply(id: string, result: unknown) { this.stdout.emit("data", JSON.stringify({ jsonrpc: "2.0", id, result }) + "\n"); }
}
const fixtures: Array<{ source: Awaited<ReturnType<typeof chatReceiveFixture>>; pipe: Pipe }> = [];
afterEach(async () => { for (const value of fixtures.splice(0)) { await value.source.close(); value.pipe.exitCode = 0; value.pipe.emit("close", 0, null); } });
const hash = (value: string) => createHash("sha256").update(value).digest("hex");
async function fixture() {
  const pipe = new Pipe(), child = pipe as unknown as ChildProcessWithoutNullStreams;
  const source = await chatReceiveFixture({ child, bind: false }); fixtures.push({ source, pipe });
  const supervisor = new EngineSupervisor({ appPath: source.root });
  (supervisor as unknown as { superviseChild(value: ChildProcessWithoutNullStreams): void }).superviseChild(child);
  const original = supervisor.request("chat", { brainId: "brain", streamId: "logical-turn" }, ENGINE_REQUEST_NO_DEADLINE, undefined,
    "foreground", { brainId: "brain", turnId: "logical-turn", requestId: "not-wire", owner: "chat", label: "synthetic retained owner", chatOutputReceive: source.expectation }).catch(error => error);
  await vi.waitFor(() => expect(pipe.stdin.write).toHaveBeenCalledOnce());
  const raw = JSON.parse(pipe.stdin.write.mock.calls[0]![0]);
  pipe.stdout.emit("data", JSON.stringify({ jsonrpc: "2.0", id: raw.id, error: { code: -32021, message: "retained synthetic original",
    data: { chatFinalizationPending: true, recoverable: true, sourcePreserved: true, committed: false, neuralWorkRepeated: false,
      brainId: "brain", originalRequestId: raw.id, originalMethod: "chat", turnId: "logical-turn", inputSha256: source.owner.inputSha256,
      executionId: null, resumeId: "d".repeat(32) } } }) + "\n");
  const error = await original;
  if (!(error instanceof EngineRequestError)) throw new Error("Controlled pipe did not return its actual correlated Worker error.");
  expect(error.data).toMatchObject({ chatFinalizationPending: true });
  return { source, pipe, supervisor, child };
}
async function authority(f: Awaited<ReturnType<typeof fixture>>) {
  const pending = f.supervisor.queryChatOutputRamSource(f.source.expectation, new AbortController().signal);
  await vi.waitFor(() => expect(f.pipe.stdin.write).toHaveBeenCalledTimes(2));
  const raw = JSON.parse(f.pipe.stdin.write.mock.calls[1]![0]);
  expect(raw.method).toBe("chat_output_ram_source");
  f.pipe.reply(raw.id, { format: "omni-chat-output-ram-source-ack", version: 1, brainId: "brain",
    sourceSha256: hash(chatOutputRamCanonical(raw.params)), policySha256: "e".repeat(64), reviewKey: "f".repeat(64),
    workerPid: f.pipe.pid, budget: 8 * 1024 ** 3, epoch: f.source.registry.activeRuntimeEpoch("brain"),
    mainPid: process.pid, mainSession: f.source.registry.inventorySession });
  return pending;
}

describe("closed original-output reviewed RAM ownership", () => {
  it("bypasses new backend configuration and keeps malformed private ACK contents out of diagnostics", async () => {
    const f = await fixture(), backend = vi.fn(async () => { throw new Error("must not reconfigure the held original"); });
    f.supervisor.setTrustedBackendRequestProvider(backend);
    const pending = f.supervisor.queryChatOutputRamSource(f.source.expectation, new AbortController().signal);
    await vi.waitFor(() => expect(f.pipe.stdin.write).toHaveBeenCalledTimes(2));
    const raw = JSON.parse(f.pipe.stdin.write.mock.calls[1]![0]);
    f.pipe.stdout.emit("data", '{"reviewKey":"private-fixture-key",not valid JSON\n');
    const diagnostics = (f.supervisor as unknown as { recentStderr: string[] }).recentStderr.join("\n");
    expect(diagnostics).toContain("content withheld"); expect(diagnostics).not.toContain("private-fixture-key");
    f.pipe.reply(raw.id, { format: "omni-chat-output-ram-source-ack", version: 1, brainId: "brain",
      sourceSha256: hash(chatOutputRamCanonical(raw.params)), policySha256: "e".repeat(64), reviewKey: "f".repeat(64),
      workerPid: f.pipe.pid, budget: 8 * 1024 ** 3, epoch: f.source.registry.activeRuntimeEpoch("brain"),
      mainPid: process.pid, mainSession: f.source.registry.inventorySession });
    const actual = await pending; expect(actual).toBeInstanceOf(ChatOutputRamAuthority);
    const old = await f.source.expectation.prepareReviewedBudgetIncrease();
    const selection = f.source.registry.selectActiveRuntime("brain", 1024 ** 3, 9 * 1024 ** 3);
    const review = f.source.registry.createOutputRamReview(actual, selection, "increase", 60); f.source.registry.publishOutputRamReview(review);
    const applied = f.supervisor.applyChatOutputRamReview(f.source.expectation, review, new AbortController().signal);
    await vi.waitFor(() => expect(f.pipe.stdin.write).toHaveBeenCalledTimes(3));
    const request = JSON.parse(f.pipe.stdin.write.mock.calls[2]![0]); expect(request.method).toBe("chat_output_review_ram");
    expect(Object.keys(request.params).sort()).toEqual(["brainId", "format", "reviewToken", "source", "storagePath", "version"]);
    f.pipe.reply(request.id, { format: "omni-chat-output-ram-review-ack", version: 1, brainId: "brain", kind: "increase",
      reviewToken: review.token, sourceSha256: review.body.sourceSha256, epoch: selection.epoch, budget: selection.selectedBytes });
    await applied; f.source.expectation.acceptReviewedBudgetEpoch(old, selection.epoch); f.source.registry.retireOutputRamReview(review);
    expect(backend).not.toHaveBeenCalled(); expect(f.pipe.kill).not.toHaveBeenCalled();
    await expect(f.supervisor.request("chat_output_review_ram", request.params)).rejects.toThrow(/generic request/);
    await expect(f.supervisor.request("chat_output_ram_source", raw.params)).rejects.toThrow(/generic request/);
    expect(f.pipe.stdin.write).toHaveBeenCalledTimes(3);
  });

  it("refuses copied selection/prototype grants and preserves a replaced signed row instead of deleting it", async () => {
    const f = await fixture(), actual = await authority(f), old = await f.source.expectation.prepareReviewedBudgetIncrease();
    const selection = f.source.registry.selectActiveRuntime("brain", 1024 ** 3, 9 * 1024 ** 3);
    expect(() => f.source.registry.createOutputRamReview(actual, { ...selection }, "increase", 60)).toThrow(/registry-issued/);
    const fake = Object.create(ChatOutputRamReview.prototype) as ChatOutputRamReview;
    expect(() => fake.parameters(f.source.expectation)).toThrow(/private row issuer/);
    const review = f.source.registry.createOutputRamReview(actual, selection, "increase", 60); f.source.registry.publishOutputRamReview(review);
    f.source.db.prepare("UPDATE chat_output_ram_reviews SET owner='different-brain' WHERE token=?").run(review.token);
    expect(() => f.source.registry.publishOutputRamReview(review)).toThrow(/different signed row/);
    expect(() => f.source.registry.retireOutputRamReview(review)).toThrow(/different signed row/);
    expect(f.source.db.prepare("SELECT owner FROM chat_output_ram_reviews WHERE token=?").get(review.token)!.owner).toBe("different-brain");
    f.source.db.prepare("UPDATE chat_output_ram_reviews SET owner='brain' WHERE token=?").run(review.token);
    f.source.registry.retireOutputRamReview(review); f.source.expectation.acceptReviewedBudgetEpoch(old, selection.epoch);
    expect(f.pipe.kill).not.toHaveBeenCalled();
  });
});
