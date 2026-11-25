/** Actual Main map/registry/Supervisor over controlled pipes. These checks
 * qualify the lexical transport seam, not a saved-file/Worker/model restore. */
import { EventEmitter } from "node:events";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { mkdtemp, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { issueChatOutputReceiveExpectation, type ChatOutputTurnOwner } from "../src/main/chatOutputCustody";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import type { ChatOutputSavedOriginOwnerContext } from "../src/main/chatOutputSavedOrigin";

type WireRequest = { id: string; method: string; params: Record<string, unknown> };
class Pipe extends EventEmitter {
  readonly pid = process.pid + 10000; killed = false; exitCode: number | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  inspect?: (request: WireRequest) => void;
  readonly stdin = { writable: true, write: vi.fn((line: string, callback?: (error?: Error) => void) => {
    const request = JSON.parse(line) as WireRequest;
    this.inspect?.(request); callback?.();
    queueMicrotask(() => this.stdout.emit("data", JSON.stringify({ jsonrpc: "2.0", id: request.id, result: { inert: true } }) + "\n"));
    return true;
  }) };
}
const cleanups: Array<() => Promise<void>> = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); });
async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-saved-origin-dispatch-")));
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
  registry.selectActiveRuntime("brain", 1024 ** 3, 8 * 1024 ** 3);
  const worker = new Pipe(), child = worker as unknown as ChildProcessWithoutNullStreams;
  const owner: ChatOutputTurnOwner = { brainId: "brain", turnId: "logical-turn", inputSha256: "a".repeat(64) };
  const owners = new Map([["actual-main-owner", owner]]);
  const expectation = issueChatOutputReceiveExpectation({ owner, owners, ownerKey: "actual-main-owner",
    originalMethod: "resume_chat", brainDirectory: join(root, "brain"), registry,
    memoryReading: async () => { throw new Error("No file or source read is admitted by the transport seam."); } });
  const engine = new EngineSupervisor({ appPath: root });
  (engine as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(child);
  cleanups.push(async () => { worker.exitCode = 0; worker.emit("close", 0, null); registry.close(); await rm(root, { recursive: true, force: true }); });
  const request = () => (engine as unknown as { rawRequest(method: string, params: Record<string, unknown>, timeout: number,
    signal: undefined, control: boolean, idleId: undefined, expectation: ReturnType<typeof issueChatOutputReceiveExpectation>): Promise<unknown> })
    .rawRequest("resume_chat", { brainId: "brain", streamId: owner.turnId, checkpointId: "1".repeat(32) }, 0,
      undefined, false, undefined, expectation);
  return { root, registry, worker, child, owner, owners, expectation, engine, request };
}

describe("saved-origin actual Main dispatch seam", () => {
  it("issues one exact private context and rejects copied context, child, owner and epoch substitutions", async () => {
    const f = await fixture(); let context!: Readonly<ChatOutputSavedOriginOwnerContext>;
    f.worker.inspect = () => {
      context = f.expectation.savedOriginOwner(f.child);
      expect(Object.isFrozen(context)).toBe(true);
      expect(f.expectation.savedOriginOwner(f.child)).toBe(context);
      f.expectation.requireSavedOriginOwner(context, f.child);
      expect(() => f.expectation.requireSavedOriginOwner({ ...context }, f.child)).toThrow(/private Main context/);
      expect(() => f.expectation.requireSavedOriginOwner(context, { ...f.child } as ChildProcessWithoutNullStreams)).toThrow(/bound resume Worker/);
    };
    await expect(f.request()).resolves.toEqual({ inert: true });
    f.owners.set("actual-main-owner", { ...f.owner });
    expect(() => f.expectation.requireSavedOriginOwner(context, f.child)).toThrow(/actual Main turn/);
    f.owners.set("actual-main-owner", f.owner);
    Object.assign(f.owner, { turnId: "substituted-turn" });
    expect(() => f.expectation.requireSavedOriginOwner(context, f.child)).toThrow(/private Main context/);
    Object.assign(f.owner, { turnId: "logical-turn" });
    f.registry.selectActiveRuntime("brain", 2 * 1024 ** 3, 8 * 1024 ** 3);
    expect(() => f.expectation.requireSavedOriginOwner(context, f.child)).toThrow(/resource-epoch owner/);
  });

  it("allows the exact pending pre-write scope only and cannot reuse it after write or authorize an old raw ID", async () => {
    const f = await fixture(); let context!: Readonly<ChatOutputSavedOriginOwnerContext>, rawId = "";
    let late!: Promise<void>;
    f.worker.inspect = request => {
      rawId = request.id; context = f.expectation.savedOriginOwner(f.child);
      f.expectation.requireSavedOriginDispatch(context, rawId, request.method, f.child);
      expect(() => f.expectation.requireSavedOriginDispatch(context, "old-original-request", request.method, f.child)).toThrow(/current raw resume/);
      late = new Promise<void>((resolve, reject) => queueMicrotask(() => {
        try { expect(() => f.expectation.requireSavedOriginDispatch(context, rawId, request.method, f.child)).toThrow(/pending Main RPC dispatch/); resolve(); }
        catch (error) { reject(error); }
      }));
    };
    await f.request(); await late;
    expect(() => f.expectation.requireSavedOriginDispatch(context, rawId, "resume_chat", f.child)).toThrow(/synchronous Main RPC/);
    expect(() => f.expectation.requireBound({ format: "omni-chat-result-delivery", version: 1, brainId: "brain",
      originalRequestId: "old-original-request", originalMethod: "chat", turnId: f.owner.turnId,
      inputSha256: f.owner.inputSha256, executionId: null, parentSha256: "b".repeat(64),
      resultSha256: "c".repeat(64), turnReceiptSha256: "d".repeat(64) }, rawId)).toThrow(/originally dispatched source/);
    expect(f.worker.stdin.write).toHaveBeenCalledOnce();
  });

  it("retires only the failed transport registration when the synchronous pre-write boundary refuses", async () => {
    const f = await fixture(); let context!: Readonly<ChatOutputSavedOriginOwnerContext>;
    f.worker.inspect = request => {
      context = f.expectation.savedOriginOwner(f.child);
      f.expectation.requireSavedOriginDispatch(context, request.id, request.method, f.child);
      throw new Error("inert pre-write source refusal");
    };
    await expect(f.request()).rejects.toThrow("inert pre-write source refusal");
    expect((f.engine as unknown as { pending: Map<string, unknown> }).pending.size).toBe(0);
    expect(f.owners.get("actual-main-owner")).toBe(f.owner);
    f.expectation.requireSavedOriginOwner(context, f.child);
    expect(f.worker.stdin.write).toHaveBeenCalledOnce();
  });
});
