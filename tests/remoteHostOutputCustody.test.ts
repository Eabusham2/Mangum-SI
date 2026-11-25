/** COMPONENT-ONLY: real HTTP/registry/Source/SQLite/shared leases with a
 * synthetic committed turn/process inventory and inert Worker/IPC endpoints.
 * No learned brain, native Electron, remote replay or public activation proof. */
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { DatabaseSync } from "node:sqlite";
import type { IpcMainInvokeEvent, WebContents } from "electron";
import { afterEach, describe, expect, it, vi } from "vitest";
import { IPC } from "../src/shared/ipc";
import type { ChatResult } from "../src/shared/types";
import { decodeRemoteHostValue } from "../src/shared/remoteHostCodec";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { AdmittedChatOutputReceive } from "../src/main/chatOutputReceive";
import { issueMainChatResultCustody } from "../src/main/chatOutputCustody";
import { RemoteHostRegistry } from "../src/main/remoteHostRegistry";
import { RemoteHostGateway, currentRemoteHostOutputInvocation, currentRemoteHostOutputForIpc } from "../src/main/remoteHostGateway";
import type { RemoteHostOutputInvocation } from "../src/main/remoteHostGateway";
import * as diskSpace from "../src/main/diskSpace";
import { chatReceiveFixture, transferChatFrames } from "./fixtures/chatOutputReceive";

const token = "component-only-bearer-0123456789abcdef0123456789";
const closes: Array<() => Promise<void>> = [];
afterEach(async () => { for (const close of closes.splice(0).reverse()) await close(); });
async function sourceFixture() {
  // Only these few-KiB files use the scoped micro-fixture threshold; the
  // production20-GiB policy and existing failed evidence remain unchanged.
  const disk = vi.spyOn(diskSpace, "adaptiveDiskReserve").mockReturnValue(1024 ** 3);
  closes.push(async () => { disk.mockRestore(); });
  const f = await chatReceiveFixture({ text: "€𐐀\\\n".repeat(384) });
  f.registry.observeSaved("brain", 1024 ** 3); f.registry.requireSynchronized();
  f.registry.setRuntimeResidencyCollector(async () => {
    await new Promise<void>(resolve => setTimeout(resolve, 2)); return (await f.measure()).residency;
  });
  const wire = f.build(), proof = await f.expectation.require(wire.delivery, wire.begin.requestId, "chat", f.child);
  const lease = await f.reserve(wire.body.length), receiver = new AdmittedChatOutputReceive(wire.begin, "9".repeat(32), lease, proof, () => undefined);
  const received = transferChatFrames(wire, receiver.receiveId, frame => receiver.consume(frame)) as { complete: true;
    result: { humanMessage: unknown; message: unknown; trace: unknown }; source: Parameters<typeof f.registry.reserveHostResultStorage>[0] };
  const storage = await f.registry.reserveHostResultStorage(received.source); await storage.publish();
  const result = { brain: { id: "brain", messages: [], traces: [], optional: undefined,
    literal: { $omniRemote: "undefined-v1", user: "literal value" } }, humanMessage: received.result.humanMessage,
    brainMessage: received.result.message, trace: received.result.trace, proposedActions: [], actionEvents: [] } as unknown as ChatResult;
  const engine = new EngineSupervisor({ appPath: f.root }); vi.spyOn(engine, "pidForBrain").mockReturnValue(f.child.pid);
  const ack = vi.spyOn(engine, "acknowledgeChatOutputDelivery").mockResolvedValue();
  vi.spyOn(engine, "endChatOutputReceive").mockImplementation(async actual => { expect(actual).toEqual(wire.delivery); await receiver.endAllocationPhase(); });
  const finished = vi.fn(async (_core, permit) => f.expectation.requireConfigurationApplication(wire.delivery, permit));
  const core = issueMainChatResultCustody({ source: received.source, rawWorkerResult: received.result, result, storage,
    expectation: f.expectation, engine, registry: f.registry, memoryReading: f.measure, finished });
  await core.acknowledgeWorker();
  closes.push(async () => { await storage.retireFailedCopy(); await receiver.endAllocationPhase(); await f.close(); });
  const recovery = { holdChatOutputForPresentation: vi.fn(() => { throw new Error("Unexpected resource recovery in tiny happy component."); }) };
  return { f, wire, result, core, ack, finished, recovery };
}
const metadata = { format: "omni-full-host", version: 1, protocolVersion: 1, appVersion: "2.0.0", hostName: "component only", capabilities: [] } as const;

describe("gated authenticated remote Core output", () => {
  it("joins the real registry/HTTP socket without fake desktop copies or rich replay JSON", async () => {
    const x = await sourceFixture(), registry = new RemoteHostRegistry();
    const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
    const ipc: Pick<import("electron").IpcMain, "handle" | "removeHandler"> = {
      handle: (channel, handler) => { handlers.set(channel, handler); }, removeHandler: channel => { handlers.delete(channel); }
    };
    registry.install(ipc);
    closes.push(async () => { registry.close(); });
    let scope!: RemoteHostOutputInvocation, bound!: IpcMainInvokeEvent;
    const host = {} as WebContents, other = {} as WebContents;
    const invokeHandler = vi.fn(async (event: IpcMainInvokeEvent) => {
      const actual = currentRemoteHostOutputForIpc(event)!;
      expect(actual).toBe(scope); expect(Object.isFrozen(actual)).toBe(true);
      expect(currentRemoteHostOutputForIpc({ ...event })).toBeUndefined();
      expect(actual.omitHostStreamTarget(host)).toBe(true); expect(actual.omitHostStreamTarget(other)).toBe(false);
      return actual.publish(event, x.result, x.recovery);
    });
    // Captured registry callback is inert; no real IPC/Controller/brain starts.
    ipc.handle(IPC.chat.send, invokeHandler);
    const gateway = new RemoteHostGateway({ token, temporaryRoot: join(x.f.root, "gateway"), metadata: { ...metadata, capabilities: [] },
      componentChatOutput: "bounded-live-no-replay-v1", checkDisk: async () => undefined,
      protocol: async () => new Response(null, { status: 404 }), invoke: async (channel, args) => {
        scope = currentRemoteHostOutputInvocation()!; expect(scope).toBeTruthy();
        bound = { sender: host, senderFrame: {} } as IpcMainInvokeEvent;
        scope.bindHostDispatch(bound, channel, args); return registry.invoke(bound, channel, args);
      } });
    closes.push(async () => { await gateway.close(); });
    const address = await gateway.start(), endpoint = `http://${address.host}:${address.port}/v1/call`;
    const input = { clientId: "client-a", requestId: "owned-chat", channel: IPC.chat.send, args: ["brain", "hello", "logical-turn"] };
    const body = JSON.stringify(input), originalBody = await readFile(String(x.f.db.prepare("SELECT path FROM host_chat_results").get()!.path));
    const stringify = JSON.stringify;
    const tripwire = vi.spyOn(JSON, "stringify").mockImplementation(((value: unknown, ...args: unknown[]) => {
      if (value === x.result || typeof value === "string" && value.length > 1024) throw new Error("Full result/text JSON materialization forbidden");
      return (stringify as (...args: unknown[]) => string)(value, ...args);
    }) as typeof JSON.stringify);
    try {
      const response = await fetch(endpoint, { method: "POST", headers: { authorization: `Bearer ${token}`, "content-type": "application/json" }, body });
      expect(response.status).toBe(200);
      const wire = await response.json() as { ok: boolean; value: unknown }, value = decodeRemoteHostValue(wire.value) as ChatResult;
      expect(wire.ok).toBe(true); expect(value.brainMessage.content).toBe(x.result.brainMessage.content);
      expect(Object.hasOwn(value.brain, "optional")).toBe(true); expect((value.brain as unknown as { optional?: unknown }).optional).toBeUndefined();
      expect((value.brain as unknown as { literal: unknown }).literal).toEqual({ $omniRemote: "undefined-v1", user: "literal value" });
      await vi.waitFor(() => expect(x.finished).toHaveBeenCalledOnce());
      expect(x.ack).toHaveBeenCalledOnce(); expect(x.recovery.holdChatOutputForPresentation).not.toHaveBeenCalled();
      expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
      expect((await readFile(String(x.f.db.prepare("SELECT path FROM host_chat_results").get()!.path))).equals(originalBody)).toBe(true);
      const repeat = await fetch(endpoint, { method: "POST", headers: { authorization: `Bearer ${token}`, "content-type": "application/json" }, body });
      expect(await repeat.json()).toMatchObject({ ok: false, error: expect.stringMatching(/not a retained remote replay/) });
      expect(invokeHandler).toHaveBeenCalledOnce();
      const receipts = new DatabaseSync(join(x.f.root, "gateway", "requests.sqlite3"), { readOnly: true });
      try { expect(String(receipts.prepare("SELECT payload FROM receipts").get()!.payload)).not.toContain(x.result.brainMessage.content); }
      finally { receipts.close(); }
      expect(currentRemoteHostOutputInvocation()).toBeUndefined(); expect(currentRemoteHostOutputForIpc(bound)).toBeUndefined();
      await expect(scope.publish(bound, x.result, x.recovery)).rejects.toThrow(/authenticated request|outside/);
    } finally { tripwire.mockRestore(); }
  });

  it("keeps production/default scopes off despite JSON flags or post-construction option mutation", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-remote-default-component-"));
    closes.push(async () => { await rm(root, { recursive: true, force: true }); });
    const invoke = vi.fn(async (_channel: string, args: unknown[]) => {
      expect(currentRemoteHostOutputInvocation()).toBeUndefined(); return { echoed: args };
    });
    const options: ConstructorParameters<typeof RemoteHostGateway>[0] = { token, temporaryRoot: root, invoke,
      metadata: { ...metadata, capabilities: [] }, checkDisk: async () => undefined, protocol: async () => new Response() };
    const gateway = new RemoteHostGateway(options); closes.push(async () => { await gateway.close(); });
    // The actual trusted-constructor choice is pinned, not a mutable options
    // bag or anything supplied by the remote request after construction.
    options.componentChatOutput = "bounded-live-no-replay-v1";
    const address = await gateway.start(), endpoint = `http://${address.host}:${address.port}/v1/call`;
    const body = JSON.stringify({ clientId: "client-a", requestId: "plain-default", channel: IPC.chat.send,
      args: ["brain", "hello", "logical-turn", { remote: true, componentChatOutput: "bounded-live-no-replay-v1" }] });
    const rejected = await fetch(endpoint, { method: "POST", headers: { authorization: "Bearer wrong", "content-type": "application/json" }, body });
    expect(rejected.status).toBe(401); expect(invoke).not.toHaveBeenCalled();
    const response = await fetch(endpoint, { method: "POST", headers: { authorization: `Bearer ${token}`, "content-type": "application/json" }, body });
    expect(response.status).toBe(200); expect(await response.json()).toMatchObject({ ok: true,
      value: { echoed: ["brain", "hello", "logical-turn", { remote: true, componentChatOutput: "bounded-live-no-replay-v1" }] } });
    expect(invoke).toHaveBeenCalledOnce(); expect(currentRemoteHostOutputInvocation()).toBeUndefined();
  });
});
