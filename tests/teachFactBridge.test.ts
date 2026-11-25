/** Native bridge/control components only. Brain documents, summaries and pipe
 * replies are synthetic DATA; no brain, Python process or training is run. */
import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { createHash, webcrypto } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { runInNewContext } from "node:vm";
import { build } from "esbuild";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { registerTeachingIpc } from "../src/main/teachingIpc";
import { normalizeTeachFactRequest, checkedTeachFactReceipt } from "../src/main/teachFactContract";
import { validateShortFact, type TeachFactRequest, type TeachFactReceipt, type TeachingApi } from "../src/shared/teaching";
import { BrainService } from "../src/main/brainService";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import { EngineSupervisor, ENGINE_REQUEST_NO_DEADLINE, BackgroundRequestDeferredError } from "../src/main/engineSupervisor";
import { IPC } from "../src/shared/ipc";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

const request: TeachFactRequest = { brainId: "inert-teach-brain", requestId: "inert-fact-request", text: "A complete short fact 🌌\n" };
const hash = (text: string) => createHash("sha256").update(text, "utf8").digest("hex");
function receipt(value = request): TeachFactReceipt {
  const tokenCount = Buffer.byteLength(value.text, "utf8") + 2;
  return { format: "omni-teach-fact-receipt", version: 1, brainId: value.brainId, requestId: value.requestId,
    contentSha256: hash(value.text), characters: Array.from(value.text).length, tokenCount,
    context: { beforeTokens: 10, afterTokens: 10 + tokenCount, capacityTokens: 4096 },
    learning: { policy: "experience", parameterSteps: 1 }, committed: true };
}
function deferred() {
  let release!: () => void;
  const promise = new Promise<void>(resolvePromise => { release = resolvePromise; });
  return { promise, release };
}
function ipcFixture() {
  const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
  const ipc = { handle: (channel: string, handler: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => handlers.set(channel, handler),
    removeHandler: (channel: string) => { handlers.delete(channel); } } as Pick<IpcMain, "handle" | "removeHandler">;
  const result = { brain: { id: request.brainId } as BrainDocument, receipt: receipt() };
  const service = { teachFact: vi.fn(async (_value: TeachFactRequest) => result) };
  const trust = vi.fn(), event = { sender: { id: 9 } } as IpcMainInvokeEvent;
  const dispose = registerTeachingIpc({ ipc, requireTrustedSender: trust, service });
  return { handlers, service, trust, event, dispose, result };
}

describe("short fact validation and trusted IPC", () => {
  it("preserves complete text, accepts 500 Unicode characters and points longer input to Learn", () => {
    const text = "🌌".repeat(500);
    expect(text.length).toBe(1000); expect(validateShortFact(text)).toBe(text);
    expect(validateShortFact(request.text)).toBe(request.text);
    expect(() => validateShortFact(text + "x")).toThrow(/Use Learn instead/);
    for (const text of ["", " \r\n\t", "NUL\0", "\ud800", "\udfff"])
      expect(() => validateShortFact(text)).toThrow();
  });
  it("rejects untrusted senders and exact-schema violations before any teaching effect", async () => {
    const f = ipcFixture(), invoke = f.handlers.get(IPC.teaching.teach)!;
    f.trust.mockImplementationOnce(() => { throw new Error("untrusted renderer"); });
    expect(() => invoke(f.event, request)).toThrow("untrusted renderer");
    for (const args of [[], [request, request], [{}], [{ ...request, text: "x".repeat(501) }],
      [{ ...request, brainId: "../outside" }], [{ ...request, requestId: "bad/id" }],
      [{ ...request, storagePath: "/not-a-grant" }], [{ ...request, evict: true }], [{ ...request, contextTokens: 10_000 }]])
      expect(() => invoke(f.event, ...args)).toThrow();
    expect(f.service.teachFact).not.toHaveBeenCalled();
    await expect(invoke(f.event, request)).resolves.toBe(f.result);
    expect(f.service.teachFact).toHaveBeenCalledExactlyOnceWith(request);
    f.dispose(); expect(f.handlers.size).toBe(0);
  });
  it("accepts only a complete matching native context-and-weight receipt", () => {
    expect(checkedTeachFactReceipt(receipt(), request)).toEqual(receipt());
    const patches = [{ committed: false }, { brainId: "another-brain" }, { requestId: "another-request" },
      { contentSha256: "0".repeat(64) }, { characters: 999 }, { tokenCount: 0 },
      { context: { ...receipt().context, afterTokens: receipt().context.beforeTokens } },
      { context: { ...receipt().context, capacityTokens: receipt().context.afterTokens - 1 } },
      { context: { ...receipt().context, capacityTokens: receipt().context.afterTokens } },
      { tokenCount: 2, context: { beforeTokens: 10, afterTokens: 12, capacityTokens: 4096 } },
      { learning: { policy: "encode", parameterSteps: 1 } }, { learning: { policy: "pretrain", parameterSteps: 1 } },
      { learning: { policy: "experience", parameterSteps: 0 } }];
    for (const patch of patches) expect(() => checkedTeachFactReceipt({ ...receipt(), ...patch }, request)).toThrow();
    expect(() => normalizeTeachFactRequest({ ...request, text: null })).toThrow();
  });
});

let preload: string;
beforeAll(async () => {
  const bundle = await build({ entryPoints: [resolve("src/preload/index.ts")], bundle: true, write: false,
    platform: "browser", format: "cjs", target: "es2022", external: ["electron"], metafile: true, logLevel: "silent" });
  expect([...new Set(Object.values(bundle.metafile!.outputs).flatMap(value => value.imports.filter(item => item.external).map(item => item.path)))])
    .toEqual(["electron"]);
  preload = bundle.outputFiles![0]!.text;
});

it("connects the shipped typed preload without eager teaching, raw IPC exposure or subframe authority", async () => {
  const f = ipcFixture(), exposed: Record<string, unknown> = {};
  const invoke = vi.fn(async (channel: string, ...args: unknown[]) => f.handlers.get(channel)!(f.event, ...args));
  const electron = { contextBridge: { exposeInMainWorld: (name: string, api: unknown) => { exposed[name] = api; } },
    ipcRenderer: { invoke, on: vi.fn(), removeListener: vi.fn(), send: vi.fn() }, webUtils: { getPathForFile: vi.fn(() => "") } };
  const browser = { navigator: { geolocation: { watchPosition: vi.fn(), clearWatch: vi.fn() } },
    window: { addEventListener: vi.fn() }, console: { error: vi.fn(), warn: vi.fn() }, crypto: webcrypto };
  const requireModule = vi.fn((name: string) => { if (name !== "electron") throw new Error("Unexpected sandbox import"); return electron; });
  runInNewContext(preload, { ...browser, require: requireModule, process: { isMainFrame: true, argv: [] } }, { timeout: 1000 });
  expect(invoke).not.toHaveBeenCalled();
  const api = exposed.omni as { teaching: TeachingApi };
  await expect(api.teaching.teach(request)).resolves.toEqual(f.result);
  expect(invoke.mock.calls).toEqual([[IPC.teaching.teach, request]]);
  for (const key of ["require", "ipcRenderer", "contextBridge", "process", "fs"]) expect(Object.hasOwn(api, key)).toBe(false);
  delete exposed.omni;
  runInNewContext(preload, { ...browser, require: requireModule, process: { isMainFrame: false, argv: [] } }, { timeout: 1000 });
  expect(exposed).toEqual({}); expect(f.service.teachFact).toHaveBeenCalledOnce();
  const startup = await readFile(resolve("src/main/index.ts"), "utf8");
  expect(startup).toContain("registerTeachingIpc({ ipc: ipcMain, requireTrustedSender, service })");
  f.dispose();
});

function serviceFixture() {
  let loaded = true;
  let brain = { id: request.brainId, readiness: { state: "ready" }, config: { ...DEFAULT_CONFIG }, trainingSources: [], journal: [],
    messages: [{ id: "kept", role: "human", content: "Existing chat stays intact", createdAt: "2026-11-08T00:00:00Z" }],
    counters: { plasticityEvents: 5, inferenceCount: 3, consolidationCycles: 0 } } as unknown as BrainDocument;
  const repository = { get: vi.fn(async () => brain), brainDirectory: vi.fn(() => "/inert-owned-teach-fixture"),
    save: vi.fn(async (value: BrainDocument) => { brain = value; return value; }) };
  const requireLoaded = vi.fn(() => { if (!loaded) throw new Error("Explicit Load required"); });
  const teach = vi.fn(async (params: Record<string, unknown>, _signal?: AbortSignal, before?: () => void) => {
    before?.(); return { brainId: request.brainId, teachFactReceipt: receipt(params as unknown as TeachFactRequest),
      source: { learned_ideas: 1, parameter_update_steps: 1 } };
  });
  const service = Object.create(BrainService.prototype) as BrainService;
  const requestWorker = vi.fn(() => { throw new Error("Generic request must not start a Teach worker"); });
  Object.assign(service, { repository, engine: { teachFact: teach, request: requestWorker }, pendingChatOutputs: new Map(), requireInstanceLoaded: requireLoaded,
    preflightStart: vi.fn(() => { throw new Error("No hidden Load"); }) });
  return { service, repository, teach, requestWorker, requireLoaded, brain: () => brain,
    loaded: (value: boolean) => { loaded = value; } };
}

describe("Main Teach writer and receipts (fake worker)", () => {
  it("does not mutate through an original reply whose delivery is still retained", async () => {
    const f = serviceFixture();
    Object.assign(f.service, { pendingChatOutputs: new Map([[request.brainId, { original: true }]]) });
    await expect(f.service.teachFact(request)).rejects.toThrow(/recover the retained reply/);
    expect(f.teach).not.toHaveBeenCalled(); expect(f.repository.save).not.toHaveBeenCalled();
  });
  it("waits for the current writer, rechecks Load, and never preflights or sends a synthetic chat", async () => {
    const f = serviceFixture(), gate = deferred(), entered = deferred();
    const held = withBrainWrite(f.repository as never, request.brainId, async () => { entered.release(); await gate.promise; });
    await entered.promise;
    const pending = f.service.teachFact(request);
    expect(f.teach).not.toHaveBeenCalled();
    f.loaded(false); gate.release(); await held;
    await expect(pending).rejects.toThrow("Explicit Load required");
    expect(f.teach).not.toHaveBeenCalled(); expect(f.repository.save).not.toHaveBeenCalled();
    expect(f.requestWorker).not.toHaveBeenCalled(); expect(f.service.preflightStart).not.toHaveBeenCalled();
  });
  it("uses the native current-context receipt rather than treating configured capacity as remaining space", async () => {
    const f = serviceFixture(), value = { ...request, text: "🌌".repeat(500) };
    const messages = structuredClone(f.brain().messages);
    const result = await f.service.teachFact(value);
    expect(result.receipt).toEqual(receipt(value)); expect(result.receipt.context.afterTokens).toBeGreaterThan(DEFAULT_CONFIG.contextWindowTokens);
    expect(result.brain.messages).toEqual(messages);
    expect(result.brain.trainingSources).toEqual([expect.objectContaining({ id: expect.any(String), contentHash: hash(value.text),
      rawTextRetained: false, learnedParameterSteps: 1 })]);
    expect(f.teach).toHaveBeenCalledWith({ ...value, storagePath: "/inert-owned-teach-fixture" }, undefined, expect.any(Function));
    expect(f.requestWorker).not.toHaveBeenCalled(); expect(f.service.preflightStart).not.toHaveBeenCalled();
  });
  it("propagates native no-room rejection without saving, evicting, truncating or substituting Learn", async () => {
    const f = serviceFixture();
    const original = structuredClone(f.brain());
    f.teach.mockRejectedValueOnce(new Error("This fact exceeds available current context. Use Learn instead."));
    await expect(f.service.teachFact(request)).rejects.toThrow(/Use Learn instead/);
    expect(f.brain()).toEqual(original); expect(f.repository.save).not.toHaveBeenCalled(); expect(f.requestWorker).not.toHaveBeenCalled();
  });
  it("rejects incomplete/foreign native evidence before host receipts and keeps repeat ACKs idempotent", async () => {
    const f = serviceFixture();
    f.teach.mockResolvedValueOnce({ brainId: "foreign", teachFactReceipt: receipt(), source: { learned_ideas: 1, parameter_update_steps: 1 } });
    await expect(f.service.teachFact(request)).rejects.toThrow(/another brain/); expect(f.repository.save).not.toHaveBeenCalled();
    f.teach.mockResolvedValueOnce({ brainId: request.brainId, teachFactReceipt: { ...receipt(), committed: false } as unknown as TeachFactReceipt,
      source: { learned_ideas: 1, parameter_update_steps: 1 } });
    await expect(f.service.teachFact(request)).rejects.toThrow(/complete matching/); expect(f.repository.save).not.toHaveBeenCalled();
    await f.service.teachFact(request); await f.service.teachFact(request);
    expect(f.brain().trainingSources).toHaveLength(1); expect(f.brain().journal).toHaveLength(1);
  });
  it("rejects invalid/unfinished requests before native work and rechecks a late Unload before dispatch", async () => {
    const f = serviceFixture();
    await expect(f.service.teachFact({ ...request, text: "x".repeat(501) })).rejects.toThrow(/Use Learn instead/);
    expect(f.requireLoaded).not.toHaveBeenCalled(); expect(f.teach).not.toHaveBeenCalled();
    f.brain().readiness.state = "initializing";
    await expect(f.service.teachFact(request)).rejects.toThrow(/Finish initial learning/); expect(f.teach).not.toHaveBeenCalled();
    f.brain().readiness.state = "ready";
    f.teach.mockImplementationOnce(async (_params, _signal, before) => { f.loaded(false); before?.(); throw new Error("unreachable native write"); });
    await expect(f.service.teachFact(request)).rejects.toThrow("Explicit Load required"); expect(f.repository.save).not.toHaveBeenCalled();
  });
});

function supervisorFixture() {
  const host = Object.create(EngineSupervisor.prototype) as EngineSupervisor;
  const state = host as unknown as Record<string, unknown>, gate = deferred();
  const child = { killed: false, exitCode: null, stdin: { writable: true } }, release = vi.fn();
  const start = vi.fn(() => { throw new Error("No implicit Start"); }), claim = vi.fn(() => { throw new Error("No foreground replacement"); });
  const reservation = { controller: new AbortController(), dispatched: false, beforeDispatch: undefined as (() => void) | undefined };
  const create = vi.fn((_method: string, _params: Record<string, unknown>, _priority: string, _signal: AbortSignal | undefined,
    context: { beforeDispatch?: () => void }) => { reservation.beforeDispatch = context.beforeDispatch; return reservation; });
  const raw = vi.fn(async () => ({ teachFactReceipt: receipt() }));
  Object.assign(state, { child, workerRole: "neural", requestReservations: new Set([{ cancelled: false }]), start, claimForegroundWorker: claim,
    createRequestReservation: create, reserveRequestTurn: vi.fn(() => ({ ready: gate.promise, release })),
    instanceDispatchHeld: vi.fn(() => false), prepareTrustedBackendParameters: vi.fn((_method, params) => params),
    transitionActivity: vi.fn(), finishRequestReservation: vi.fn(), rawRequest: raw });
  return { host, state, child, gate, release, start, claim, create, raw, reservation };
}

describe("warm-only Teach supervisor routing", () => {
  it("refuses a missing child without starting or claiming another worker", async () => {
    const f = supervisorFixture(); f.state.child = undefined;
    await expect(f.host.teachFact(request as unknown as Record<string, unknown>)).rejects.toThrow(/explicitly loaded existing/);
    expect(f.start).not.toHaveBeenCalled(); expect(f.claim).not.toHaveBeenCalled(); expect(f.create).not.toHaveBeenCalled(); expect(f.raw).not.toHaveBeenCalled();
  });
  it("queues foreground Teach despite a preceding reservation and checks Main ownership only at its real turn", async () => {
    const f = supervisorFixture(), current = vi.fn();
    const pending = f.host.teachFact({ ...request, storagePath: "/owned/fixture" }, undefined, current);
    expect(f.create.mock.calls[0]![2]).toBe("foreground");
    expect(f.create.mock.calls[0]![4]).toMatchObject({ owner: "training", brainId: request.brainId });
    expect(current).not.toHaveBeenCalled(); expect(f.raw).not.toHaveBeenCalled();
    f.gate.release(); await expect(pending).resolves.toEqual({ teachFactReceipt: receipt() });
    expect(current).toHaveBeenCalledOnce();
    expect(f.raw).toHaveBeenCalledWith("teach_fact", { ...request, storagePath: "/owned/fixture" }, ENGINE_REQUEST_NO_DEADLINE, f.reservation.controller.signal);
    expect(f.release).toHaveBeenCalledOnce(); expect(f.start).not.toHaveBeenCalled(); expect(f.claim).not.toHaveBeenCalled();
  });
  it("preserves the existing background defer for optional App observations", async () => {
    const f = supervisorFixture();
    await expect(f.host.appObservationFrontier(request.brainId, "/owned/fixture")).rejects.toBeInstanceOf(BackgroundRequestDeferredError);
    expect(f.create).not.toHaveBeenCalled(); expect(f.raw).not.toHaveBeenCalled(); expect(f.start).not.toHaveBeenCalled();
  });
  it("rejects a changed child or revoked admission before writing and always releases its serial slot", async () => {
    const queued = supervisorFixture(), guard = vi.fn();
    const pending = queued.host.teachFact({ ...request }, undefined, guard);
    queued.state.child = { ...queued.child }; queued.gate.release();
    await expect(pending).rejects.toThrow(/no replacement was started/);
    expect(guard).not.toHaveBeenCalled(); expect(queued.raw).not.toHaveBeenCalled(); expect(queued.release).toHaveBeenCalledOnce();
    const revoked = supervisorFixture();
    const denied = revoked.host.teachFact({ ...request }, undefined, () => { throw new Error("Main Load grant revoked"); });
    revoked.gate.release(); await expect(denied).rejects.toThrow("Main Load grant revoked");
    expect(revoked.raw).not.toHaveBeenCalled(); expect(revoked.release).toHaveBeenCalledOnce(); expect(revoked.start).not.toHaveBeenCalled();
  });
  it("drains cooperative cancellation to the real ACK without killing or replacing its warm pipe", async () => {
    // Supervisor construction allocates host maps only. Its process-start
    // method is forbidden below and its sole pipe is an inert JS object.
    const host = new EngineSupervisor({ appPath: "/inert-teach-pipe" });
    const state = host as unknown as Record<string, unknown>, requests: Array<{ id: string; method: string }> = [];
    const start = vi.fn(() => { throw new Error("No Python process"); }), terminate = vi.fn(), signal = vi.fn(() => true);
    const child = { killed: false, exitCode: null, stdin: { writable: true,
      write(line: string, callback: (error?: Error | null) => void) { requests.push(JSON.parse(line)); callback(null); return true; } } };
    Object.assign(state, { child, start, terminateChild: terminate, signalCooperativeCancellation: signal });
    const control = new AbortController();
    const raw = host as unknown as { rawRequest(method: string, params: object, timeout: number, signal: AbortSignal): Promise<unknown>; consumeLine(line: string): void };
    const pending = raw.rawRequest("teach_fact", { ...request }, ENGINE_REQUEST_NO_DEADLINE, control.signal);
    control.abort(); expect(signal).toHaveBeenCalledExactlyOnceWith(child);
    raw.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: requests[0]!.id, result: { teachFactReceipt: receipt() } }));
    await expect(pending).resolves.toEqual({ teachFactReceipt: receipt() });
    expect(terminate).not.toHaveBeenCalled(); expect(start).not.toHaveBeenCalled(); expect(state.child).toBe(child);
  });
});
