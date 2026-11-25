/** File/Store-metadata/actual-registry proof with synthetic OS readings and
 * controlled child identity. No model, tensor payload, Worker restore or app
 * completion proof. The tiny temporary artifacts use no production disk bypass.
 */
import { link, mkdir, mkdtemp, readFile, rename, symlink, writeFile, type FileHandle } from "node:fs/promises";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { EventEmitter } from "node:events";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { afterEach, describe, expect, it, vi } from "vitest";
import { chatCanonical as canonical, chatHash as hash, chatReceiveFixture } from "./fixtures/chatOutputReceive";
import { issueChatOutputReceiveExpectation, type ChatOutputTurnOwner } from "../src/main/chatOutputCustody";
import { ChatOutputSavedOrigin, issueChatOutputSavedOrigin } from "../src/main/chatOutputSavedOrigin";
import { EngineSupervisor, EngineRequestError } from "../src/main/engineSupervisor";
import { CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE, type ChatOutputSavedOriginAttempt,
  type ChatOutputSavedOriginRefusal } from "../src/shared/chatOutputSavedOrigin";

type Row = Record<string, any>;
type OriginRequest = { id: string; method: string; params: Row };
const ioFault = vi.hoisted(() => ({ opened: undefined as ((path: string, handle: FileHandle) => Promise<void>) | undefined }));
vi.mock("node:fs/promises", async original => {
  const actual = await original<typeof import("node:fs/promises")>();
  return { ...actual, open: async (...args: Parameters<typeof actual.open>) => {
    const handle = await actual.open(...args); await ioFault.opened?.(String(args[0]), handle); return handle;
  } };
});
const fixtures: Array<{ source: Awaited<ReturnType<typeof chatReceiveFixture>> }> = [];
afterEach(async () => { ioFault.opened = undefined; vi.restoreAllMocks(); for (const f of fixtures.splice(0).reverse()) await f.source.close(); });
const encoded = (value: any): any => value && typeof value === "object" && !Array.isArray(value)
  ? value.kind === "tensor" ? value : { kind: "map", entries: Object.entries(value).map(([name, child]) => [name, encoded(child)]) }
  : Array.isArray(value) ? { kind: "list", items: value.map(encoded) } : value;
const tree = (value: any): any => value === null ? ["n"] : Array.isArray(value) ? ["l", value.map(tree)] :
  typeof value === "object" ? ["d", Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([name, child]) => [name, tree(child)])] :
    typeof value === "number" ? Number.isInteger(value) ? ["i", String(value)] : ["f", value] : [typeof value === "string" ? "s" : "b", value];
const pointer = (owner: string, character: string) => ({ format: "omni-ultra-state-pointer", version: 1, owner,
  generation: "gen-" + character.repeat(32), revision: 9, manifestSha256: character.repeat(64) });
function countNodes(node: any): number {
  return 1 + (node[0] === "d" ? node[1].reduce((sum: number, pair: any) => sum + countNodes(pair[1]), 0) :
    ["l", "t"].includes(node[0]) ? node[1].reduce((sum: number, child: any) => sum + countNodes(child), 0) : 0);
}
class OriginPipe extends EventEmitter {
  readonly pid = process.pid + 10000; killed = false; exitCode: number | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  inspect?: (request: OriginRequest) => void;
  readonly stdin = { writable: true, write: vi.fn((line: string, callback?: (error?: Error) => void) => {
    this.inspect?.(JSON.parse(line)); callback?.(); return true;
  }) };
}
async function fixture(options: { inherited?: boolean; floatMetadata?: boolean; floatPublicationCounter?: boolean;
  transport?: boolean; providedChild?: ChildProcessWithoutNullStreams } = {}) {
  const worker = options.transport && !options.providedChild ? new OriginPipe() : undefined;
  const child = options.providedChild ?? worker as unknown as ChildProcessWithoutNullStreams | undefined;
  const source = await chatReceiveFixture({ bind: false, ...(child ? { child } : {}) });
  const engine = join(source.brainDirectory, "engine");
  const owner: ChatOutputTurnOwner = { ...source.owner, ...(options.inherited ? { inheritedExecutionId: "d".repeat(64) } : {}) };
  const owners = new Map([["saved-origin-owner", owner]]);
  const expectation = issueChatOutputReceiveExpectation({ owner, owners, ownerKey: "saved-origin-owner", brainDirectory: source.brainDirectory,
    registry: source.registry, memoryReading: source.measure, originalMethod: options.inherited ? "resume_inherited_chat" : "resume_chat" });
  if (!options.transport) expectation.bindRequest("fresh-resume-rpc", options.inherited ? "resume_inherited_chat" : "resume_chat", source.child);
  const native = { format: "omni-ultra-native-neural-component", version: 1, pointer: pointer("brain-ultra:" + hash("native-owner"), "1") };
  const memory = { format: "omni-ultra-native-memory-component", version: 1, pointer: pointer("native-memory-owner", "2"),
    counts: { neurons: 0, assemblies: 0, synapses: 0 } };
  const history = { count: 0, highWaterId: 0, allocationSequence: 0, rowSha256: "0".repeat(64) };
  const binding = { format: "omni-ultra-ingestion-generation-binding", version: 1, neural: native, memory,
    parameterChecksum: "b".repeat(64), replay: history, working: history };
  const executionBinding = { brainId: owner.brainId, turnId: owner.turnId, mutable: native, substrate: memory,
    coreSha256: binding.parameterChecksum, attentionEpoch: 0 };
  const publication = { brainId: owner.brainId, originalRequestId: "old-publication-rpc", originalMethod: "chat",
    turnId: owner.turnId, inputSha256: owner.inputSha256, executionId: null, lastStreamSequence: 4,
    outputTokens: 1, publishedText: "  original𐐀€\n\t" };
  const checkpoint = "3".repeat(32), generated = { kind: "tensor", file: "t-0.safetensors" };
  const cursor = { kind: "native-chat-finalization-v1", fields: encoded({ format: "omni-native-chat-finalization", version: 1,
    brainId: owner.brainId, turnId: owner.turnId, inputSha256: owner.inputSha256, generated, inputLength: 2, emissionStart: 3,
    metadata: {}, publication }) };
  const capsule = { format: "omni-native-execution-checkpoint", version: 3, ultraNative: true, brainId: owner.brainId,
    checkpointId: checkpoint, status: "suspended", phase: "reply-finalization", binding: executionBinding, bindingId: hash(canonical(executionBinding)),
    frontier: { checkpointId: checkpoint, turnId: owner.turnId, inputSha256: owner.inputSha256, lastStreamSequence: 4,
      sampledTokens: 2, publishedTokens: 1, phase: "native-chat-finalization-boundary", exactSupportedResume: true },
    minimumContextTokens: 2, journal: {}, backend: "cpu", ultraRuntimeCompatibility: {},
    neuralState: { format: "omni-ultra-execution-neural-binding", version: 1, neural: native, memory, parameterChecksum: binding.parameterChecksum },
    files: { "t-0.safetensors": { sha256: "e".repeat(64), bytes: 32, dtype: "torch.int64", shape: [1, 4], device: "cpu" } },
    worker: { brainId: owner.brainId, turnId: owner.turnId, lastStreamSequence: 4, publishedText: publication.publishedText, actions: [] },
    presentation: { input: "retained literal input", publishedText: publication.publishedText, actions: [], inputReceipt: {} },
    payload: { kind: "map", entries: [["cursor", cursor], ["context", encoded({ turn_id: owner.turnId, input_sha256: owner.inputSha256,
      generated, clean: "retained literal input" })], ["continuation", encoded({
      format: "omni-chat-finalization-continuation", version: 1, phase: "reply-finalization", generationElapsedSeconds: 10.5 })],
    ["privateRngOwner", encoded({ format: "omni-ultra-private-execution-rng", version: 1, brainId: owner.brainId,
      sampler: "typed-native-cursor", host: "complete-native-parent" })],
    ["activityClock", encoded({ format: "omni-native-activity-clock", version: 1, elapsed: 12.5, paused: true })]] } };
  const render = (value: unknown) => canonical(value).replace('"origin_float":1,', '"origin_float":1.0,')
    .replace('["outputTokens",1]', options.floatPublicationCounter ? '["outputTokens",1.0]' : '["outputTokens",1]');
  const capsuleWire = render(capsule), capsuleSha = hash(capsuleWire), capsuleDirectory = join(engine, ".execution", checkpoint);
  await mkdir(capsuleDirectory, { recursive: true });
  const capsulePath = join(capsuleDirectory, `m-${capsuleSha}.json`); await writeFile(capsulePath, capsuleWire);
  const metadata: Row = { brain_id: owner.brainId, config: { hardware_tier: "ultra-workstation" }, mutable_state: native,
    substrate: { persistence: memory }, ultra_execution: capsule,
    activity_clock: { format: "omni-native-activity-clock", version: 1, elapsed: 12.5, paused: true },
    ...(options.inherited ? { ultra_connected: {} } : {}), ...(options.floatMetadata ? { origin_float: 1 } : {}) };
  const bodyWire = render(metadata);
  const hostOwner = "brain-ultra-complete:" + hash(owner.brainId), generation = "gen-" + "4".repeat(32);
  const hostState = { format: "omni-ultra-complete-brain-state", version: 1, brainId: owner.brainId, revision: 9,
    metadata, neural: native.pointer, memory: memory.pointer, binding, activity: null };
  const hostTree = tree(hostState);
  if (options.floatMetadata) {
    const metadataNode = hostTree[1].find((pair: any) => pair[0] === "metadata")[1];
    metadataNode[1].find((pair: any) => pair[0] === "origin_float")[1] = ["f", 1];
  }
  if (options.floatPublicationCounter) {
    const visit = (node: any): void => {
      if (node[0] === "d") for (const pair of node[1]) visit(pair[1]);
      else if (["l", "t"].includes(node[0])) {
        if (node[1].length === 2 && node[1][0][0] === "s" && node[1][0][1] === "outputTokens") node[1][1] = ["f", 1];
        else for (const child of node[1]) visit(child);
      }
    };
    visit(hostTree);
  }
  const hostManifest = { format: "omni-ultra-state", version: 1, owner: hostOwner, generation, revision: 9,
    tree: hostTree, nodeCount: countNodes(hostTree), payloadBytes: 0, blobs: [] };
  const hostWire = canonical(hostManifest).replace('["f",1]', '["f",1.0]'), hostSha = hash(hostWire);
  const hostDirectory = join(engine, "ultra-state", "host"), generationDirectory = join(hostDirectory, generation);
  await mkdir(join(generationDirectory, "blobs"), { recursive: true });
  await writeFile(join(hostDirectory, "OWNER.json"), canonical({ format: "omni-ultra-state-owner", version: 1, owner: hostOwner }));
  await writeFile(join(generationDirectory, "generation.json"), canonical({ format: "omni-ultra-state-generation", version: 1,
    owner: hostOwner, generation, revision: 9 }));
  const hostPath = join(generationDirectory, "manifest.json"); await writeFile(hostPath, hostWire);
  const parent = { format: "omni-ultra-complete-brain-state", version: 1,
    pointer: { ...pointer(hostOwner, "4"), manifestSha256: hostSha }, metadataSha256: hash(bodyWire) };
  const rootWire = render({ ...metadata, ultra_state: parent });
  await writeFile(source.parentPath, rootWire);
  const origins: ChatOutputSavedOrigin[] = [];
  source.track(async () => { for (const cap of origins.reverse()) await cap.close(); });
  const issue = () => { const cap = issueChatOutputSavedOrigin(expectation, source.child); origins.push(cap); return cap; };
  const result = { source, worker, owner, owners, expectation, issue, publication, checkpoint, capsulePath, hostPath, rootWire, hostWire,
    parent, capsuleSha, hostSha, engine };
  fixtures.push(result); return result;
}

/** NEW cases only. The Worker is deliberately synthetic; actual Main transport,
 * source descriptors, hash checks and registry leases are not mocked. */
async function savedOriginTransport(options: { params?: Row; onWrite?: (request: OriginRequest,
  expectation: ReturnType<typeof issueChatOutputReceiveExpectation>, child: ChildProcessWithoutNullStreams) => void } = {}) {
  const f = await fixture({ transport: true }), engine = new EngineSupervisor({ appPath: f.source.root });
  (engine as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(f.source.child);
  f.expectation.selectSavedOriginCheckpoint(f.checkpoint);
  let cap: ChatOutputSavedOrigin | undefined, request: OriginRequest | undefined, entered!: () => void;
  const written = new Promise<void>(resolve => { entered = resolve; }), bind = ChatOutputSavedOrigin.prototype.bindDispatch;
  const binding = vi.spyOn(ChatOutputSavedOrigin.prototype, "bindDispatch").mockImplementation(function (this: ChatOutputSavedOrigin, ...args) {
    bind.apply(this, args); cap = this;
    f.source.track(() => this.close());
  });
  f.worker!.inspect = value => { request = value; entered(); options.onWrite?.(value, f.expectation, f.source.child); };
  const pending = (engine as unknown as { rawRequest(method: string, params: Row, timeout: number, signal: undefined,
    control: boolean, idleId: undefined, expectation: typeof f.expectation): Promise<unknown> }).rawRequest("resume_chat",
    { brainId: f.owner.brainId, streamId: f.owner.turnId, checkpointId: f.checkpoint, ...options.params },
    0, undefined, false, undefined, f.expectation).catch((error: unknown) => error);
  const selectedBytes = { root: hash(f.rootWire), capsule: f.capsuleSha,
    conversation: hash(await readFile(join(f.engine, "conversation.sqlite3"))) };
  return { f, engine, written, pending, selectedBytes,
    cap: () => { if (!cap) throw new Error("Actual dispatch did not retain the real origin owner."); return cap; },
    request: () => { if (!request) throw new Error("Actual stdin did not receive the source attempt."); return request; },
    stopBindingCapture() { binding.mockRestore(); },
    refuse(code: number, data?: unknown) {
      f.worker!.stdout.emit("data", JSON.stringify({ jsonrpc: "2.0", id: request!.id,
        error: { code, message: "Synthetic Worker pre-finisher refusal", ...(data === undefined ? {} : { data }) } }) + "\n");
    },
    async requireSourceUnchanged() {
      expect(hash(await readFile(f.source.parentPath))).toBe(selectedBytes.root);
      expect(hash(await readFile(f.capsulePath))).toBe(selectedBytes.capsule);
      expect(hash(await readFile(join(f.engine, "conversation.sqlite3")))).toBe(selectedBytes.conversation);
    },
    async closePipe() { binding.mockRestore(); f.worker!.exitCode = 0; f.worker!.emit("close", 0, null); await pending; }
  };
}
function savedOriginRefusal(request: OriginRequest): ChatOutputSavedOriginRefusal {
  const attempt = request.params.savedOriginAttempt as ChatOutputSavedOriginAttempt;
  return { format: "omni-chat-saved-origin-refusal", version: 1, attemptNonce: attempt.attemptNonce,
    requestId: request.id, method: "resume_chat", brainId: attempt.brainId, checkpointId: attempt.checkpointId,
    sourceParentSha256: attempt.sourceParentSha256, manifestSha256: attempt.manifestSha256,
    stage: "before-source-and-finisher", cleanup: "settled" };
}

describe("isolated Main saved-finalization origin", () => {
  it("owns real FD/hash/registry metadata lifetime and preserves exact original9 without authorizing a fresh raw transport", async () => {
    const f = await fixture({ floatMetadata: true }), cap = f.issue();
    expect(() => cap.publication()).toThrow(/not authenticated/);
    await cap.prepare({ checkpointId: f.checkpoint });
    expect(cap.publication()).toEqual(f.publication);
    expect(Object.isFrozen(cap.publication())).toBe(true);
    expect(cap.sourceIdentity()).toEqual({ rootMetadataSha256: hash(f.rootWire), hostManifestSha256: f.hostSha, capsuleSha256: f.capsuleSha });
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBeGreaterThan(0);
    expect(() => cap.requireBound(f.expectation, "fresh-resume-rpc", "resume_chat", f.source.child)).toThrow(/privately dispatched/);
    expect(() => cap.bindDispatch("fresh-resume-rpc", "resume_chat", f.source.child)).toThrow(/synchronous Main RPC/);
    await expect(cap.prepare({ checkpointId: f.checkpoint })).rejects.toThrow(/reselect or rebaseline/);
    cap.require(); await cap.close();
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
    expect(() => cap.publication()).toThrow(/open issued/);
  });

  it("retains pre-dispatch root selection through admission and refuses callback substitution without rebaselining", async () => {
    const f = await fixture(), cap = f.issue(); let called = false;
    f.source.onReading(async () => { if (!called) { called = true; await writeFile(f.source.parentPath, f.rootWire + " "); } });
    await expect(cap.prepare()).rejects.toThrow(/file\/path changed/);
    f.source.onReading(); expect(called).toBe(true);
    await expect(cap.prepare()).rejects.toThrow(/reselect or rebaseline|file\/path changed/);
    await cap.close(); expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("refuses immutable host mutation during its own admission and keeps all earlier metadata leases until explicit close", async () => {
    const f = await fixture(), cap = f.issue(); let readings = 0;
    f.source.onReading(async () => { if (++readings === 4) await writeFile(f.hostPath, f.hostWire + " "); });
    await expect(cap.prepare()).rejects.toThrow(/file\/path changed/);
    f.source.onReading(); expect(readings).toBe(4);
    expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBeGreaterThan(0);
    await cap.close(); expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
  });

  it("pins named selected root before dispatch and immutable capsule bytes after preparation", async () => {
    const root = await fixture(), rootCap = root.issue(); await rootCap.prepare();
    const replacement = root.source.parentPath + ".replacement"; await writeFile(replacement, root.rootWire);
    await rename(replacement, root.source.parentPath);
    expect(() => rootCap.require()).toThrow(/file\/path changed/);
    await rootCap.close();
    const capsule = await fixture(), cap = capsule.issue(); await cap.prepare();
    await writeFile(capsule.capsulePath, (await readFile(capsule.capsulePath, "utf8")) + " ");
    expect(() => cap.require()).toThrow(/file\/path changed/); await cap.close();
  });

  it("refuses hardlinked/symlinked capsule metadata and forged Main issuers", async () => {
    const hard = await fixture(), hardCap = hard.issue();
    await link(hard.capsulePath, hard.capsulePath + ".alias");
    await expect(hardCap.prepare()).rejects.toThrow(/independently owned/); await hardCap.close();
    const symbolic = await fixture(), symbolicCap = symbolic.issue(), copy = symbolic.capsulePath + ".source";
    await rename(symbolic.capsulePath, copy); await symlink(copy, symbolic.capsulePath);
    await expect(symbolicCap.prepare()).rejects.toThrow(); await symbolicCap.close();
    expect(() => issueChatOutputSavedOrigin({} as never, symbolic.source.child)).toThrow(/actual Main expectation/);
    expect(() => new ChatOutputSavedOrigin({}, symbolic.expectation, symbolic.source.child,
      symbolic.expectation.savedOriginOwner(symbolic.source.child))).toThrow(/private Main issuer/);
  });

  it("rejects requested checkpoint mismatch, Main-owner drift, and explicitly unqualified Complete2 without selecting a fallback", async () => {
    const f = await fixture(), cap = f.issue();
    await expect(cap.prepare({ checkpointId: "8".repeat(32) })).rejects.toThrow(/requested actual selected/);
    await cap.close();
    const drift = await fixture(), live = drift.issue(); await live.prepare();
    drift.owners.set("saved-origin-owner", { ...drift.owner }); expect(() => live.require()).toThrow(/actual Main turn/);
    await live.close();
    const inherited = await fixture({ inherited: true }), refused = inherited.issue();
    await expect(refused.prepare()).rejects.toThrow(/Complete2 CURRENT-child.*not yet qualified/); await refused.close();
  });

  it("rejects a float-coded original publication counter even with matching host/root/capsule hashes", async () => {
    const f = await fixture({ floatPublicationCounter: true }), cap = f.issue();
    await expect(cap.prepare()).rejects.toThrow(/integer protocol tags/); await cap.close();
  });

  it("keeps a late actual opened FD owned when close races the unresolved preparation", async () => {
    const f = await fixture(), cap = f.issue(); let release!: () => void, entered!: () => void, held: FileHandle | undefined;
    const ready = new Promise<void>(resolve => { entered = resolve; }), gate = new Promise<void>(resolve => { release = resolve; });
    ioFault.opened = async (path, handle) => { if (path === f.source.parentPath) { held = handle; entered(); await gate; } };
    const preparing = cap.prepare().catch((error: unknown) => error);
    try {
      await ready;
      await expect(cap.close()).rejects.toMatchObject({ retirementOwner: cap });
      expect(held!.fd).toBeGreaterThanOrEqual(0);
      release(); expect(await preparing).toBeInstanceOf(Error);
      ioFault.opened = undefined;
      await cap.close(); expect(held!.fd).toBe(-1);
      expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
    } finally { release(); await preparing; ioFault.opened = undefined; await cap.close(); }
  });

  it("keeps a late genuine registry grant owned until preparation settles and explicit cleanup succeeds", async () => {
    const f = await fixture(), cap = f.issue(); let release!: () => void, entered!: () => void;
    let held: Awaited<ReturnType<typeof f.source.registry.reserveHostReceive>> | undefined;
    const ready = new Promise<void>(resolve => { entered = resolve; }), gate = new Promise<void>(resolve => { release = resolve; });
    const reserve = f.source.registry.reserveHostReceive.bind(f.source.registry);
    vi.spyOn(f.source.registry, "reserveHostReceive").mockImplementation(async (...args) => {
      held = await reserve(...args); entered(); await gate; return held;
    });
    const preparing = cap.prepare().catch((error: unknown) => error);
    try {
      await ready;
      await expect(cap.close()).rejects.toMatchObject({ retirementOwner: cap });
      held!.requireHeld(); expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBeGreaterThan(0);
      release(); expect(await preparing).toBeInstanceOf(Error);
      await cap.close(); expect(() => held!.requireHeld()).toThrow(/no longer open/);
      expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
    } finally { release(); await preparing; await cap.close(); }
  });

  it("joins actual async Main dispatch once, preserves original FD content after legitimate root replacement, and still rejects immutable tamper", async () => {
    const f = await fixture({ transport: true }), engine = new EngineSupervisor({ appPath: f.source.root });
    (engine as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(f.source.child);
    f.expectation.selectSavedOriginCheckpoint(f.checkpoint);
    let cap: ChatOutputSavedOrigin | undefined, rawId = "", entered!: () => void;
    const written = new Promise<void>(resolve => { entered = resolve; });
    const bind = ChatOutputSavedOrigin.prototype.bindDispatch;
    vi.spyOn(ChatOutputSavedOrigin.prototype, "bindDispatch").mockImplementation(function (this: ChatOutputSavedOrigin, ...args) {
      bind.apply(this, args); cap = this;
    });
    f.worker!.inspect = request => { rawId = request.id; expect(request.method).toBe("resume_chat"); entered(); };
    const pending = (engine as unknown as { rawRequest(method: string, params: Row, timeout: number, signal: undefined,
      control: boolean, idleId: undefined, expectation: typeof f.expectation): Promise<unknown> }).rawRequest("resume_chat",
      { brainId: f.owner.brainId, streamId: f.owner.turnId, checkpointId: f.checkpoint }, 0, undefined, false, undefined, f.expectation).catch(error => error);
    try {
      await written;
      expect(cap).toBeInstanceOf(ChatOutputSavedOrigin); expect(rawId).not.toBe(f.publication.originalRequestId);
      cap!.requireBound(f.expectation, rawId, "resume_chat", f.source.child);
      const next = f.source.parentPath + ".new-parent";
      await writeFile(next, "{\"newParentRequiresIndependentCompletionProof\":true}"); await rename(next, f.source.parentPath);
      cap!.requireBound(f.expectation, rawId, "resume_chat", f.source.child);
      expect(cap!.publication()).toEqual(f.publication);
      expect(cap!.sourceIdentity().rootMetadataSha256).toBe(hash(f.rootWire));
      expect(hash(await readFile(f.source.parentPath))).not.toBe(hash(f.rootWire));
      expect(() => cap!.requireBound(f.expectation, "old-publication-rpc", "resume_chat", f.source.child)).toThrow(/privately dispatched/);
      await writeFile(f.capsulePath, (await readFile(f.capsulePath, "utf8")) + " ");
      expect(() => cap!.requireBound(f.expectation, rawId, "resume_chat", f.source.child)).toThrow(/file\/path changed/);
    } finally {
      await cap?.close(); f.worker!.exitCode = 0; f.worker!.emit("close", 0, null); await pending;
    }
  });
});

describe("new Main saved-origin refusal/no-write custody", () => {
  it("retires only the read origin after the actual correlated exact-nonce refusal, without changing any selected saved source", async () => {
    const t = await savedOriginTransport();
    try {
      await t.written; t.stopBindingCapture();
      const request = t.request(), attempt = request.params.savedOriginAttempt as ChatOutputSavedOriginAttempt;
      expect(attempt).toEqual({ format: "omni-chat-saved-origin-attempt", version: 1,
        attemptNonce: expect.stringMatching(/^[a-f0-9]{64}$/), brainId: t.f.owner.brainId, checkpointId: t.f.checkpoint,
        sourceParentSha256: t.selectedBytes.root, manifestSha256: t.selectedBytes.capsule });
      const unrelated = await t.f.source.reserve(16); unrelated.bindBacking(Buffer.allocUnsafeSlow(16));
      t.f.source.track(() => unrelated.endAllocationPhase());
      expect(t.f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBeGreaterThan(1);
      t.refuse(CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE, { chatOutputSavedOriginRefusal: savedOriginRefusal(request) });
      const error = await t.pending;
      expect(error).toBeInstanceOf(EngineRequestError);
      expect(error).toMatchObject({ code: CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE, data: undefined });
      expect(JSON.stringify(error)).not.toContain(attempt.attemptNonce);
      expect((t.engine as unknown as { pending: Map<string, unknown> }).pending.size).toBe(0);
      t.cap().require(); expect(() => t.f.expectation.requireNoUnfinishedSavedOrigin()).toThrow(/read\/dispatch lifetime/);
      await t.f.expectation.retryCleanup();
      expect(() => t.cap().require()).toThrow(/open issued lifetime/);
      expect(() => t.f.expectation.requireNoUnfinishedSavedOrigin()).not.toThrow();
      unrelated.requireHeld();
      expect(t.f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(1);
      expect(t.f.owners.get("saved-origin-owner")).toBe(t.f.owner);
      await t.requireSourceUnchanged(); await unrelated.endAllocationPhase();
    } finally { await t.closePipe(); }
  });

  it.each(["generic-error", "wrong-nonce", "wrong-selector", "outside-note"] as const)(
    "keeps unknown-source custody for %s and does not mint failure/Core authority", async fault => {
      const t = await savedOriginTransport();
      try {
        await t.written; t.stopBindingCapture();
        const request = t.request(), refusal = savedOriginRefusal(request);
        if (fault === "outside-note") {
          expect(() => t.f.expectation.noteSavedOriginRefusal(refusal, request.id, "resume_chat", t.f.source.child))
            .toThrow(/actual pending Main error scope/);
          expect(() => t.f.expectation.noteSavedOriginNotWritten(request.id, "resume_chat", t.f.source.child))
            .toThrow(/actual synchronous Main RPC dispatch/);
        }
        const code = fault === "generic-error" || fault === "outside-note" ? -32603 : CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE;
        const data = fault === "wrong-nonce" ? { chatOutputSavedOriginRefusal: { ...refusal, attemptNonce: "0".repeat(64) } } :
          fault === "wrong-selector" ? { chatOutputSavedOriginRefusal: { ...refusal, checkpointId: "8".repeat(32) } } : undefined;
        t.refuse(code, data);
        expect(await t.pending).toBeInstanceOf(EngineRequestError);
        const held = t.f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n;
        expect(held).toBeGreaterThan(0);
        await t.f.expectation.retryCleanup();
        expect(t.f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(held);
        t.cap().require();
        expect(() => t.f.expectation.requireNoUnfinishedSavedOrigin()).toThrow(/read\/dispatch lifetime/);
        expect(t.f.expectation.retainedDeliveryTarget()).toBeUndefined();
        await t.requireSourceUnchanged();
      } finally { await t.closePipe(); }
    });

  it("uses a real before-write JSON serialization failure to permit read cleanup with zero stdin/root writes", async () => {
    const t = await savedOriginTransport({ params: { cannotSerialize: 1n } });
    try {
      expect(await t.pending).toBeInstanceOf(TypeError); t.stopBindingCapture();
      expect(t.f.worker!.stdin.write).not.toHaveBeenCalled();
      expect((t.engine as unknown as { pending: Map<string, unknown> }).pending.size).toBe(0);
      t.cap().require();
      expect(() => t.f.expectation.requireNoUnfinishedSavedOrigin()).toThrow(/read\/dispatch lifetime/);
      await t.f.expectation.retryCleanup();
      expect(() => t.f.expectation.requireNoUnfinishedSavedOrigin()).not.toThrow();
      expect(t.f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
      await t.requireSourceUnchanged();
    } finally { await t.closePipe(); }
  });

  it("retains the real source when stdin has started and a write failure cannot prove non-execution", async () => {
    const t = await savedOriginTransport({ onWrite: (request, expectation, child) => {
      expect(() => expectation.noteSavedOriginNotWritten(request.id, "resume_chat", child)).toThrow(/after it began/);
      throw new Error("Synthetic write failed after actual invocation");
    } });
    try {
      expect(await t.pending).toMatchObject({ message: "Synthetic write failed after actual invocation" });
      t.stopBindingCapture(); expect(t.f.worker!.stdin.write).toHaveBeenCalledOnce();
      await t.f.expectation.retryCleanup(); t.cap().require();
      expect(() => t.f.expectation.requireNoUnfinishedSavedOrigin()).toThrow(/read\/dispatch lifetime/);
      expect(t.f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBeGreaterThan(0);
      expect(t.f.expectation.retainedDeliveryTarget()).toBeUndefined(); await t.requireSourceUnchanged();
    } finally { await t.closePipe(); }
  });
});

describe("new actual native saved-origin refusal composition", () => {
  const python = process.env.OMNI_SAVED_ORIGIN_NATIVE_PYTHON;
  it.runIf(Boolean(python))("joins actual Python stdin/prefix/Store/sender to Main nonce/file custody without decode or source writes", async () => {
    const repository = resolve(process.cwd()), evidence = await mkdtemp(join(
      process.env.OMNI_SAVED_ORIGIN_NATIVE_EVIDENCE ?? tmpdir(), "omni-saved-origin-native-"));
    const names = ["engine/worker.py", "engine/worker_lifecycle.py", "engine/omni_core/execution_checkpoint.py",
      "engine/omni_core/chat_saved_origin_refusal.py", "engine/omni_core/offload.py", "engine/omni_core/shared_resource_ledger.py",
      "src/main/chatOutputSavedOrigin.ts", "src/main/chatOutputCustody.ts", "src/main/engineSupervisor.ts",
      "src/shared/chatOutputSavedOrigin.ts", "tests/engine/test_chat_saved_origin_refusal.py",
      "tests/engine/fixtures/chat_saved_origin_refusal_child.py", "tests/chatOutputSavedOrigin.test.ts"];
    const hashes = () => Promise.all(names.map(async name => [name, hash(await readFile(join(repository, name)))] as const))
      .then(rows => Object.fromEntries(rows));
    const before = await hashes(), proof: Row = { successful: false,
      boundary: "actual child PID/stdin/native prefix/Store/metadata lease/sender and Main FD/registry/nonce; synthetic Main OS inventory, no decoder/restore/finisher/Complete pipeline/capacity claim",
      sourceBefore: before };
    const child = spawn(python!, ["-B", "-u", join(repository, "tests/engine/fixtures/chat_saved_origin_refusal_child.py"), repository],
      { cwd: repository, stdio: ["pipe", "pipe", "pipe"], env: { ...process.env,
        PYTHONPATH: [join(repository, "tests/engine"), join(repository, "engine"), process.env.OMNI_SAVED_ORIGIN_NATIVE_PYTHONPATH]
          .filter(Boolean).join(":") } });
    let stderr = "", stdout = "", cap: ChatOutputSavedOrigin | undefined, closed = false;
    child.stderr.on("data", value => { stderr = (stderr + String(value)).slice(-32000); });
    child.stdout.on("data", value => { stdout = (stdout + String(value)).slice(-32000); });
    const closedChild = new Promise<number | null>(done => child.once("close", code => { closed = true; done(code); }));
    try {
      await new Promise<void>((done, fail) => { child.once("spawn", done); child.once("error", fail); });
      expect(child.pid).toBeGreaterThan(0);
      const f = await fixture({ transport: true, providedChild: child });
      expect(f.source.child).toBe(child); expect(f.worker).toBeUndefined();
      await writeFile(join(evidence, "selected-brain-before.json"), f.rootWire, { flag: "wx" });
      await writeFile(join(evidence, "selected-host-before.json"), f.hostWire, { flag: "wx" });
      await writeFile(join(evidence, "selected-capsule-before.json"), await readFile(f.capsulePath), { flag: "wx" });
      const selectedBefore = { root: hash(f.rootWire), capsule: f.capsuleSha,
        conversation: hash(await readFile(join(f.engine, "conversation.sqlite3"))) };
      const engine = new EngineSupervisor({ appPath: repository });
      (engine as unknown as { superviseChild(value: ChildProcessWithoutNullStreams): void }).superviseChild(child);
      f.expectation.selectSavedOriginCheckpoint(f.checkpoint);
      const bind = ChatOutputSavedOrigin.prototype.bindDispatch;
      vi.spyOn(ChatOutputSavedOrigin.prototype, "bindDispatch").mockImplementation(function (this: ChatOutputSavedOrigin, ...args) {
        bind.apply(this, args); cap = this; f.source.track(() => this.close());
      });
      const writes = vi.spyOn(child.stdin, "write");
      const error = await (engine as unknown as { rawRequest(method: string, params: Row, timeout: number, signal: undefined,
        control: boolean, idleId: undefined, expectation: typeof f.expectation): Promise<unknown> }).rawRequest("resume_chat",
        { brainId: f.owner.brainId, streamId: f.owner.turnId, storagePath: f.source.brainDirectory, checkpointId: f.checkpoint },
        30_000, undefined, false, undefined, f.expectation).catch((value: unknown) => value);
      expect(error, stderr).toBeInstanceOf(EngineRequestError);
      expect(error, stderr).toMatchObject({ code: CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE, data: undefined });
      expect(writes).toHaveBeenCalledOnce();
      const request = JSON.parse(String(writes.mock.calls[0]![0])) as OriginRequest;
      const attempt = request.params.savedOriginAttempt as ChatOutputSavedOriginAttempt;
      expect(attempt).toMatchObject({ checkpointId: f.checkpoint, sourceParentSha256: selectedBefore.root,
        manifestSha256: selectedBefore.capsule });
      expect(JSON.stringify(error)).not.toContain(attempt.attemptNonce);
      expect(cap).toBeInstanceOf(ChatOutputSavedOrigin); cap!.requireBound(f.expectation, request.id, "resume_chat", child);
      expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBeGreaterThan(0);
      await f.expectation.retryCleanup();
      expect(() => f.expectation.requireNoUnfinishedSavedOrigin()).not.toThrow();
      expect(f.source.db.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n).toBe(0);
      expect(f.expectation.retainedDeliveryTarget()).toBeUndefined();
      const selectedAfter = { root: hash(await readFile(f.source.parentPath)), capsule: hash(await readFile(f.capsulePath)),
        conversation: hash(await readFile(join(f.engine, "conversation.sqlite3"))) };
      expect(selectedAfter).toEqual(selectedBefore);
      child.stdin.end(); expect(await closedChild, stderr).toBe(0);
      const prefix = "OMNI_SAVED_ORIGIN_PREFIX_PROOF:", line = stderr.split("\n").find(value => value.startsWith(prefix));
      expect(line, stderr).toBeDefined();
      const native = JSON.parse(line!.slice(prefix.length)) as Row;
      expect(native).toMatchObject({ pid: child.pid, calls: { resume_chat: 1, store_current: 1 },
        nativeRamRowsAtEnd: 0, sourceAttemptSlotCleared: true, selectedParentSha256: selectedBefore.root,
        actualHandlerOrigin: join(repository, "engine/worker_lifecycle.py"), actualSenderOrigin: join(repository, "engine/worker.py") });
      expect(native.calls.owned_metadata_read).toBeGreaterThan(0);
      expect(native.unrelatedNativeRamAfter).toEqual(native.unrelatedNativeRamBefore);
      expect(native.unrelatedNativeRamBefore).toHaveLength(1);
      const frames = stdout.trim().split("\n").map(value => JSON.parse(value));
      expect(frames).toHaveLength(1);
      expect(frames[0]).toMatchObject({ id: request.id, error: { code: CHAT_OUTPUT_SAVED_ORIGIN_REFUSAL_CODE,
        data: { chatOutputSavedOriginRefusal: { attemptNonce: attempt.attemptNonce,
          stage: "before-source-and-finisher", cleanup: "settled" } } } });
      const after = await hashes(); expect(after).toEqual(before);
      Object.assign(proof, { successful: true, childPid: child.pid, native, selectedBefore, selectedAfter, sourceAfter: after,
        stdinWrites: writes.mock.calls.length, stdoutFrames: frames.length, MainMetadataRowsAtEnd: 0 });
    } finally {
      if (!closed) {
        child.stdin.end();
        const timer = setTimeout(() => { if (!closed) child.kill("SIGTERM"); }, 2000);
        await closedChild; clearTimeout(timer);
      }
      Object.assign(proof, { stderr, stdout, closed });
      await writeFile(join(evidence, "proof.json"), JSON.stringify(proof, null, 2), { flag: "wx" });
      console.info(`Saved-origin native composition evidence: ${evidence}`);
    }
  }, 45_000);
});
