import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import { checkedIdleHandoffReceipt, checkedIdleSpeechSteer, checkedIdleHandoffStatus, IdleSpeechOwnerUnavailableError, type IdleSpeechSteer } from "../src/main/idleSpeechHandoff";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import type { BrainRepository } from "../src/main/brainRepository";

const hash = (text: string): string => createHash("sha256").update(text).digest("hex");
const native = BrainService.prototype as unknown as {
  settleIdleForHuman(this: any, brainId: string, turnId: string, inputSha256: string, signal?: AbortSignal,
    beforeSavedCursor?: () => Promise<void>): Promise<void>;
  verifyIdleHandoff(this: any, brainId: string, receipt: unknown, projectPrefix?: boolean): Promise<void>;
  idleCycle(this: any, brainId: string, minimumIdleSeconds?: number): Promise<unknown>;
  idleCycleUnlocked(this: any, brainId: string, minimumIdleSeconds: number, flight: any): Promise<any>;
};
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });

async function inertOwner() {
  const root = await mkdtemp(join(tmpdir(), "omni-idle-handoff-")); roots.push(root);
  await mkdir(join(root, "engine"));
  const presentation = { messages: [] as unknown[], journal: [] as unknown[] };
  const owner = {
    repository: { brainDirectory: vi.fn(() => root), get: vi.fn(async () => presentation), save: vi.fn(async () => undefined) },
    idleFlights: new Map<string, any>(),
    pendingIdleDeliveries: new Map<string, any>(),
    requireInstanceLoaded: vi.fn(),
    engine: { steerIdleSpeech: vi.fn(), claimForeground: vi.fn(), handoffSavedIdleSpeech: vi.fn() },
    verifyIdleHandoff: native.verifyIdleHandoff
  };
  return { root, owner };
}

describe("main-owned idle-to-human handoff (no model constructors)", () => {
  it("only gives Connected Mini idle cognition eligible installed utility schemas", () => {
    const input = { type: "object", properties: {}, additionalProperties: false };
    const service = Object.assign(Object.create(BrainService.prototype), {
      neuralToolSchemas: () => [
        { id: "utility.calculate", grant: "ask", actions: ["evaluate", "unsupported"], inputSchema: input },
        { id: "utility.convert", grant: "off", actions: ["units"], inputSchema: input },
        { id: "system.shell", grant: "full", actions: ["run"], inputSchema: input },
      ]
    }) as { connectedMiniIdleToolSchemas(brain: unknown): unknown };
    expect(service.connectedMiniIdleToolSchemas({})).toEqual([
      { id: "utility.calculate", grant: "ask", actions: ["evaluate"], actionInputSchemas: { evaluate: input } }
    ]);
  });

  it("yields an idle pass queued behind a writer before it can dispatch cognition", async () => {
    const { owner } = await inertOwner();
    let release!: () => void, entered!: () => void;
    const enteredWriter = new Promise<void>(resolve => { entered = resolve; });
    const hold = new Promise<void>(resolve => { release = resolve; });
    const writer = withBrainWrite(owner.repository as unknown as BrainRepository, "brain-idle", async () => { entered(); await hold; });
    await enteredWriter;
    const neuralDispatch = vi.fn();
    const fixture = Object.assign(owner, { idleCycleUnlocked: vi.fn(async (_id, _seconds, flight) => {
      if (!flight.controller.signal.aborted) neuralDispatch();
      return { brainId: "brain-idle", ran: false, reason: "foreground-work", actions: [] };
    }) });
    const idle = native.idleCycle.call(fixture, "brain-idle", 0);
    expect(fixture.idleFlights.has("brain-idle")).toBe(true);
    fixture.engine.steerIdleSpeech.mockRejectedValue(new IdleSpeechOwnerUnavailableError());
    const human = native.settleIdleForHuman.call(fixture, "brain-idle", "human-successor", "a".repeat(64));
    await vi.waitFor(() => expect(fixture.engine.claimForeground).toHaveBeenCalledOnce());
    expect(neuralDispatch).not.toHaveBeenCalled();
    release(); await writer; await idle; await human;
    expect(neuralDispatch).not.toHaveBeenCalled();
    expect(fixture.idleFlights.size).toBe(0);
  });

  it("waits for the actual idle writer after a flags-only acknowledgement", async () => {
    const { owner } = await inertOwner();
    let finish!: () => void;
    const flight = { requestId: "actual-idle-request", settled: new Promise<void>(resolve => { finish = resolve; }) };
    owner.idleFlights.set("brain-idle", flight);
    owner.engine.steerIdleSpeech.mockImplementation(async (control: IdleSpeechSteer) => ({ ...control,
      format: "omni-idle-speech-steer-ack", status: "requested" }));
    let handoffSettled = false;
    const pending = native.settleIdleForHuman.call(owner, "brain-idle", "human-successor", "a".repeat(64))
      .then(() => { handoffSettled = true; });
    await vi.waitFor(() => expect(owner.engine.steerIdleSpeech).toHaveBeenCalledOnce());
    expect(handoffSettled).toBe(false);
    expect(owner.engine.claimForeground).not.toHaveBeenCalled();
    expect(owner.engine.handoffSavedIdleSpeech).not.toHaveBeenCalled();
    finish(); await pending;
    expect(handoffSettled).toBe(true);
    expect(owner.engine.steerIdleSpeech.mock.calls[0]?.[0]).toMatchObject({ brainId: "brain-idle",
      successorTurnId: "human-successor", inputSha256: "a".repeat(64),
      target: { kind: "active-request", requestId: "actual-idle-request" } });
  });

  it("hands off only the selected paused job on the existing loaded owner", async () => {
    const { root, owner } = await inertOwner(), path = join(root, "engine", "brain.json");
    await writeFile(path, JSON.stringify({ brain_id: "brain-idle", ultra_idle_speech: {
      format: "omni-native-idle-speech-checkpoint", version: 1, brainId: "brain-idle", status: "suspended", phase: "idle-speech",
      promptFree: true, promptTokenCount: 0, jobId: "b".repeat(32), checkpointId: "c".repeat(32),
      bindingId: "d".repeat(64), source: { traceId: "e".repeat(32) }
    } }));
    owner.engine.handoffSavedIdleSpeech.mockImplementation(async (control: IdleSpeechSteer, directory, _signal, context) => {
      expect(directory).toBe(root); expect(context.brainId).toBe("brain-idle"); context.beforeDispatch();
      const committed = JSON.stringify({ brain_id: "brain-idle" }); await writeFile(path, committed);
      return { format: "omni-idle-speech-handoff", version: 1, brainId: "brain-idle", controlId: control.controlId,
        successorTurnId: control.successorTurnId, inputSha256: control.inputSha256, traceId: "e".repeat(32),
        committed: true, promptFree: true, cognitionRepeated: false, parentMetadataSha256: hash(committed),
        status: "steered", jobId: "b".repeat(32), prefixMessageId: null, generatedTokens: 0,
        publishedUtf8Bytes: 0, prefixSha256: hash("") };
    });
    await native.settleIdleForHuman.call(owner, "brain-idle", "human-successor", "a".repeat(64));
    expect(owner.engine.steerIdleSpeech).not.toHaveBeenCalled();
    expect(owner.engine.claimForeground).not.toHaveBeenCalled();
    expect(owner.engine.handoffSavedIdleSpeech).toHaveBeenCalledOnce();
    expect(owner.engine.handoffSavedIdleSpeech.mock.calls[0]?.[0].target).toEqual({ kind: "paused-job", jobId: "b".repeat(32),
      traceId: "e".repeat(32), checkpointId: "c".repeat(32), bindingId: "d".repeat(64) });
    expect(JSON.parse(await readFile(path, "utf8"))).toEqual({ brain_id: "brain-idle" });
  });

  it("claims chat foreground only after the actual active idle boundary settles", async () => {
    const { owner } = await inertOwner();
    let finish!: () => void;
    owner.idleFlights.set("brain-idle", { requestId: "actual-idle-request",
      settled: new Promise<void>(resolve => { finish = resolve; }) });
    owner.engine.steerIdleSpeech.mockImplementation(async (control: IdleSpeechSteer) => ({ ...control,
      format: "omni-idle-speech-steer-ack", status: "requested" }));
    const beforeSavedCursor = vi.fn(async () => { await owner.engine.claimForeground("brain-idle"); });
    const pending = native.settleIdleForHuman.call(owner, "brain-idle", "human-successor", "a".repeat(64),
      undefined, beforeSavedCursor);
    await vi.waitFor(() => expect(owner.engine.steerIdleSpeech).toHaveBeenCalledOnce());
    expect(beforeSavedCursor).not.toHaveBeenCalled();
    expect(owner.engine.claimForeground).not.toHaveBeenCalled();
    finish(); await pending;
    expect(beforeSavedCursor).toHaveBeenCalledOnce();
    expect(owner.engine.claimForeground).toHaveBeenCalledExactlyOnceWith("brain-idle");
  });

  it("refuses an unverifiable committed parent before accepting the successor", async () => {
    const { root, owner } = await inertOwner();
    await writeFile(join(root, "engine", "brain.json"), JSON.stringify({ brain_id: "brain-idle" }));
    await expect(native.verifyIdleHandoff.call(owner, "brain-idle", { format: "omni-idle-cognition-handoff",
      parentMetadataSha256: "f".repeat(64) })).rejects.toThrow("actual committed parent");
  });

  it("projects only the exact committed original idle prefix, without a fabricated human message", async () => {
    const { root, owner } = await inertOwner(), parent = JSON.stringify({ brain_id: "brain-idle" });
    await writeFile(join(root, "engine", "brain.json"), parent);
    const control = checkedIdleSpeechSteer({ format: "omni-idle-speech-steer", version: 1, brainId: "brain-idle",
      controlId: "a".repeat(32), successorTurnId: "human-successor", inputSha256: "b".repeat(64),
      target: { kind: "paused-job", jobId: "c".repeat(32), traceId: "d".repeat(32), checkpointId: "e".repeat(32), bindingId: "f".repeat(64) } });
    const content = "An original thought 🧠", row = { id: "c".repeat(32), role: "brain", content,
      trace_id: "d".repeat(32), idle_job_id: "c".repeat(32), created_at: "2026-10-28T19:50:00.000Z", attention_epoch: 2 };
    const db = new DatabaseSync(join(root, "engine", "conversation.sqlite3"));
    try {
      db.exec("CREATE TABLE meta(key TEXT,value TEXT); CREATE TABLE entries(entry_key TEXT,kind TEXT,payload_json TEXT,payload_sha256 TEXT)");
      db.prepare("INSERT INTO meta VALUES(?,?)").run("brain_id", "brain-idle");
      const payload = JSON.stringify(row);
      db.prepare("INSERT INTO entries VALUES(?,?,?,?)").run(`message:${row.id}`, "message", payload, hash(payload));
    } finally { db.close(); }
    const receipt = checkedIdleHandoffReceipt({ format: "omni-idle-speech-handoff", version: 1, brainId: "brain-idle",
      controlId: control.controlId, successorTurnId: control.successorTurnId, inputSha256: control.inputSha256,
      traceId: row.trace_id, committed: true, promptFree: true, cognitionRepeated: false, parentMetadataSha256: hash(parent),
      status: "steered", jobId: row.id, prefixMessageId: row.id, generatedTokens: 10,
      publishedUtf8Bytes: Buffer.byteLength(content), prefixSha256: hash(content) }, control);
    await native.verifyIdleHandoff.call(owner, "brain-idle", receipt, true);
    expect(owner.repository.save).toHaveBeenCalledOnce();
    const presentation = await owner.repository.get();
    expect(presentation.messages).toEqual([{ id: row.id, role: "brain", content, createdAt: row.created_at,
      traceId: row.trace_id, runtime: "adaptive-core", status: "complete", generationEnd: "steered", attentionEpoch: 2 }]);
    expect(presentation.journal).toHaveLength(1);
    await expect(native.verifyIdleHandoff.call(owner, "brain-idle", { ...receipt, prefixSha256: "0".repeat(64) }, true))
      .rejects.toThrow("exact published speech prefix");
    expect(owner.repository.save).toHaveBeenCalledOnce();
  });

  it("does not accept speech-shaped fields as a non-speech cognition receipt", () => {
    const control = checkedIdleSpeechSteer({ format: "omni-idle-speech-steer", version: 1, brainId: "brain-idle",
      controlId: "a".repeat(32), successorTurnId: "human-successor", inputSha256: "b".repeat(64),
      target: { kind: "active-request", requestId: "idle-request" } });
    const receipt = { format: "omni-idle-cognition-handoff", version: 1, brainId: "brain-idle", controlId: control.controlId,
      successorTurnId: control.successorTurnId, inputSha256: control.inputSha256, traceId: "c".repeat(32),
      committed: true, promptFree: true, cognitionRepeated: false, parentMetadataSha256: "d".repeat(64),
      status: "safe-handoff", requestId: "idle-request" };
    expect(checkedIdleHandoffReceipt(receipt, control)).toEqual(receipt);
    expect(() => checkedIdleHandoffReceipt({ ...receipt, jobId: "e".repeat(32) }, control)).toThrow("another actual pass");
    expect(() => checkedIdleHandoffReceipt({ ...receipt, committed: false }, control)).toThrow("committed successor");
  });

  it("recovers only the exact original human delivery and never accepts status as a mutation grant", () => {
    const query = { brainId: "brain-idle", successorTurnId: "human-successor", inputSha256: "b".repeat(64) };
    const control = checkedIdleSpeechSteer({ ...query, format: "omni-idle-speech-steer", version: 1,
      controlId: "a".repeat(32), target: { kind: "active-request", requestId: "idle-request" } });
    const receipt = { format: "omni-idle-cognition-handoff", version: 1, brainId: query.brainId, controlId: control.controlId,
      successorTurnId: query.successorTurnId, inputSha256: query.inputSha256, traceId: "c".repeat(32), committed: true,
      promptFree: true, cognitionRepeated: false, parentMetadataSha256: "d".repeat(64), status: "safe-handoff", requestId: "idle-request" };
    const status = { format: "omni-idle-handoff-status", version: 1, ...query, found: true, control, receipt };
    expect(checkedIdleHandoffStatus(status, query)).toEqual(status);
    expect(() => checkedIdleHandoffStatus({ ...status, successorTurnId: "another-human" }, query)).toThrow("exact original delivery");
    expect(() => checkedIdleHandoffStatus({ ...status, canResume: true }, query)).toThrow("exact original delivery");
    expect(() => checkedIdleHandoffStatus(status, { ...query, control: { ...control, controlId: "f".repeat(32) } })).toThrow("another source or successor");
    expect(checkedIdleHandoffStatus({ format: "omni-idle-handoff-status", version: 1, ...query, found: false }, query).found).toBe(false);
  });

  it("joins lost-result recovery only for a selected matching delivery without rerunning cognition", async () => {
    const { root, owner } = await inertOwner();
    const query = { brainId: "brain-idle", successorTurnId: "human-successor", inputSha256: "b".repeat(64) };
    const control = checkedIdleSpeechSteer({ ...query, format: "omni-idle-speech-steer", version: 1,
      controlId: "a".repeat(32), target: { kind: "active-request", requestId: "original-idle-request" } });
    await writeFile(join(root, "engine", "brain.json"), JSON.stringify({ brain_id: query.brainId,
      completed_idle_handoffs: [{ control }] }));
    const receipt = { format: "omni-idle-cognition-handoff", version: 1, ...query, controlId: control.controlId };
    const lookup = vi.fn(async () => ({ found: true, control, receipt }));
    const verified = vi.fn();
    const fixture = { ...owner, engine: { ...owner.engine, idleSpeechHandoffStatus: lookup }, verifyIdleHandoff: verified };
    await native.settleIdleForHuman.call(fixture, query.brainId, query.successorTurnId, query.inputSha256);
    expect(lookup).toHaveBeenCalledWith(query, root);
    expect(verified).toHaveBeenCalledWith(query.brainId, receipt, true);
    expect(fixture.engine.handoffSavedIdleSpeech).not.toHaveBeenCalled();
    expect(fixture.engine.steerIdleSpeech).not.toHaveBeenCalled();
    expect(fixture.engine.claimForeground).not.toHaveBeenCalled();
  });

  it("projects an active committed prefix even with no returned talk action", async () => {
    const control = checkedIdleSpeechSteer({ format: "omni-idle-speech-steer", version: 1, brainId: "brain-idle",
      controlId: "a".repeat(32), successorTurnId: "human-successor", inputSha256: "b".repeat(64),
      target: { kind: "active-request", requestId: "idle-request" } });
    const receipt = { format: "omni-idle-speech-handoff", version: 1, brainId: "brain-idle", controlId: control.controlId,
      successorTurnId: control.successorTurnId, inputSha256: control.inputSha256, traceId: "c".repeat(32),
      committed: true, promptFree: true, cognitionRepeated: false, parentMetadataSha256: "d".repeat(64),
      status: "steered", jobId: "e".repeat(32), prefixMessageId: "e".repeat(32), generatedTokens: 5,
      publishedUtf8Bytes: 7, prefixSha256: hash("prefix ") };
    const doc = { readiness: { state: "ready" }, config: {}, messages: [], journal: [] };
    const project = vi.fn(async (_id, _receipt, publish: boolean) => { expect(publish).toBe(true); });
    const owner = { repository: { get: vi.fn(async () => doc), brainDirectory: vi.fn(() => "/no-engine"), save: vi.fn() },
      instanceLifecycle: { canRun: () => true }, preflightStart: vi.fn(), neuralToolSchemas: () => [],
      engine: { request: vi.fn(async () => ({ brainId: "brain-idle", ran: true, idleHandoff: receipt, actions: [] })) },
      verifyIdleHandoff: project };
    const flight = { requestId: "idle-request", control, controller: new AbortController() };
    const result = await native.idleCycleUnlocked.call(owner, "brain-idle", 0, flight);
    expect(project).toHaveBeenCalledWith("brain-idle", receipt, true);
    expect(result.actions).toEqual([]);
    expect(result.idleHandoff).toBeUndefined();
    owner.engine.request.mockResolvedValueOnce({ brainId: "brain-idle", ran: true, idleHandoff: receipt,
      actions: [{ kind: "talk", arguments: { message: "prefix ", idleJobId: receipt.jobId } }] } as any);
    const withTalk = await native.idleCycleUnlocked.call(owner, "brain-idle", 0, flight);
    expect(withTalk.actions).toEqual([]);
    expect(doc.messages).toEqual([]); // no second cleanMessage-normalized append
  });
});
