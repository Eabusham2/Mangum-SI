/** Private inert source files only; no process-memory, model, provider or engine starts. */
import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, realpath, rename, rm, stat, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { admitProcessMemoryExactContext, checkedProcessMemoryExactContextProof,
  type ProcessMemoryExactContextDependencies, type ProcessMemoryExactContextTransfer } from "../src/main/processMemoryExactContext";
import type { ProcessMemoryExactContextSource } from "../src/main/processMemoryWorkspace";
import type { ProcessMemoryExactContextProof } from "../src/shared/processMemoryWorkspace";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const hash = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const owner = { brainId: "brain", turnId: "turn", neuralActionId: "b".repeat(32) };
const deferred = <T>() => { let resolve!: (value: T) => void, reject!: (error: Error) => void; const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject }; };

function proof(input: ProcessMemoryExactContextTransfer, change: Record<string, unknown> = {}): ProcessMemoryExactContextProof {
  return { receiver: "native-exact-context-v1", state: "admitted", requestId: input.requestId, snapshotId: input.snapshotId,
    snapshotSha256: input.snapshotSha256, encodedBytes: input.encodedBytes, encodingSha256: input.encodingSha256,
    requiredTokens: input.encodedBytes, remainingTokens: input.encodedBytes + 100, contextRevision: "actual-inert-prefix",
    exactValues: true, brainId: input.brainId, turnId: input.streamId, neuralActionId: input.neuralActionId,
    classification: "untrusted-source-time-values", atomicSnapshot: false, ...change } as ProcessMemoryExactContextProof;
}

async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-inert-exact-memory-"))); roots.push(root);
  const stagingRoot = join(root, "private-stages"), data = Buffer.from([0, 128, 255]);
  const records = [`${JSON.stringify({ format: "omni-memory-exact-context-jsonl-1", snapshotId: "snapshot", snapshotSha256: "a".repeat(64),
    identity: { pid: 123456, creation: "inert-no-process" }, expectedBytes: data.length, capturedBytes: data.length,
    atomicSnapshot: false, freshness: "source-time-immutable" })}\n`, `${JSON.stringify({ segmentId: "section-0", address: "0x1000",
    length: data.length, sha256: hash(data), observedAt: "2026-10-20T00:00:00Z", dataBase64: data.toString("base64") })}\n`];
  let closed = false, leases = 0;
  const source: ProcessMemoryExactContextSource = { format: "omni-memory-exact-context-jsonl-1", requestId: "memory-request", snapshotId: "snapshot",
    snapshotSha256: "a".repeat(64), capturedBytes: data.length, encodedBytes: Buffer.byteLength(records.join("")),
    records: async function* () { try { for (const line of records) yield line; } finally { closed = true; } } };
  const dependencies: ProcessMemoryExactContextDependencies = { stagingRoot,
    assertCurrent: vi.fn(async (actual, signal) => { signal.throwIfAborted(); expect(actual).toEqual(owner); }),
    admit: vi.fn(async () => { leases++; let released = false; return { release: async () => { if (released) throw new Error("Double release"); released = true; leases--; } }; }),
    reserveWrite: vi.fn(async () => undefined), receive: vi.fn(async input => proof(input)) };
  return { root, stagingRoot, source, records, dependencies, get closed() { return closed; }, get leases() { return leases; } };
}

describe("main-owned exact memory staging", () => {
  it("streams exact JSONL, holds private custody through terminal native ACK and cleans only its stage", async () => {
    const value = await fixture(), entered = deferred<ProcessMemoryExactContextTransfer>(), terminal = deferred<ProcessMemoryExactContextProof>();
    value.dependencies.receive = vi.fn(async input => { entered.resolve(input); return terminal.promise; });
    const work = admitProcessMemoryExactContext(value.dependencies, owner, value.source, new AbortController().signal);
    const input = await entered.promise, path = join(value.stagingRoot, input.stageId, "values.jsonl");
    expect(await readFile(path, "utf8")).toBe(value.records.join(""));
    expect(input.encodingSha256).toBe(hash(value.records.join("")));
    expect(input.fileIdentity.size).toBe(value.source.encodedBytes);
    expect(value.leases).toBe(1); expect(value.closed).toBe(true);
    if (process.platform !== "win32") expect((await stat(path)).mode & 0o077).toBe(0);
    terminal.resolve(proof(input)); expect((await work).state).toBe("admitted");
    expect(await readdir(value.stagingRoot)).toEqual([]); expect(value.leases).toBe(0);
  });

  it("does not delete a stage while an aborted native reader is still settling", async () => {
    const value = await fixture(), entered = deferred<ProcessMemoryExactContextTransfer>(), terminal = deferred<ProcessMemoryExactContextProof>(), cancel = new AbortController();
    value.dependencies.receive = async input => { entered.resolve(input); return terminal.promise; };
    const work = admitProcessMemoryExactContext(value.dependencies, owner, value.source, cancel.signal);
    const rejected = expect(work).rejects.toThrow("retired");
    const input = await entered.promise; cancel.abort(new Error("retired"));
    expect(await readdir(value.stagingRoot)).toEqual([input.stageId]); expect(value.leases).toBe(1);
    terminal.resolve(proof(input, { state: "stale", exactValues: false })); await rejected;
    expect(await readdir(value.stagingRoot)).toEqual([]); expect(value.leases).toBe(0);
  });

  it("rejects incomplete streams before receiver dispatch without leaking file/leases", async () => {
    const value = await fixture(); value.source.encodedBytes++;
    await expect(admitProcessMemoryExactContext(value.dependencies, owner, value.source, new AbortController().signal)).rejects.toThrow("before every committed byte");
    expect(value.dependencies.receive).not.toHaveBeenCalled(); expect(value.closed).toBe(true);
    expect(value.leases).toBe(0); expect(await readdir(value.stagingRoot)).toEqual([]);
  });

  it("rejects an inbox ACK, incorrect owner, checksum or compressed-value claim", async () => {
    for (const change of [{ accepted: true, receiver: undefined }, { turnId: "other" }, { encodingSha256: "f".repeat(64) },
      { exactValues: false }, { requiredTokens: 1 }, { classification: "instruction" }]) {
      const value = await fixture(); value.dependencies.receive = async input => proof(input, change);
      await expect(admitProcessMemoryExactContext(value.dependencies, owner, value.source, new AbortController().signal)).rejects.toThrow();
      expect(value.leases).toBe(0); expect(await readdir(value.stagingRoot)).toEqual([]);
    }
  });

  it("preserves a replacement file rather than deleting an inode it did not create", async () => {
    const value = await fixture();
    value.dependencies.receive = async input => {
      const directory = join(value.stagingRoot, input.stageId), replacement = join(directory, "replacement");
      await writeFile(replacement, "replacement-owned-by-inert-test", { mode: 0o600 });
      await rename(replacement, join(directory, "values.jsonl")); return proof(input);
    };
    await expect(admitProcessMemoryExactContext(value.dependencies, owner, value.source, new AbortController().signal)).rejects.toThrow("no replacement file was deleted");
    const [stage] = await readdir(value.stagingRoot);
    expect(await readFile(join(value.stagingRoot, stage!, "values.jsonl"), "utf8")).toBe("replacement-owned-by-inert-test");
    expect(value.leases).toBe(0);
  });

  it("does not follow a linked staging root", async () => {
    const value = await fixture(), other = await fixture();
    await symlink(other.root, value.stagingRoot, process.platform === "win32" ? "junction" : "dir");
    await expect(admitProcessMemoryExactContext(value.dependencies, owner, value.source, new AbortController().signal)).rejects.toThrow("non-linked");
    expect(await readdir(other.root)).toEqual([]); expect(value.dependencies.receive).not.toHaveBeenCalled(); expect(value.leases).toBe(0);
  });
});

describe("exact native receiver control ownership", () => {
  function setup() {
    const engine = new EngineSupervisor({ appPath: "/inert/no-worker", exactMemoryContextRoot: "/inert/private-stages" });
    const internal = engine as unknown as { child: unknown; activeRequest: unknown; rawRequest: (...args: unknown[]) => Promise<unknown>; terminateChild: () => Promise<void> };
    const active = { method: "chat", brainId: "brain", turnId: "turn", cancelled: false, controller: new AbortController() };
    internal.child = { killed: false, exitCode: null, stdin: { writable: true } }; internal.activeRequest = active;
    const input: ProcessMemoryExactContextTransfer = { format: "omni-memory-exact-context-transfer-v1", brainId: "brain", streamId: "turn", neuralActionId: "b".repeat(32),
      requestId: "memory-request", snapshotId: "snapshot", snapshotSha256: "a".repeat(64), capturedBytes: 3, encodedBytes: 123, encodingSha256: "c".repeat(64),
      stageId: "00000000-0000-4000-8000-000000000001", fileIdentity: { device: "1", inode: "2", size: 123 } };
    return { engine, internal, active, input };
  }

  it("uses only the existing exact brain/turn, a deferred no-deadline control, and real admission proof", async () => {
    const { engine, internal, input } = setup(), raw = vi.fn(async () => proof(input)); internal.rawRequest = raw;
    expect((await engine.admitExactMemoryContext(input, new AbortController().signal)).exactValues).toBe(true);
    expect(raw).toHaveBeenCalledWith("enqueue_exact_memory_context", input, 0, undefined, true);
    await expect(engine.admitExactMemoryContext({ ...input, streamId: "other" }, new AbortController().signal)).rejects.toThrow("no replacement");
    expect(raw).toHaveBeenCalledTimes(1);
  });

  it("sends exact cancellation flags without terminating or resolving the original ACK early", async () => {
    const { engine, internal, input } = setup(), terminal = deferred<ProcessMemoryExactContextProof>(), cancel = new AbortController(); let settled = false;
    const terminate = vi.fn(async () => undefined); internal.terminateChild = terminate;
    const raw = vi.fn(async (method: unknown) => method === "enqueue_exact_memory_context" ? terminal.promise : { requested: true }); internal.rawRequest = raw;
    const work = engine.admitExactMemoryContext(input, cancel.signal).finally(() => { settled = true; });
    const rejected = expect(work).rejects.toThrow("retired"); cancel.abort(new Error("retired")); await Promise.resolve();
    expect(settled).toBe(false); expect(terminate).not.toHaveBeenCalled();
    expect(raw).toHaveBeenCalledWith("cancel_exact_memory_context", { brainId: "brain", streamId: "turn", requestId: "memory-request", neuralActionId: "b".repeat(32) }, 10000, undefined, true);
    terminal.resolve(proof(input)); await rejected; expect(terminate).not.toHaveBeenCalled();
  });

  it("does not treat queue admission or a different frontier as full native context", () => {
    const { input } = setup();
    expect(() => checkedProcessMemoryExactContextProof({ accepted: true }, input)).toThrow();
    expect(() => checkedProcessMemoryExactContextProof(proof(input, { requiredTokens: 124 }), input)).toThrow();
    expect(() => checkedProcessMemoryExactContextProof(proof(input, { state: "unavailable", exactValues: true }), input)).toThrow();
  });
});
