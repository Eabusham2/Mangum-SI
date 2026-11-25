/** Actual FS/SQLite/issued-proof fixture with synthetic completed-turn data.
 * Never constructs a model, Worker, learned parent or claimed OS observation.
 */
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { issueChatOutputReceiveExpectation, type ChatOutputTurnOwner } from "../../src/main/chatOutputCustody";
import { SharedResourceRegistry } from "../../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector } from "../../src/main/runtimeResidencyCollector";
import { parseManagedMemoryInventory } from "../../src/main/managedMemoryInventory";
import { chatOutputReceiveForecast, checkedChatOutputReceiveBegin } from "../../src/main/chatOutputReceive";
import type { ChatOutputDelivery } from "../../src/shared/chatOutputDelivery";

const mib = 1024 ** 2, gib = 1024 ** 3;
export const chatHash = (value: Buffer | string): string => createHash("sha256").update(value).digest("hex");
export function chatCanonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(chatCanonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, item]) => `${JSON.stringify(key)}:${chatCanonical(item)}`).join(",")}}`;
  return JSON.stringify(value);
}

export async function chatReceiveFixture(options: { text?: string; brainId?: string; turnId?: string; inputSha256?: string;
  child?: ChildProcessWithoutNullStreams; bind?: boolean;
  extraProcesses?: readonly { pid: number; parentPid?: number; rssBytes: number; birthToken: string }[] } = {}) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-chat-receive-")));
  const brainId = options.brainId ?? "brain";
  const brainDirectory = join(root, brainId); await mkdir(join(brainDirectory, "engine"), { recursive: true });
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined), db = new DatabaseSync(registry.ledgerPath);
  registry.selectActiveRuntime(brainId, gib, 8 * gib);
  db.exec(`CREATE TABLE leases(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,bytes INTEGER NOT NULL,
    state TEXT NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL,committed INTEGER,identity TEXT,path TEXT,
    held INTEGER NOT NULL DEFAULT 0,pool_id TEXT,pool_group TEXT);
    CREATE TABLE files(identity TEXT PRIMARY KEY,bytes INTEGER NOT NULL,path TEXT,pool_group TEXT,physical INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE spill_volumes(device TEXT PRIMARY KEY,physical_group TEXT NOT NULL);
    CREATE TABLE drive_pools(pool_id TEXT PRIMARY KEY,path TEXT UNIQUE,backing_path TEXT,device TEXT,inode TEXT,backing_device TEXT,backing_inode TEXT,physical_group TEXT,rate INTEGER);
    CREATE TABLE drive_limits(owner TEXT,pool_id TEXT,ceiling INTEGER,signature TEXT,PRIMARY KEY(owner,pool_id));
    INSERT INTO policy VALUES('spill_used',0)`);
  const child = options.child ?? { pid: process.pid + 10000, killed: false, exitCode: null, stdin: { writable: true } } as ChildProcessWithoutNullStreams;
  const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId, processIds: [child.pid!] }],
    familyProcessIds: () => [process.pid, child.pid!, ...(options.extraProcesses ?? []).map(row => row.pid)], revision: () => 1,
    read: async ids => parseManagedMemoryInventory({ format: "omni-managed-memory-inventory", version: 1, rootPid: process.pid,
      rows: [{ pid: process.pid, parentPid: 0, rssBytes: 64 * mib, birthToken: "darwin:1700000000:0" },
        { pid: child.pid, parentPid: process.pid, rssBytes: 32 * mib, birthToken: "darwin:1700000001:0" },
        ...(options.extraProcesses ?? []).map(row => ({ parentPid: process.pid, ...row }))] }, process.pid, ids),
    publishOwnerProcessInventory: frame => { registry.publishOwnerProcessInventory(frame); } });
  registry.setRuntimeResidencyCollector(collect);
  let readingCallback: (() => Promise<void>) | undefined;
  const measure = async () => {
    await readingCallback?.();
    return { residency: await collect(), ownerMaximumBytes: 8 * gib, freeBytes: 32 * gib, heapAvailableBytes: 8 * gib };
  };
  const owner: ChatOutputTurnOwner = { brainId, turnId: options.turnId ?? "logical-turn", inputSha256: options.inputSha256 ?? "a".repeat(64) };
  const owners = new Map([["actual-main-entry", owner]]);
  const human = { id: "human", role: "human", turn_id: owner.turnId, content: "hello" };
  const message = { id: "reply", role: "brain", turn_id: owner.turnId, content: options.text ?? " \n𐐀€ exact\t" };
  const trace = { id: "trace", turn_id: owner.turnId, input_sha256: owner.inputSha256, parameter_checksum_after: "b".repeat(64), score: 1 };
  const receipt = { format: "omni-completed-chat-turn", formatVersion: 1, turnId: owner.turnId, inputSha256: owner.inputSha256,
    humanMessageId: human.id, brainMessageId: message.id, traceId: trace.id, inferenceCount: 1,
    parameterChecksumAfter: trace.parameter_checksum_after, committedAt: "2026-10-29T00:00:00Z" };
  const native = new DatabaseSync(join(brainDirectory, "engine", "conversation.sqlite3"));
  native.exec(`CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE entries(sequence INTEGER PRIMARY KEY,entry_key TEXT UNIQUE,kind TEXT,created_at TEXT,attention_epoch INTEGER,
      payload_json TEXT,payload_sha256 TEXT,previous_sha256 TEXT,row_sha256 TEXT)`);
  native.prepare("INSERT INTO meta VALUES('brain_id',?)").run(brainId); native.prepare("INSERT INTO meta VALUES('format','omni-neural-conversation-ledger')").run();
  let headSha256 = "0".repeat(64);
  for (const [sequence, kind, payload] of [[1, "message", human], [2, "message", message], [3, "trace", trace]] as const) {
    const raw = chatCanonical(payload).replace('"score":1,', '"score":1.0,');
    const createdAt = "2026-10-29T00:00:00Z", entryKey = `${kind}:${payload.id}`, payloadSha256 = chatHash(raw);
    const rowSha256 = chatHash(chatCanonical({ attentionEpoch: 0, createdAt, entryKey, kind, payloadSha256, previousSha256: headSha256, sequence }));
    native.prepare("INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)").run(sequence, entryKey, kind, createdAt, 0, raw, payloadSha256, headSha256, rowSha256);
    headSha256 = rowSha256;
  }
  native.close();
  const parentPath = join(brainDirectory, "engine", "brain.json");
  await writeFile(parentPath, chatCanonical({ brain_id: brainId, conversation: { headSequence: 3, headSha256 }, completed_chat_turns: [receipt] }));
  const parentSha256 = chatHash(await readFile(parentPath));
  const expectation = issueChatOutputReceiveExpectation({ owners, ownerKey: "actual-main-entry", owner, originalMethod: "chat",
    brainDirectory, registry, memoryReading: measure });
  if (options.bind !== false) expectation.bindRequest("actual-raw-rpc", "chat", child);
  const originalResult = { brainId, text: message.content, response: message.content, content: message.content,
    humanMessage: human, message, trace, turnReceipt: receipt, turnCommitted: true, actions: [] };
  const build = (rawId = "actual-raw-rpc", result: unknown = originalResult) => {
    const raw = chatCanonical(result).replace('"score":1,', '"score":1.0,');
    const delivery: ChatOutputDelivery = { format: "omni-chat-result-delivery", version: 1, brainId, originalRequestId: rawId,
      originalMethod: "chat", turnId: owner.turnId, inputSha256: owner.inputSha256, executionId: null,
      turnReceiptSha256: chatHash(chatCanonical(receipt)), parentSha256, resultSha256: chatHash(raw) };
    const body = Buffer.from(`${raw.slice(0, -1)},"chatDelivery":${chatCanonical(delivery)}}`);
    return { delivery, body, begin: checkedChatOutputReceiveBegin({ format: "omni-chat-output-receive", version: 1,
      phase: "begin", requestId: rawId, delivery, bodyBytes: body.length, bodyRawSha256: chatHash(body) }) };
  };
  const retirements: Array<() => Promise<void>> = [];
  return { root, brainDirectory, registry, db, child, owner, owners, expectation, parentPath, originalResult, build, measure,
    onReading(callback?: () => Promise<void>) { readingCallback = callback; },
    track(cleanup: () => Promise<void>) { retirements.push(cleanup); },
    reserve(bytes: number, current: () => void = () => undefined, reading = measure) {
      return registry.reserveHostReceive(brainId, child.pid!, bytes, chatOutputReceiveForecast(bytes), reading, current);
    },
    async close() {
      for (const cleanup of retirements.reverse()) await cleanup();
      await expectation.retryCleanup(); await registry.retryHostReceiveRetirements();
      db.close(); registry.close(); await rm(root, { recursive: true, force: true });
    } };
}

export function transferChatFrames(source: ReturnType<Awaited<ReturnType<typeof chatReceiveFixture>>["build"]>, receiveId: string,
  consume: (frame: unknown) => unknown, requestId = source.begin.requestId): unknown {
  for (let offset = 0; offset < source.body.length; offset += 32768) consume({ format: "omni-chat-output-receive", version: 1,
    phase: "chunk", requestId, receiveId, offset, dataBase64: source.body.subarray(offset, offset + 32768).toString("base64") });
  return consume({ format: "omni-chat-output-receive", version: 1, phase: "end", requestId, receiveId,
    bodyBytes: source.body.length, bodyRawSha256: source.begin.bodyRawSha256 });
}
