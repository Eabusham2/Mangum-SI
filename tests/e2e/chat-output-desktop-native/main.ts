/**
 * One hidden native Electron composition check for desktop chat-output custody.
 * The completed turn and source child are synthetic; all Electron actor/frame,
 * OS birth/RSS, Source/Registry/custody/Core and React adoption boundaries are
 * real. No brain/model/worker is created or loaded.
 */
import assert from "node:assert/strict";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, readFile, realpath, writeFile } from "node:fs/promises";
import { freemem } from "node:os";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { getHeapStatistics } from "node:v8";
import { app, BrowserWindow, ipcMain, type IpcMainInvokeEvent } from "electron";
import { EngineSupervisor, ENGINE_REQUEST_NO_DEADLINE } from "../../../src/main/engineSupervisor";
import { issueChatOutputReceiveExpectation, issueMainChatResultCustody, type ChatOutputTurnOwner } from "../../../src/main/chatOutputCustody";
import { acknowledgeDesktopChatCopy, desktopChatStreamPayload, DesktopChatReplyCopies, publishDesktopChatResult,
  registerDesktopChatStreamTargets, type ChatOutputDesktopEnvelope } from "../../../src/main/chatOutputDesktopSink";
import { SharedResourceRegistry, type HostReceiveMemoryReading } from "../../../src/main/sharedResourceRegistry";
import { createRuntimeResidencyCollector, requireIssuedGlobalResidency } from "../../../src/main/runtimeResidencyCollector";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory, type ManagedMemoryResidency } from "../../../src/main/managedMemoryInventory";
import { chatOutputReceiveForecast } from "../../../src/main/chatOutputReceive";
import type { ChatResult, ChatReplyCommittedStreamEvent } from "../../../src/shared/types";

const mib = 1024 ** 2, gib = 1024 ** 3;
const required = (name: string): string => {
  const value = process.env[name];
  if (!value) throw new Error(`Hidden desktop-output fixture requires ${name}.`);
  return resolve(value);
};
const root = required("OMNI_DESKTOP_NATIVE_ROOT"), repository = required("OMNI_DESKTOP_NATIVE_REPOSITORY");
const preload = required("OMNI_DESKTOP_NATIVE_PRELOAD"), html = required("OMNI_DESKTOP_NATIVE_HTML");
const sourceChildPath = required("OMNI_DESKTOP_NATIVE_SOURCE_CHILD"), nodeBinary = required("OMNI_DESKTOP_NATIVE_NODE");
const reportPath = required("OMNI_DESKTOP_NATIVE_REPORT"), protocolLog = required("OMNI_DESKTOP_NATIVE_PROTOCOL_LOG");
const digest = (value: Buffer | string): string => createHash("sha256").update(value).digest("hex");
const canonical = (value: unknown): string => {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value).sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0)
    .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}`;
  return JSON.stringify(value);
};
const pause = (milliseconds: number) => new Promise<void>(resolvePause => setTimeout(resolvePause, milliseconds));
function deferred<T>() {
  let resolveValue!: (value: T | PromiseLike<T>) => void, rejectValue!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => { resolveValue = resolvePromise; rejectValue = rejectPromise; });
  return { promise, resolve: resolveValue, reject: rejectValue };
}
async function within<T>(operation: Promise<T>, label: string, milliseconds = 12_000): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([operation, new Promise<T>((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error(`${label} exceeded its hidden native fixture deadline.`)), milliseconds);
    })]);
  } finally { if (timer) clearTimeout(timer); }
}

const channels = {
  acknowledge: "omni-fixture:desktop-output-acknowledge", stream: "omni-fixture:desktop-output-stream",
  terminal: "omni-fixture:desktop-output-terminal", terminalRequest: "omni-fixture:desktop-output-terminal-request",
  ready: "omni-fixture:desktop-output-ready", rendererFailure: "omni-fixture:desktop-output-renderer-failure"
} as const;

app.setName("Omni hidden native desktop-output check");
app.setPath("userData", join(root, "electron-profile"));
app.disableHardwareAcceleration();
if (process.platform === "darwin") app.setActivationPolicy("prohibited");

const started = performance.now(), phases: Array<{ phase: string; elapsedMs: number }> = [];
const mark = (phase: string): void => { phases.push({ phase, elapsedMs: performance.now() - started }); };
let window: BrowserWindow | undefined, sourceChild: ChildProcessWithoutNullStreams | undefined, engine: EngineSupervisor | undefined;
let registry: SharedResourceRegistry | undefined, database: DatabaseSync | undefined, unregisterTargets: (() => void) | undefined;
let shown = false, focused = false, rendererFailure: string | undefined, passed = false, errorText: string | undefined;
let result: ChatResult | undefined, terminalSinkId: string | undefined, earlySinkId: string | undefined, finishedCount = 0;
let lastResidency: ManagedMemoryResidency | undefined, finalReport: Record<string, unknown> = {};
const ready = deferred<void>(), earlyAck = deferred<void>(), terminalAck = deferred<void>(), finished = deferred<void>();
const acknowledgements: Array<Record<string, unknown>> = [];

async function writeReport(): Promise<void> {
  const report = { format: "omni-chat-output-native-electron-check", version: 1, passed,
    boundary: "native Electron actor/frame/process + real OS residency + React commit acknowledgement over a synthetic completed turn",
    neuralExecution: false, createdBrain: false, loadedBrain: false, training: false, quiz: false, visibleWindow: shown,
    focusedWindow: focused, phases, acknowledgements, ...finalReport, ...(rendererFailure ? { rendererFailure } : {}),
    ...(errorText ? { error: errorText } : {}), elapsedMs: performance.now() - started };
  await writeFile(reportPath, JSON.stringify(report, null, 2), { flag: "wx", mode: 0o600 });
}

async function run(): Promise<void> {
  await mkdir(join(root, "electron-profile"), { recursive: true, mode: 0o700 });
  await app.whenReady();
  if (process.platform === "darwin") app.dock?.hide();
  window = new BrowserWindow({ width: 640, height: 480, show: false, skipTaskbar: true, focusable: false,
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false, backgroundThrottling: false, preload } });
  window.on("show", () => { shown = true; }); window.on("focus", () => { focused = true; });
  assert.equal(window.isVisible(), false); mark("hidden-window-created");

  ipcMain.handle(channels.ready, () => { ready.resolve(); });
  ipcMain.handle(channels.rendererFailure, (_event, value: unknown) => {
    rendererFailure = typeof value === "string" ? value.slice(0, 1000) : "Unknown renderer failure";
    earlyAck.reject(new Error(rendererFailure)); terminalAck.reject(new Error(rendererFailure));
  });
  ipcMain.handle(channels.acknowledge, async (event: IpcMainInvokeEvent, input: unknown) => {
    const row = input as { receipt?: { sinkId?: unknown }; domCommitted?: unknown; domText?: unknown; rendererNowMs?: unknown };
    const sinkId = typeof row?.receipt?.sinkId === "string" ? row.receipt.sinkId : "";
    const actor = { senderId: event.sender.id, rendererPid: event.sender.getOSProcessId(),
      frameToken: event.senderFrame?.frameToken ?? "", frameProcessId: event.senderFrame?.processId ?? -1,
      topLevel: event.senderFrame === event.sender.mainFrame && event.senderFrame?.top === event.senderFrame };
    acknowledgements.push({ sinkId, domCommitted: row?.domCommitted === true, domText: String(row?.domText ?? ""),
      rendererNowMs: row?.rendererNowMs, actor, receivedAtMs: performance.now() - started });
    assert.equal(row?.domCommitted, true, "React must commit the exact copy before requesting its native ACK.");
    assert.match(String(row?.domText ?? ""), /exact native desktop copy/u);
    await acknowledgeDesktopChatCopy(event, row.receipt);
    if (sinkId === earlySinkId) earlyAck.resolve();
    else if (sinkId === terminalSinkId) terminalAck.resolve();
    else throw new Error("Renderer acknowledged a desktop sink that this hidden fixture did not issue.");
  });
  ipcMain.handle(channels.terminal, async (event: IpcMainInvokeEvent) => {
    if (!result) throw new Error("Terminal desktop publication arrived before the synthetic source was admitted.");
    const output = await publishDesktopChatResult(event, result);
    if (!output || typeof output !== "object" || !("format" in output) || output.format !== "omni-desktop-chat-result") {
      throw new Error("Native terminal publication did not return its desktop envelope.");
    }
    terminalSinkId = (output as ChatOutputDesktopEnvelope).receipt.sinkId; mark("terminal-envelope-returned");
    return output;
  });

  await window.loadFile(html); await within(ready.promise, "renderer subscription readiness");
  assert.equal(window.isVisible(), false); assert.equal(shown, false); mark("react-router-subscribed-hidden");
  const rendererPid = window.webContents.getOSProcessId();
  assert.ok(Number.isSafeInteger(rendererPid) && rendererPid > 0 && rendererPid !== process.pid);

  const brainDirectory = join(root, "brain"), engineDirectory = join(brainDirectory, "engine");
  await mkdir(engineDirectory, { recursive: true, mode: 0o700 });
  registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
  database = new DatabaseSync(registry.ledgerPath);
  database.exec(`CREATE TABLE leases(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,bytes INTEGER NOT NULL,
    state TEXT NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL,committed INTEGER,identity TEXT,path TEXT,
    held INTEGER NOT NULL DEFAULT 0,pool_id TEXT,pool_group TEXT);
    CREATE TABLE files(identity TEXT PRIMARY KEY,bytes INTEGER NOT NULL,path TEXT,pool_group TEXT,physical INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE spill_volumes(device TEXT PRIMARY KEY,physical_group TEXT NOT NULL);
    CREATE TABLE drive_pools(pool_id TEXT PRIMARY KEY,path TEXT UNIQUE,backing_path TEXT,device TEXT,inode TEXT,backing_device TEXT,backing_inode TEXT,physical_group TEXT,rate INTEGER);
    CREATE TABLE drive_limits(owner TEXT,pool_id TEXT,ceiling INTEGER,signature TEXT,PRIMARY KEY(owner,pool_id));
    INSERT OR REPLACE INTO policy VALUES('spill_used',0)`);

  const owner: ChatOutputTurnOwner = { brainId: "brain", turnId: "logical-turn", inputSha256: "a".repeat(64) };
  const human = { id: "human", role: "human", turn_id: owner.turnId, content: "synthetic fixture input" };
  const message = { id: "reply", role: "brain", turn_id: owner.turnId, content: "exact native desktop copy" };
  const trace = { id: "trace", turn_id: owner.turnId, input_sha256: owner.inputSha256,
    parameter_checksum_after: "b".repeat(64), score: 1 };
  const turnReceipt = { format: "omni-completed-chat-turn", formatVersion: 1, turnId: owner.turnId,
    inputSha256: owner.inputSha256, humanMessageId: human.id, brainMessageId: message.id, traceId: trace.id,
    inferenceCount: 1, parameterChecksumAfter: trace.parameter_checksum_after, committedAt: "2026-10-29T00:00:00Z" };
  const native = new DatabaseSync(join(engineDirectory, "conversation.sqlite3"));
  native.exec(`CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE entries(sequence INTEGER PRIMARY KEY,entry_key TEXT UNIQUE,kind TEXT,created_at TEXT,attention_epoch INTEGER,
      payload_json TEXT,payload_sha256 TEXT,previous_sha256 TEXT,row_sha256 TEXT)`);
  native.prepare("INSERT INTO meta VALUES('brain_id','brain')").run();
  native.prepare("INSERT INTO meta VALUES('format','omni-neural-conversation-ledger')").run();
  let headSha256 = "0".repeat(64);
  for (const [sequence, kind, payload] of [[1, "message", human], [2, "message", message], [3, "trace", trace]] as const) {
    const raw = canonical(payload).replace('"score":1,', '"score":1.0,');
    const createdAt = "2026-10-29T00:00:00Z", entryKey = `${kind}:${payload.id}`, payloadSha256 = digest(raw);
    const rowSha256 = digest(canonical({ attentionEpoch: 0, createdAt, entryKey, kind, payloadSha256, previousSha256: headSha256, sequence }));
    native.prepare("INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)").run(sequence, entryKey, kind, createdAt, 0, raw, payloadSha256, headSha256, rowSha256);
    headSha256 = rowSha256;
  }
  native.close();
  const parentPath = join(engineDirectory, "brain.json");
  await writeFile(parentPath, canonical({ brain_id: "brain", conversation: { headSequence: 3, headSha256 }, completed_chat_turns: [turnReceipt] }), { mode: 0o600 });
  const parentSha256 = digest(await readFile(parentPath));
  const sourceConfiguration = Buffer.from(JSON.stringify({ brainId: owner.brainId, turnId: owner.turnId,
    inputSha256: owner.inputSha256, parentSha256, turnReceipt,
    result: { brainId: "brain", text: message.content, response: message.content, content: message.content,
      humanMessage: human, message, trace, turnReceipt, turnCommitted: true, actions: [] } }), "utf8").toString("base64");
  sourceChild = spawn(nodeBinary, [sourceChildPath], { stdio: ["pipe", "pipe", "pipe"], windowsHide: true,
    env: { ...process.env, OMNI_DESKTOP_SOURCE_CONFIG: sourceConfiguration, OMNI_DESKTOP_SOURCE_PROTOCOL_LOG: protocolLog } });
  await within(new Promise<void>((resolveSpawn, rejectSpawn) => {
    if (sourceChild?.pid) resolveSpawn(); else sourceChild?.once("spawn", resolveSpawn);
    sourceChild?.once("error", rejectSpawn);
  }), "source child spawn");
  assert.ok(sourceChild.pid && sourceChild.pid !== process.pid); mark("synthetic-source-child-spawned");

  const launch = managedMemoryInventoryLaunch({ appPath: repository });
  const familyProcessIds = (): number[] => [...new Set([process.pid, rendererPid, sourceChild!.pid!,
    ...app.getAppMetrics().map(metric => metric.pid)])].sort((left, right) => left - right);
  const readResidency = async (ids: readonly number[]) => {
    const value = await readManagedMemoryInventory(launch, ids); lastResidency = value; return value;
  };
  const collect = createRuntimeResidencyCollector({ owners: () => [{ brainId: "brain", processIds: [sourceChild!.pid!] }],
    familyProcessIds, revision: () => 1, read: readResidency,
    publishOwnerProcessInventory: inventory => { registry!.publishOwnerProcessInventory(inventory); } });
  registry.setRuntimeResidencyCollector(collect);
  const stableResidency = async () => {
    let last: unknown;
    for (let attempt = 0; attempt < 5; attempt++) {
      try { return await collect(); } catch (error) { last = error; await pause(40); }
    }
    throw last;
  };
  const measure = async (): Promise<HostReceiveMemoryReading> => ({ residency: await stableResidency(), ownerMaximumBytes: 8 * gib,
    freeBytes: Math.max(1, Math.floor(freemem())), heapAvailableBytes: Math.max(1, Math.floor(getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed)) });
  registry.selectActiveRuntime("brain", gib, 8 * gib);
  const owners = new Map([["actual-main-entry", owner]]);
  const expectation = issueChatOutputReceiveExpectation({ owners, ownerKey: "actual-main-entry", owner, originalMethod: "chat",
    brainDirectory, registry, memoryReading: measure });
  engine = new EngineSupervisor({ appPath: root });
  (engine as unknown as { superviseChild(child: ChildProcessWithoutNullStreams): void }).superviseChild(sourceChild);
  engine.setChatOutputReceiveAdmission((begin, _pid, current) =>
    registry!.reserveHostReceive("brain", sourceChild!.pid!, begin.bodyBytes, chatOutputReceiveForecast(begin.bodyBytes), measure, current));
  const rawResult = await within(engine.request("chat", { brainId: "brain", streamId: owner.turnId }, ENGINE_REQUEST_NO_DEADLINE,
    undefined, "foreground", { requestId: "actual-main-request", brainId: "brain", turnId: owner.turnId,
      owner: "chat", label: "synthetic completed source only", chatOutputReceive: expectation }), "synthetic source transfer");
  const received = engine.chatOutputReceiveSource("brain", rawResult), storage = await registry.reserveHostResultStorage(received);
  const raw = rawResult as { humanMessage: typeof human; message: typeof message; trace: typeof trace };
  result = { brain: { id: "brain", messages: [], traces: [] }, humanMessage: raw.humanMessage,
    brainMessage: raw.message, trace: raw.trace } as unknown as ChatResult;
  const custody = issueMainChatResultCustody({ source: received, rawWorkerResult: rawResult, result, storage,
    expectation, engine, registry, memoryReading: measure, finished: async (_core, permit) => {
      expectation.requireConfigurationApplication(received.target, permit); finishedCount++; mark("core-finished-after-all-acks"); finished.resolve();
    } });
  mark("source-registry-custody-core-ready");

  const controller = {};
  unregisterTargets = registerDesktopChatStreamTargets(controller, () => [window!.webContents]);
  const copies = await DesktopChatReplyCopies.issue(controller, result);
  assert.ok(copies);
  const streamEvent: ChatReplyCommittedStreamEvent = { type: "chat-reply-committed", id: "early-native",
    brainId: "brain", turnId: owner.turnId, sequence: 1, createdAt: "2026-10-29T00:00:00Z",
    humanMessage: result.humanMessage, brainMessage: result.brainMessage, pendingActions: 0 };
  copies.bind(streamEvent);
  const streamPayload = desktopChatStreamPayload(streamEvent, window.webContents) as ChatReplyCommittedStreamEvent;
  assert.ok(streamPayload.desktopOutputCopy); earlySinkId = streamPayload.desktopOutputCopy.sinkId;
  window.webContents.send(channels.stream, streamPayload); await copies.emitted(); mark("early-copy-sent");
  await custody.acknowledgeWorker(); mark("source-delivery-receipt-acked");
  await within(earlyAck.promise, "early React commit ACK");
  assert.equal(finishedCount, 0, "An early stream ACK must not close the terminal producer.");
  mark("early-react-commit-acked-terminal-open");
  window.webContents.send(channels.terminalRequest);
  await within(terminalAck.promise, "terminal React commit ACK");
  await within(finished.promise, "Core completion after terminal ACK");
  assert.equal(finishedCount, 1); mark("terminal-react-commit-acked");

  const finalReading = await measure(), issued = requireIssuedGlobalResidency(finalReading.residency);
  assert.ok(lastResidency); const byPid = lastResidency!.byPid;
  const mainBirth = issued.familyBirths[String(process.pid)], rendererBirth = issued.familyBirths[String(rendererPid)];
  const sourceBirth = issued.familyBirths[String(sourceChild.pid!)];
  assert.ok(mainBirth && rendererBirth && sourceBirth);
  assert.ok((byPid[String(process.pid)] ?? 0) > 0 && (byPid[String(rendererPid)] ?? 0) > 0 && (byPid[String(sourceChild.pid!)] ?? 0) > 0);
  assert.equal(window.isVisible(), false); assert.equal(shown, false); assert.equal(focused, false);
  assert.notEqual(earlySinkId, terminalSinkId); assert.equal(acknowledgements.length, 2);
  assert.ok(acknowledgements.every(row => row.domCommitted === true));
  const leaseCount = Number(database.prepare("SELECT COUNT(*) AS n FROM leases").get()!.n);
  const ramLeaseCount = Number(database.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n);
  const fileCount = Number(database.prepare("SELECT COUNT(*) AS n FROM files").get()!.n);
  assert.equal(ramLeaseCount, 0); assert.equal(fileCount, 1);
  const protocolMethods = (await readFile(protocolLog, "utf8")).trim().split("\n").filter(Boolean);
  assert.deepEqual(protocolMethods.slice(0, 3), ["chat", "chat_output_receive_control", "chat_result_delivery_receipt"]);
  assert.equal(rendererFailure, undefined);
  finalReport = { pids: { main: process.pid, renderer: rendererPid, syntheticSourceChild: sourceChild.pid },
    processBirths: { main: mainBirth, renderer: rendererBirth, syntheticSourceChild: sourceBirth },
    residentBytes: { main: byPid[String(process.pid)], renderer: byPid[String(rendererPid)], syntheticSourceChild: byPid[String(sourceChild.pid!)] },
    sampledFamilyProcesses: lastResidency.inventory.rows.length, sampledFamilyResidentBytes: finalReading.residency.familyResidentBytes,
    electronMetrics: app.getAppMetrics().map(metric => ({ pid: metric.pid, type: metric.type })),
    senderFrame: { webContentsId: window.webContents.id, frameToken: window.webContents.mainFrame.frameToken,
      frameProcessId: window.webContents.mainFrame.processId, rendererPid },
    receipts: { earlySinkId, terminalSinkId, distinct: earlySinkId !== terminalSinkId },
    rawBody: { bytes: received.bodyBytes, sha256: received.bodyRawSha256, resultSha256: received.target.resultSha256 },
    ledger: { leases: leaseCount, ramLeases: ramLeaseCount, files: fileCount }, protocolMethods,
    actualReactCommitBeforeAck: acknowledgements.every(row => row.domCommitted === true), finalCompletions: finishedCount,
    limitations: ["synthetic completed turn", "synthetic non-neural source child", "no Python neural worker", "no brain load/create/train",
      "no learned quality claim", "single local Electron/OS run", "not packaged-app or cross-platform proof"] };
  passed = true;
}

async function cleanup(): Promise<void> {
  unregisterTargets?.();
  for (const channel of Object.values(channels)) ipcMain.removeHandler(channel);
  try {
    if (engine && sourceChild && sourceChild.exitCode === null && !sourceChild.killed) {
      await within(engine.request("fixture_shutdown", {}, 3000, undefined, "background",
        { requestId: "fixture-shutdown", owner: "system", label: "fixture source shutdown" }), "source child shutdown", 4000);
      await pause(25);
    }
  } catch { /* A retained failure report still records the earlier protocol boundary. */ }
  if (sourceChild && sourceChild.exitCode === null && !sourceChild.killed) sourceChild.kill("SIGTERM");
  try { window?.destroy(); } catch { /* Closing a hidden failed harness is best effort. */ }
  try { database?.close(); } catch { /* Report the original evidence failure. */ }
  try { registry?.close(); } catch { /* Report the original evidence failure. */ }
}

run().catch(error => { errorText = error instanceof Error ? `${error.name}: ${error.message}\n${error.stack ?? ""}` : String(error); })
  .finally(async () => {
    try { await cleanup(); } catch (error) { errorText ??= error instanceof Error ? `${error.name}: ${error.message}` : String(error); passed = false; }
    if (errorText) passed = false;
    try { await writeReport(); } catch (error) { process.stderr.write(`Could not persist native fixture report: ${String(error)}\n`); passed = false; }
    app.exit(passed ? 0 : 1);
  });

app.on("window-all-closed", () => undefined);
