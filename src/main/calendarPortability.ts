import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdir, open, opendir, realpath } from "node:fs/promises";
import { isAbsolute, join, resolve } from "node:path";
import { freemem } from "node:os";
import { getHeapStatistics } from "node:v8";
import { writeMutableFileIsolated } from "./mutableFileIsolation";

export const CALENDAR_RECEIPT_MAX_BYTES = 24 * 1024 * 1024;
export interface CalendarCustodyHooks { signal?: AbortSignal; checkDisk?(bytes: number): Promise<void> }
const boundaries = new Map<string, Promise<unknown>>();
/** Serialize owned receipt publication and an entire validate-plus-capture snapshot, never provider I/O. */
export async function withCalendarWorkspaceBoundary<T>(root: string, operation: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  signal?.throwIfAborted();
  const key = await canonicalRoot(root), previous = boundaries.get(key) ?? Promise.resolve();
  let started = false;
  const next = previous.catch(() => undefined).then(async () => {
    signal?.throwIfAborted(); started = true;
    const result = await operation(); signal?.throwIfAborted(); return result;
  });
  boundaries.set(key, next);
  const cleanup = (): void => { if (boundaries.get(key) === next) boundaries.delete(key); };
  void next.then(cleanup, cleanup);
  if (!signal) return next;
  return new Promise<T>((resolveResult, rejectResult) => {
    // Running capture/write owns its cleanup until settled; only queued work can return immediately.
    const abort = (): void => { if (!started) rejectResult(signal.reason ?? new Error("Calendar history transfer was cancelled.")); };
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) abort();
    void next.then(value => { signal.removeEventListener("abort", abort); resolveResult(value); }, error => {
      signal.removeEventListener("abort", abort); rejectResult(error);
    });
  });
}
interface Custody { brainId: string; operationId: string; originalSha256: string }
interface Receipt {
  relative: string; raw: Buffer; sha256: string; row: Record<string, unknown>; data: Record<string, unknown>;
  brainId: string; operationId: string; custody: Custody[];
}
const OWNER = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, SHA = /^[a-f0-9]{64}$/;
const hash = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
const operationId = (owner: string, requestId: string): string => hash(`omni-calendar\0${owner}\0${requestId}`);
export function safeCalendarWorkspacePath(value: string): boolean {
  return /^calendar-operations\/(?:[a-f0-9]{64}\.json|archives\/[a-f0-9]{64}\.json)$/.test(value);
}
function owner(value: unknown): string {
  if (typeof value !== "string" || !OWNER.test(value)) throw new Error("Calendar history has an invalid owner or connection identity.");
  return value;
}
function exact(value: unknown, allowed: readonly string[], required: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      Object.keys(value).some(key => !allowed.includes(key)) || required.some(key => !Object.prototype.hasOwnProperty.call(value, key)))
    throw new Error("Calendar history contains undeclared or private operational fields.");
  return value as Record<string, unknown>;
}
function text(value: unknown, maximum: number): string {
  if (typeof value !== "string" || !value.trim() || value.length > maximum || /[\u0000-\u001f\u007f]/.test(value))
    throw new Error("Calendar history has invalid bounded receipt text.");
  return value;
}
function jsonBudget(value: unknown, depth = 0, budget = { nodes: 0 }): void {
  if (depth > 64 || ++budget.nodes > 250000) throw new Error("Calendar history JSON exceeds its bounded complexity.");
  if (typeof value === "number" && !Number.isFinite(value)) throw new Error("Calendar history contains a nonfinite JSON number.");
  if (Array.isArray(value)) { for (const child of value) jsonBudget(child, depth + 1, budget); }
  else if (value && typeof value === "object") for (const child of Object.values(value)) jsonBudget(child, depth + 1, budget);
}
function checkReceipt(relative: string, raw: Buffer): Receipt {
  if (raw.length < 2 || raw.length > CALENDAR_RECEIPT_MAX_BYTES) throw new Error("Calendar history exceeds its bounded receipt size.");
  let value: unknown;
  try { value = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)); }
  catch { throw new Error("Calendar history is not a complete UTF-8 JSON receipt."); }
  jsonBudget(value);
  const row = exact(value, ["format", "version", "brainId", "authority", "action", "connectionId", "provider", "observedAt", "untrustedTaskData", "data", "inherited", "resumable", "automaticRetry", "custody"],
    ["format", "version", "brainId", "authority", "action", "connectionId", "provider", "observedAt", "untrustedTaskData", "data"]);
  const brainId = owner(row.brainId); owner(row.connectionId);
  if (row.format !== "omni-calendar" || row.version !== 1 || row.authority !== "historical-not-live" || row.untrustedTaskData !== true ||
      !["create", "update", "delete"].includes(String(row.action)) || !["google", "outlook", "caldav"].includes(String(row.provider)))
    throw new Error("Calendar history is not a dormant provider-effect receipt.");
  if (typeof row.observedAt !== "string" || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/.test(row.observedAt) ||
      !Number.isFinite(Date.parse(row.observedAt)) || new Date(row.observedAt).toISOString() !== row.observedAt)
    throw new Error("Calendar history has an invalid observation instant.");
  if (row.inherited !== undefined && row.inherited !== true || row.resumable !== undefined && row.resumable !== false ||
      row.automaticRetry !== undefined && row.automaticRetry !== false)
    throw new Error("Calendar history cannot carry live replay or automatic retry authority.");
  const data = exact(row.data, ["operationId", "requestId", "state", "dispatched", "automaticRetry", "result", "message"], ["operationId", "requestId", "state", "dispatched"]);
  const id = text(data.operationId, 64), request = text(data.requestId, 256);
  if (!SHA.test(id) || !["pending", "complete", "failed", "uncertain"].includes(String(data.state)) || typeof data.dispatched !== "boolean")
    throw new Error("Calendar history operation identity/state is invalid.");
  if (data.automaticRetry !== undefined && data.automaticRetry !== false) throw new Error("Calendar history cannot restore automatic provider retries.");
  if (data.message !== undefined) text(data.message, 65536);
  if (data.result !== undefined) {
    // Provider event bodies and their human text stay unsanitized task data.
    // Credential/configuration objects are not valid result-wrapper operands.
    const result = exact(data.result, ["event", "etag", "deleted", "eventId"], []);
    if (result.event !== undefined && (!result.event || typeof result.event !== "object" || Array.isArray(result.event)) ||
        result.etag !== undefined && result.etag !== null && typeof result.etag !== "string" ||
        result.deleted !== undefined && result.deleted !== true || result.eventId !== undefined && typeof result.eventId !== "string")
      throw new Error("Calendar history provider result wrapper is invalid.");
  }
  const custody: Custody[] = [];
  if (row.custody !== undefined) {
    if (!Array.isArray(row.custody) || !row.custody.length || row.custody.length > 1024 || row.inherited !== true || row.resumable !== false || row.automaticRetry !== false)
      throw new Error("Calendar history custody must remain inherited and nonresumable.");
    for (const value of row.custody) {
      const item = exact(value, ["brainId", "operationId", "originalSha256"], ["brainId", "operationId", "originalSha256"]);
      if (item.operationId !== id || typeof item.originalSha256 !== "string" || !SHA.test(item.originalSha256)) throw new Error("Calendar history custody identity is invalid.");
      custody.push({ brainId: owner(item.brainId), operationId: id, originalSha256: item.originalSha256 });
    }
  }
  if (operationId(custody[0]?.brainId ?? brainId, request) !== id) throw new Error("Calendar receipt identity is bound to another original brain/request.");
  const sha256 = hash(raw), expected = relative.split("/").at(-1)!.slice(0, -5);
  if (expected !== (relative.includes("/archives/") ? sha256 : id)) throw new Error("Calendar history filename/checksum disagrees with its receipt.");
  return { relative, raw, sha256, row, data, brainId, operationId: id, custody };
}
async function exists(path: string): Promise<boolean> {
  try { await lstat(path); return true; } catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return false; throw error; }
}
async function directory(path: string): Promise<void> {
  const info = await lstat(path);
  if (!isAbsolute(path) || !info.isDirectory() || info.isSymbolicLink() || await realpath(path) !== resolve(path) ||
      process.getuid && info.uid !== process.getuid()) throw new Error("Calendar history must stay in an owned real directory without links.");
}
async function canonicalRoot(root: string): Promise<string> {
  const info = await lstat(root);
  if (!isAbsolute(root) || !info.isDirectory() || info.isSymbolicLink() || process.getuid && info.uid !== process.getuid())
    throw new Error("Calendar history must stay in an owned real directory without links.");
  // System ancestor aliases (macOS /var -> /private/var) are not links inside the owned workspace.
  const canonical = await realpath(root); await directory(canonical); return canonical;
}
async function checkedRoot(root: string): Promise<void> { await directory(root); }
async function* paths(root: string, hooks: CalendarCustodyHooks, archive = false): AsyncGenerator<string> {
  hooks.signal?.throwIfAborted();
  const prefix = archive ? "calendar-operations/archives" : "calendar-operations", path = join(root, ...prefix.split("/"));
  if (!await exists(path)) return;
  await directory(path);
  for await (const entry of await opendir(path)) {
    hooks.signal?.throwIfAborted();
    if (!archive && entry.name === "archives" && entry.isDirectory()) { yield* paths(root, hooks, true); continue; }
    const relative = `${prefix}/${entry.name}`;
    if (!entry.isFile() || entry.isSymbolicLink() || !safeCalendarWorkspacePath(relative)) throw new Error("Calendar history has an undeclared, linked or uncommitted payload.");
    yield relative;
  }
}
async function read(root: string, relative: string, hooks: CalendarCustodyHooks): Promise<Receipt> {
  hooks.signal?.throwIfAborted(); if (!safeCalendarWorkspacePath(relative)) throw new Error("Unsafe calendar history path.");
  await checkedRoot(root); await directory(join(root, "calendar-operations"));
  if (relative.includes("/archives/")) await directory(join(root, "calendar-operations", "archives"));
  const path = join(root, ...relative.split("/")), before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1n || process.getuid && before.uid !== BigInt(process.getuid()) ||
      before.size < 2n || before.size > BigInt(CALENDAR_RECEIPT_MAX_BYTES)) throw new Error("Calendar history must be a bounded private regular receipt without links.");
  const needed = Number(before.size) * 12 + 65536;
  if (needed > freemem() || needed > getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) throw new Error("Calendar history awaits admitted transfer RAM.");
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  let raw: Buffer;
  try {
    const opened = await file.stat({ bigint: true });
    if (opened.dev !== before.dev || opened.ino !== before.ino || opened.size !== before.size || opened.nlink !== 1n) throw new Error("Calendar receipt changed before reading.");
    const buffer = Buffer.alloc(Number(before.size) + 1); let used = 0;
    while (used < buffer.length) {
      hooks.signal?.throwIfAborted(); const part = await file.read(buffer, used, buffer.length - used, used);
      if (!part.bytesRead) break; used += part.bytesRead;
    }
    const after = await file.stat({ bigint: true });
    if (used !== Number(before.size) || after.size !== before.size || after.mtimeNs !== before.mtimeNs || after.ctimeNs !== before.ctimeNs || after.nlink !== 1n)
      throw new Error("Calendar receipt changed during its bounded read.");
    const current = await lstat(path, { bigint: true });
    if (current.dev !== before.dev || current.ino !== before.ino) throw new Error("Calendar receipt path changed during reading.");
    raw = buffer.subarray(0, used);
  } finally { await file.close(); }
  hooks.signal?.throwIfAborted(); return checkReceipt(relative, raw);
}
async function validate(root: string, owners: readonly string[], hooks: CalendarCustodyHooks): Promise<void> {
  for (const id of owners) owner(id); await checkedRoot(root);
  for await (const relative of paths(root, hooks)) {
    const receipt = await read(root, relative, hooks);
    if (!relative.includes("/archives/") && !owners.includes(receipt.brainId)) throw new Error("Calendar history belongs to another brain.");
    for (const entry of receipt.custody) {
      const archived = await read(root, `calendar-operations/archives/${entry.originalSha256}.json`, hooks);
      if (archived.brainId !== entry.brainId || archived.operationId !== entry.operationId) throw new Error("Calendar original receipt provenance disagrees with its custody.");
    }
  }
}
/** Validate dormant task data only. Device connections, credentials and operation SQLite are never portable. */
export async function validateCalendarWorkspace(root: string, brainId: string, hooks: CalendarCustodyHooks = {}): Promise<void> {
  owner(brainId); hooks.signal?.throwIfAborted();
  if (!await exists(join(root, "calendar-operations"))) return;
  await validate(await canonicalRoot(root), [brainId], hooks);
}
async function ensureDirectory(root: string, archive: boolean): Promise<void> {
  await checkedRoot(root);
  const path = join(root, "calendar-operations");
  if (!await exists(path)) await mkdir(path, { mode: 0o700 });
  await directory(path);
  if (archive) {
    const target = join(path, "archives"); if (!await exists(target)) await mkdir(target, { mode: 0o700 }); await directory(target);
  }
}
async function write(root: string, relative: string, raw: Buffer, hooks: CalendarCustodyHooks): Promise<void> {
  hooks.signal?.throwIfAborted(); await hooks.checkDisk?.(raw.length + 4096); hooks.signal?.throwIfAborted();
  await ensureDirectory(root, relative.includes("/archives/"));
  const target = join(root, ...relative.split("/"));
  if (await exists(target)) await read(root, relative, hooks);
  await writeMutableFileIsolated(target, raw, 0o600); hooks.signal?.throwIfAborted();
}
async function archive(root: string, receipt: Receipt, hooks: CalendarCustodyHooks): Promise<void> {
  const relative = `calendar-operations/archives/${receipt.sha256}.json`, target = join(root, ...relative.split("/"));
  if (await exists(target)) { if ((await read(root, relative, hooks)).sha256 !== receipt.sha256) throw new Error("Calendar original receipt archive collision."); return; }
  await write(root, relative, receipt.raw, hooks);
}
async function inherited(root: string, receipt: Receipt, targetBrainId: string, hooks: CalendarCustodyHooks): Promise<Receipt> {
  if (receipt.brainId === targetBrainId && receipt.row.inherited === true) return receipt;
  await archive(root, receipt, hooks);
  const custody = [...receipt.custody, { brainId: receipt.brainId, operationId: receipt.operationId, originalSha256: receipt.sha256 }];
  const row = { ...receipt.row, brainId: targetBrainId, inherited: true, resumable: false, automaticRetry: false, custody };
  return checkReceipt(receipt.relative, Buffer.from(JSON.stringify(row)));
}

/** Exact original bytes remain archived; the current-owner projection never restores a live operation. */
export async function rekeyCalendarWorkspace(root: string, sourceBrainId: string, targetBrainId: string, hooks: CalendarCustodyHooks = {}): Promise<void> {
  owner(sourceBrainId); owner(targetBrainId); hooks.signal?.throwIfAborted();
  if (!await exists(join(root, "calendar-operations"))) return;
  root = await canonicalRoot(root); await validate(root, [sourceBrainId, targetBrainId], hooks);
  for await (const relative of paths(root, hooks)) {
    if (relative.includes("/archives/")) continue;
    const receipt = await read(root, relative, hooks);
    if (receipt.brainId === targetBrainId && sourceBrainId !== targetBrainId && !receipt.custody.some(entry => entry.brainId === sourceBrainId))
      throw new Error("Calendar rekey cannot adopt an unrelated destination-owned projection.");
    const projection = await inherited(root, receipt, targetBrainId, hooks);
    if (projection.sha256 !== receipt.sha256) await write(root, relative, projection.raw, hooks);
  }
  await validateCalendarWorkspace(root, targetBrainId, hooks);
}

/** Every conflicting raw variant survives; identical observations are idempotent and no provider action is replayed. */
export async function mergeCalendarWorkspace(sourceRoot: string, targetRoot: string, sourceBrainId: string, targetBrainId: string, hooks: CalendarCustodyHooks = {}): Promise<void> {
  owner(sourceBrainId); owner(targetBrainId); await validateCalendarWorkspace(sourceRoot, sourceBrainId, hooks); await validateCalendarWorkspace(targetRoot, targetBrainId, hooks);
  if (!await exists(join(sourceRoot, "calendar-operations"))) return;
  sourceRoot = await canonicalRoot(sourceRoot); targetRoot = await canonicalRoot(targetRoot);
  // Copy provenance first: interruption must not publish a projection whose originals are still on the source only.
  for await (const relative of paths(sourceRoot, hooks)) if (relative.includes("/archives/")) await archive(targetRoot, await read(sourceRoot, relative, hooks), hooks);
  for await (const relative of paths(sourceRoot, hooks)) {
    if (relative.includes("/archives/")) continue;
    const incoming = await read(sourceRoot, relative, hooks);
    const projection = await inherited(targetRoot, incoming, targetBrainId, hooks), destination = join(targetRoot, ...relative.split("/"));
    if (!await exists(destination)) { await write(targetRoot, relative, projection.raw, hooks); continue; }
    const current = await read(targetRoot, relative, hooks);
    if (current.sha256 === projection.sha256) continue;
    await archive(targetRoot, current, hooks); await archive(targetRoot, projection, hooks);
    const currentTime = Date.parse(String(current.row.observedAt)), incomingTime = Date.parse(String(projection.row.observedAt));
    if (incomingTime > currentTime || incomingTime === currentTime && projection.sha256 < current.sha256) await write(targetRoot, relative, projection.raw, hooks);
  }
  await validateCalendarWorkspace(targetRoot, targetBrainId, hooks);
}
