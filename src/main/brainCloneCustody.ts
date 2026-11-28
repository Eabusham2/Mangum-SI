import { createHash, randomUUID } from "node:crypto";
import { isSideChatForkId } from "../shared/sideChat";
import { constants, closeSync, fstatSync, lstatSync, openSync, readSync, type BigIntStats } from "node:fs";
import { lstat, mkdir, open, readdir, realpath, rename, rm, rmdir, unlink } from "node:fs/promises";
import { join, resolve } from "node:path";
import { performance } from "node:perf_hooks";

const FORMAT = "omni-owned-incomplete-clone-1";
const MARKER = ".omni-clone-owner.json";
const UUID = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/;
const SESSION = randomUUID(), BIRTH = String(performance.timeOrigin), issuance = {};
export type BrainCloneDirectoryIdentity = Readonly<{ device: string; inode: string; birth: string }>;
type Identity = BrainCloneDirectoryIdentity;
type Kind = "fork" | "duplicate" | "import";
interface Record {
  format: typeof FORMAT; operationId: string; targetId: string; sourceId: string;
  kind: Kind; ownerPid: number; phase: "prepared" | "copying" | "complete";
  root: string; rootIdentity?: Identity; targetIdentity?: Identity;
  ownerBirthToken?: string; ownerSession?: string; writerUnwound?: true;
  accountingOperationId?: string; expectedFinalDocumentSha256?: string;
  removal?: { stage: "quarantined" | "removed"; method: "quarantine" | "empty-prepared" };
}
export interface BrainCloneOperationBinding {
  readonly operationId: string; readonly sourceId: string; readonly targetId: string; readonly kind: Kind;
  readonly root: string; readonly rootIdentity: Identity; readonly targetIdentity: Identity;
  readonly ownerPid: number; readonly ownerBirthToken: string; readonly ownerSession: string;
}
export interface BrainCloneRemovalBinding extends BrainCloneOperationBinding { readonly accountingOperationId?: string; }
export interface BrainCloneAbortResult { readonly state: "published" | "removed" | "retained"; }
type HandleOperations = {
  binding: Readonly<BrainCloneOperationBinding>; validate(): Promise<void>;
  complete(beforePublication?: () => Promise<void>): Promise<void>; abort(): Promise<Readonly<BrainCloneAbortResult>>;
  writerUnwound(): Promise<void>; referenceAccounting(operationId: string): Promise<void>; expectPublication(sha256: string): Promise<void>;
};
const handles = new WeakMap<BrainCloneHandle, HandleOperations>();
const proofs = new WeakMap<BrainCloneRemovalProof, { binding: Readonly<BrainCloneRemovalBinding>; require(): void }>();
const intents = new WeakMap<BrainCloneRemovalIntent, { binding: Readonly<BrainCloneRemovalBinding>; require(): void }>();

/** An actual Repository reservation, never a handle reconstructed from journal JSON. */
export class BrainCloneHandle {
  constructor(key: object, operations: HandleOperations) {
    if (key !== issuance) throw new Error("Clone custody handle has no private issuer.");
    handles.set(this, operations); Object.freeze(this);
  }
  binding(): Readonly<BrainCloneOperationBinding> { requireBrainCloneHandle(this); return handles.get(this)!.binding; }
  async validate(): Promise<void> { requireBrainCloneHandle(this); await handles.get(this)!.validate(); }
  async complete(beforePublication?: () => Promise<void>): Promise<void> {
    requireBrainCloneHandle(this); await handles.get(this)!.complete(beforePublication);
  }
  async abort(): Promise<Readonly<BrainCloneAbortResult>> { requireBrainCloneHandle(this); return handles.get(this)!.abort(); }
  async writerUnwound(): Promise<void> { requireBrainCloneHandle(this); await handles.get(this)!.writerUnwound(); }
  async referenceAccounting(operationId: string): Promise<void> { requireBrainCloneHandle(this); await handles.get(this)!.referenceAccounting(operationId); }
  async expectPublication(sha256: string): Promise<void> { requireBrainCloneHandle(this); await handles.get(this)!.expectPublication(sha256); }
}
export function requireBrainCloneHandle(value: unknown): asserts value is BrainCloneHandle {
  if (!(value instanceof BrainCloneHandle) || !handles.has(value)) throw new Error("Clone custody needs its actual privately issued reservation.");
}
/** Cleanup-only authority: no Source, process, RAM or runtime grant. */
export class BrainCloneRemovalProof {
  constructor(key: object, binding: Readonly<BrainCloneRemovalBinding>, require: () => void) {
    if (key !== issuance) throw new Error("Clone removal proof has no private issuer.");
    proofs.set(this, { binding, require }); Object.freeze(this);
  }
  binding(): Readonly<BrainCloneRemovalBinding> { requireBrainCloneRemovalProof(this); return proofs.get(this)!.binding; }
  require(): void { requireBrainCloneRemovalProof(this); proofs.get(this)!.require(); }
}
export function requireBrainCloneRemovalProof(value: unknown): asserts value is BrainCloneRemovalProof {
  if (!(value instanceof BrainCloneRemovalProof) || !proofs.has(value)) throw new Error("Removal accounting needs its actual privately issued absence proof.");
}
/** Pre-removal accounting-fate check, never an imported or runtime capability. */
export class BrainCloneRemovalIntent {
  constructor(key: object, binding: Readonly<BrainCloneRemovalBinding>, require: () => void) {
    if (key !== issuance) throw new Error("Clone removal intent has no private issuer.");
    intents.set(this, { binding, require }); Object.freeze(this);
  }
  binding(): Readonly<BrainCloneRemovalBinding> { requireBrainCloneRemovalIntent(this); return intents.get(this)!.binding; }
  require(): void { requireBrainCloneRemovalIntent(this); intents.get(this)!.require(); }
}
export function requireBrainCloneRemovalIntent(value: unknown): asserts value is BrainCloneRemovalIntent {
  if (!(value instanceof BrainCloneRemovalIntent) || !intents.has(value)) throw new Error("Removal authorization needs its actual privately issued intent.");
}
export class BrainCloneTargetExistsError extends Error {
  constructor(key: object, readonly targetId: string) {
    if (key !== issuance) throw new Error("Clone collision has no reservation issuer.");
    super("The clone/import target already exists."); this.name = "BrainCloneTargetExistsError";
  }
}
export interface BrainCloneCustodyOptions {
  /** Test-only injection; renderer/model operands never select liveness. */
  ownerPid?: number;
  isOwnerAlive?(pid: number): boolean | Promise<boolean>;
  /** False retains the journal until installation-private cleanup is available. */
  removed?(targetId: string): Promise<boolean | void>;
  /** Resolve exact installation accounting BEFORE any rename/removal. */
  beforeRemove?(intent: BrainCloneRemovalIntent): Promise<boolean | void>;
  removedProof?(proof: BrainCloneRemovalProof): Promise<boolean | void>;
  warning?(error: unknown): void;
}
const missing = (error: unknown) => (error as NodeJS.ErrnoException)?.code === "ENOENT";
const same = (left?: Identity, right?: Identity) => Boolean(left && right && left.device === right.device && left.inode === right.inode && left.birth === right.birth);
const validIdentity = (value: unknown): value is Identity => Boolean(value && typeof value === "object" &&
  Object.keys(value).sort().join(",") === "birth,device,inode" &&
  Object.values(value).every(value => typeof value === "string" && /^\d+$/.test(value)));
function fromStat(row: { dev: bigint; ino: bigint; birthtimeNs: bigint }): Identity {
  return Object.freeze({ device: String(row.dev), inode: String(row.ino), birth: String(row.birthtimeNs) });
}
async function identity(path: string): Promise<Identity> {
  const row = await lstat(path, { bigint: true });
  if (!row.isDirectory() || row.isSymbolicLink()) throw new Error("Clone custody target is not an owned directory.");
  return fromStat(row);
}
function syncIdentity(path: string): Identity {
  const row = lstatSync(path, { bigint: true });
  if (!row.isDirectory() || row.isSymbolicLink()) throw new Error("Clone cleanup directory was redirected.");
  return fromStat(row);
}
function sameFile(left: BigIntStats, right: BigIntStats): boolean {
  return left.dev === right.dev && left.ino === right.ino && left.birthtimeNs === right.birthtimeNs && left.size === right.size &&
    left.mode === right.mode && left.nlink === right.nlink && left.mtimeNs === right.mtimeNs && left.ctimeNs === right.ctimeNs;
}
function requireFile(path: string, expected: BigIntStats): void {
  const named = lstatSync(path, { bigint: true });
  if (!named.isFile() || named.isSymbolicLink() || !sameFile(named, expected)) throw new Error("Installation publication/custody file changed; cleanup retained.");
}
async function readSnapshot(path: string): Promise<{ value: unknown; stat: BigIntStats }> {
  const info = await lstat(path, { bigint: true });
  if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n || info.size > 16_384n) throw new Error("Clone custody record is not a private bounded file.");
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const opened = await file.stat({ bigint: true });
    if (!opened.isFile() || opened.dev !== info.dev || opened.ino !== info.ino || opened.size !== info.size || opened.nlink !== 1n)
      throw new Error("Clone custody record changed while opening.");
    // Never read to EOF after only a prior size check: a concurrently grown
    // record must not create an unbounded readFile allocation before refusal.
    const bytes = Buffer.alloc(Number(opened.size));
    let offset = 0;
    while (offset < bytes.length) {
      const { bytesRead } = await file.read(bytes, offset, bytes.length - offset, offset);
      if (!bytesRead) throw new Error("Clone custody record changed while reading.");
      offset += bytesRead;
    }
    const after = await file.stat({ bigint: true }), named = await lstat(path, { bigint: true });
    if (after.size !== opened.size || after.mtimeNs !== opened.mtimeNs ||
        after.ctimeNs !== opened.ctimeNs || after.nlink !== 1n || named.isSymbolicLink() ||
        named.dev !== after.dev || named.ino !== after.ino || named.ctimeNs !== after.ctimeNs)
      throw new Error("Clone custody record changed while reading.");
    return { value: JSON.parse(bytes.toString("utf8")), stat: after };
  } finally { await file.close(); }
}
async function read(path: string): Promise<unknown> { return (await readSnapshot(path)).value; }
async function syncDirectory(path: string): Promise<void> {
  // Windows does not expose a portable directory fsync through Node.
  if (process.platform === "win32") return;
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try { await file.sync(); } finally { await file.close(); }
}
async function publish(path: string, value: unknown, stagingDirectory: string, beforePublication?: () => Promise<void>): Promise<void> {
  const temporary = join(stagingDirectory, `.record-${randomUUID()}.tmp`);
  const file = await open(temporary, "wx", 0o600);
  try { await file.writeFile(JSON.stringify(value)); await file.sync(); } finally { await file.close(); }
  try {
    if (beforePublication) await beforePublication();
    await rename(temporary, path); await syncDirectory(stagingDirectory);
  }
  finally { await unlink(temporary).catch(error => { if (!missing(error)) throw error; }); }
}
function live(pid: number): boolean {
  try { process.kill(pid, 0); return true; }
  catch (error) { return (error as NodeJS.ErrnoException).code !== "ESRCH"; }
}
function checked(value: unknown, root: string, operationId: string): Record {
  const row = value as Record;
  const keys = new Set(["format", "operationId", "targetId", "sourceId", "kind", "ownerPid", "phase", "root", "targetIdentity",
    "rootIdentity", "ownerBirthToken", "ownerSession", "writerUnwound", "accountingOperationId", "expectedFinalDocumentSha256", "removal"]);
  if (!row || typeof row !== "object" || Array.isArray(row) || Object.keys(row).some(key => !keys.has(key)) ||
      row.format !== FORMAT || row.operationId !== operationId || !UUID.test(operationId) ||
      typeof row.sourceId !== "string" || !ID.test(row.sourceId) || typeof row.targetId !== "string" ||
      !(row.kind === "import" ? ID.test(row.targetId) : UUID.test(row.targetId) || row.kind === "fork" && isSideChatForkId(row.targetId)) ||
      (row.kind !== "import" && row.sourceId === row.targetId) || row.root !== root ||
      !["fork", "duplicate", "import"].includes(row.kind) || !["prepared", "copying", "complete"].includes(row.phase) ||
      !Number.isSafeInteger(row.ownerPid) || row.ownerPid < 1 ||
      row.targetIdentity !== undefined && !validIdentity(row.targetIdentity) || row.rootIdentity !== undefined && !validIdentity(row.rootIdentity) ||
      row.ownerBirthToken !== undefined && (typeof row.ownerBirthToken !== "string" || !/^\d+(?:\.\d+)?$/.test(row.ownerBirthToken)) ||
      row.ownerSession !== undefined && (typeof row.ownerSession !== "string" || !UUID.test(row.ownerSession)) ||
      row.writerUnwound !== undefined && row.writerUnwound !== true ||
      row.accountingOperationId !== undefined && row.accountingOperationId !== operationId ||
      row.expectedFinalDocumentSha256 !== undefined && (typeof row.expectedFinalDocumentSha256 !== "string" || !SHA.test(row.expectedFinalDocumentSha256)) ||
      row.removal !== undefined && (!row.removal || Object.keys(row.removal).sort().join(",") !== "method,stage" ||
        !["quarantined", "removed"].includes(row.removal.stage) || !["quarantine", "empty-prepared"].includes(row.removal.method) ||
        row.removal.method === "empty-prepared" && row.removal.stage !== "removed" || row.phase === "complete"))
    throw new Error("Clone custody identity is invalid; nothing was removed.");
  if (row.phase !== "prepared" && !row.targetIdentity) throw new Error("Clone custody has no exact target identity.");
  if ((row.kind === "import" || row.accountingOperationId) && (!row.rootIdentity || !row.ownerBirthToken || !row.ownerSession))
    throw new Error("Installation cleanup has no exact durable owner/root binding.");
  return row;
}
function binding(record: Record): Readonly<BrainCloneOperationBinding> {
  if (!record.rootIdentity || !record.targetIdentity || !record.ownerBirthToken || !record.ownerSession)
    throw new Error("Clone custody has no complete immutable reservation binding.");
  return Object.freeze({ operationId: record.operationId, sourceId: record.sourceId, targetId: record.targetId, kind: record.kind,
    root: record.root, rootIdentity: Object.freeze({ ...record.rootIdentity }), targetIdentity: Object.freeze({ ...record.targetIdentity }),
    ownerPid: record.ownerPid, ownerBirthToken: record.ownerBirthToken, ownerSession: record.ownerSession });
}
function immutable(record: Record): string {
  return JSON.stringify([record.operationId, record.sourceId, record.targetId, record.kind, record.root,
    record.rootIdentity, record.targetIdentity, record.ownerPid, record.ownerBirthToken, record.ownerSession]);
}
/** Full exact document hash using bounded scratch, never rich Brain hydration. */
async function documentSnapshot(directory: string, hash = true): Promise<{ sha256?: string; requireAt(directory: string): void }> {
  const path = join(directory, "brain.json");
  const named = await lstat(path, { bigint: true }).catch(error => { if (missing(error)) return undefined; throw error; });
  if (!named) return { requireAt: current => {
    try { lstatSync(join(current, "brain.json")); throw new Error("Installation publication appeared during cleanup admission."); }
    catch (error) { if (!missing(error)) throw error; }
  } };
  if (!named.isFile() || named.isSymbolicLink() || named.nlink !== 1n || named.size > BigInt(Number.MAX_SAFE_INTEGER))
    throw new Error("Installation publication document is not a private regular file; preserved for review.");
  if (!hash) return { requireAt: current => requireFile(join(current, "brain.json"), named) };
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const before = await file.stat({ bigint: true });
    if (!before.isFile() || before.dev !== named.dev || before.ino !== named.ino || before.size !== named.size ||
        before.mtimeNs !== named.mtimeNs || before.ctimeNs !== named.ctimeNs || before.nlink !== 1n)
      throw new Error("Installation publication changed while opening; preserved for review.");
    const scratch = Buffer.allocUnsafe(32_768), digest = createHash("sha256");
    let offset = 0;
    while (offset < Number(before.size)) {
      const { bytesRead } = await file.read(scratch, 0, Math.min(scratch.length, Number(before.size) - offset), offset);
      if (!bytesRead) throw new Error("Installation publication changed while hashing; preserved for review.");
      digest.update(scratch.subarray(0, bytesRead)); offset += bytesRead;
    }
    const after = await file.stat({ bigint: true }), current = await lstat(path, { bigint: true });
    if (after.size !== before.size || after.mtimeNs !== before.mtimeNs || after.ctimeNs !== before.ctimeNs || after.nlink !== 1n ||
        current.isSymbolicLink() || current.dev !== before.dev || current.ino !== before.ino || current.ctimeNs !== before.ctimeNs)
      throw new Error("Installation publication changed while hashing; preserved for review.");
    return { sha256: digest.digest("hex"), requireAt: current => requireFile(join(current, "brain.json"), after) };
  } finally { await file.close(); }
}
async function documentSha(directory: string): Promise<string | undefined> { return (await documentSnapshot(directory)).sha256; }
function requireJournal(record: Record, directory: string, directoryIdentity: Identity): void {
  if (!same(syncIdentity(record.root), record.rootIdentity) || !same(syncIdentity(directory), directoryIdentity))
    throw new Error("Installation cleanup repository identity changed.");
  const path = join(directory, `${record.operationId}.json`), named = lstatSync(path, { bigint: true });
  if (!named.isFile() || named.isSymbolicLink() || named.nlink !== 1n || named.size > 16_384n)
    throw new Error("Installation cleanup journal is not a private bounded file.");
  const fd = openSync(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const opened = fstatSync(fd, { bigint: true });
    if (!sameFile(opened, named)) throw new Error("Installation cleanup journal changed.");
    const bytes = Buffer.alloc(Number(named.size));
    let offset = 0;
    while (offset < bytes.length) {
      const n = readSync(fd, bytes, offset, bytes.length - offset, offset);
      if (!n) throw new Error("Installation cleanup journal changed.");
      offset += n;
    }
    const value = checked(JSON.parse(bytes.toString("utf8")), record.root, record.operationId), after = fstatSync(fd, { bigint: true });
    const selected = lstatSync(path, { bigint: true });
    if (JSON.stringify(value) !== JSON.stringify(record) || !sameFile(after, opened) || selected.isSymbolicLink() || !sameFile(selected, opened))
      throw new Error("Installation cleanup journal disposition changed.");
  } finally { closeSync(fd); }
}

/** Durable custody is separate from brain contents and never inferred from a name alone. */
export class BrainCloneCustody {
  constructor(private readonly root: string, private readonly options: BrainCloneCustodyOptions = {}) {}
  private async paths() {
    const root = await realpath(resolve(this.root)), directory = join(root, ".clone-operations");
    await mkdir(directory, { recursive: true, mode: 0o700 }); await identity(directory);
    if (await realpath(directory) !== directory) throw new Error("Clone custody directory cannot be redirected.");
    return { root, directory };
  }
  private async requireRoot(record: Record): Promise<void> {
    if (await realpath(resolve(this.root)) !== record.root || record.rootIdentity && !same(await identity(record.root), record.rootIdentity))
      throw new Error("Installation repository identity changed; nothing was removed.");
  }
  private async marker(target: string, record: Record): Promise<boolean> {
    try { return immutable(checked(await read(join(target, MARKER)), record.root, record.operationId)) === immutable(record); }
    catch (error) { if (missing(error)) return false; throw error; }
  }
  async begin(sourceId: string, targetId: string, kind: "fork" | "duplicate"): Promise<BrainCloneHandle> {
    if (kind !== "fork" && kind !== "duplicate") throw new Error("Clone reservation needs an explicit fork or duplicate kind.");
    return this.reserve(sourceId, targetId, kind);
  }
  async beginImport(sourceId: string, targetId: string): Promise<BrainCloneHandle> { return this.reserve(sourceId, targetId, "import"); }
  private async reserve(sourceId: string, targetId: string, kind: Kind): Promise<BrainCloneHandle> {
    const paths = await this.paths(), operationId = randomUUID(), path = join(paths.directory, `${operationId}.json`);
    let record = checked({ format: FORMAT, operationId, sourceId, targetId, kind,
      ownerPid: this.options.ownerPid ?? process.pid, ownerBirthToken: BIRTH, ownerSession: SESSION,
      phase: "prepared", root: paths.root, rootIdentity: await identity(paths.root) }, paths.root, operationId);
    const target = join(paths.root, targetId);
    try { await lstat(target); throw new BrainCloneTargetExistsError(issuance, targetId); } catch (error) { if (!missing(error)) throw error; }
    await publish(path, record, paths.directory);
    try { await mkdir(target, { mode: 0o700 }); }
    catch (error) {
      await unlink(path); // This call never owned a pre-existing target.
      if ((error as NodeJS.ErrnoException).code === "EEXIST") throw new BrainCloneTargetExistsError(issuance, targetId);
      throw error;
    }
    try {
      record = { ...record, targetIdentity: await identity(target) }; await publish(path, record, paths.directory);
      await publish(join(target, MARKER), record, paths.directory); await syncDirectory(target);
      record = { ...record, phase: "copying" }; await publish(path, record, paths.directory);
    } catch (error) { await this.cleanup(record, paths.directory, true).catch(reason => this.options.warning?.(reason)); throw error; }
    const issued = binding(record);
    let settled: "published" | "removed" | undefined, pending: Promise<unknown> = Promise.resolve();
    const serial = <T>(run: () => Promise<T>): Promise<T> => {
      const next = pending.then(run); pending = next.catch(() => undefined); return next;
    };
    const current = async (): Promise<Record> => {
      await this.requireRoot(record);
      const selected = checked(await read(path), paths.root, operationId);
      if (immutable(selected) !== immutable(record)) throw new Error("Installation reservation changed; preserved for review.");
      record = selected; return selected;
    };
    const update = async (change: Partial<Record>): Promise<void> => {
      const selected = await current();
      if (settled || selected.phase !== "copying" || selected.removal || selected.writerUnwound)
        throw new Error("Installation no longer accepts publication/accounting changes.");
      record = { ...selected, ...change }; await publish(path, record, paths.directory);
    };
    return new BrainCloneHandle(issuance, { binding: issued,
      validate: () => serial(async () => {
        const selected = await current();
        if (selected.removal || !same(await identity(target), selected.targetIdentity) || !await this.marker(target, selected))
          throw new Error("Installation lost its exact unpublished target custody.");
      }),
      referenceAccounting: id => serial(async () => {
        if (id !== operationId) throw new Error("Installation accounting reference belongs to another operation.");
        await update({ accountingOperationId: id });
      }),
      expectPublication: sha256 => serial(async () => {
        if (typeof sha256 !== "string" || !SHA.test(sha256)) throw new Error("Installation needs an exact final-document SHA256.");
        const selected = await current();
        if (selected.expectedFinalDocumentSha256 && selected.expectedFinalDocumentSha256 !== sha256)
          throw new Error("Installation cannot replace its original final-document publication selector.");
        await update({ expectedFinalDocumentSha256: sha256 });
      }),
      writerUnwound: () => serial(async () => {
        if (settled) return;
        const selected = await current();
        if (!selected.writerUnwound) { record = { ...selected, writerUnwound: true }; await publish(path, record, paths.directory); }
      }),
      complete: beforePublication => serial(async () => {
        if (settled === "published") return;
        if (settled === "removed") throw new Error("Removed installation cannot be published.");
        const selected = await current();
        if (selected.removal || !same(await identity(target), selected.targetIdentity) || !await this.marker(target, selected))
          throw new Error("Clone target custody changed before completion.");
        if (selected.kind === "import" && !selected.expectedFinalDocumentSha256)
          throw new Error("Import publication requires its exact final-document selector before completion.");
        if (selected.expectedFinalDocumentSha256 && await documentSha(target) !== selected.expectedFinalDocumentSha256)
          throw new Error("Installation final document differs from its publication selector.");
        const completed = { ...selected, phase: "complete" as const };
        await publish(path, completed, paths.directory, beforePublication); record = completed; settled = "published";
        await this.cleanup(record, paths.directory, true).catch(error => this.options.warning?.(error));
      }),
      abort: () => serial(async () => {
        if (settled) return Object.freeze({ state: settled });
        const selected = await current();
        // Publication is resolved first inside cleanup, even for a writer
        // which has not yet acknowledged unwind after its final-write error.
        const result = await this.cleanup(selected, paths.directory, Boolean(selected.writerUnwound) ||
          selected.kind !== "import" && !selected.accountingOperationId);
        if (result.state !== "retained") settled = result.state;
        return result;
      })
    });
  }
  private async removalIntent(record: Record, directory: string, publication: Awaited<ReturnType<typeof documentSnapshot>>): Promise<{
    intent: BrainCloneRemovalIntent; advanceJournal(next: Record): void;
  }> {
    const target = join(record.root, record.targetId), quarantine = join(directory, `discard-${record.operationId}`);
    const original = await identity(target).then(() => target).catch(error => { if (missing(error)) return quarantine; throw error; });
    const marker = await readSnapshot(join(original, MARKER)).catch(error => { if (missing(error)) return undefined; throw error; });
    if (marker && immutable(checked(marker.value, record.root, record.operationId)) !== immutable(record))
      throw new Error("Installation cleanup marker belongs to another reservation.");
    if (!marker && record.phase !== "prepared" && record.removal?.stage !== "quarantined")
      throw new Error("Incomplete clone lost custody; preserved for review.");
    const directoryIdentity = await identity(directory);
    let selected = record;
    const require = (): void => {
      requireJournal(selected, directory, directoryIdentity);
      const targetIdentity = (() => { try { return syncIdentity(target); } catch (error) { if (missing(error)) return undefined; throw error; } })();
      const heldIdentity = (() => { try { return syncIdentity(quarantine); } catch (error) { if (missing(error)) return undefined; throw error; } })();
      if (Boolean(targetIdentity) === Boolean(heldIdentity) || !same(targetIdentity ?? heldIdentity, record.targetIdentity))
        throw new Error("Installation removal intent lost its exact target/quarantine custody.");
      const current = targetIdentity ? target : quarantine;
      if (marker) requireFile(join(current, MARKER), marker.stat);
      else {
        try { lstatSync(join(current, MARKER)); throw new Error("Installation cleanup marker appeared during admission."); }
        catch (error) { if (!missing(error)) throw error; }
      }
      publication.requireAt(current);
    };
    const immutableBinding = Object.freeze({ ...binding(record), ...(record.accountingOperationId ? { accountingOperationId: record.accountingOperationId } : {}) });
    const intent = new BrainCloneRemovalIntent(issuance, immutableBinding, require); intent.require();
    return { intent, advanceJournal: next => {
      // Only our own durable quarantine disposition may advance. Source,
      // marker and publication baselines remain the ORIGINAL verified facts.
      if (immutable(next) !== immutable(record) || JSON.stringify({ ...next, removal: undefined }) !== JSON.stringify({ ...selected, removal: undefined }) ||
          next.removal?.stage !== "quarantined" || next.removal.method !== "quarantine")
        throw new Error("Installation intent cannot rebaseline its source/publication authority.");
      selected = next;
    } };
  }
  private async removalProof(record: Record, directory: string): Promise<BrainCloneRemovalProof> {
    const target = join(record.root, record.targetId), quarantine = join(directory, `discard-${record.operationId}`);
    const directoryIdentity = await identity(directory);
    const immutableBinding = Object.freeze({ ...binding(record), ...(record.accountingOperationId ? { accountingOperationId: record.accountingOperationId } : {}) });
    const require = (): void => {
      requireJournal(record, directory, directoryIdentity);
      if (record.removal?.stage !== "removed") throw new Error("Installation has no durable removal disposition.");
      for (const candidate of [target, quarantine]) {
        try { lstatSync(candidate); throw new Error("Installation cleanup path is no longer absent."); }
        catch (error) { if (!missing(error)) throw error; }
      }
    };
    const proof = new BrainCloneRemovalProof(issuance, immutableBinding, require); proof.require(); return proof;
  }
  private async cleanup(input: Record, directory: string, writerUnwound = false): Promise<Readonly<BrainCloneAbortResult>> {
    let record = input;
    await this.requireRoot(record);
    const target = join(record.root, record.targetId), quarantine = join(directory, `discard-${record.operationId}`);
    const path = join(directory, `${record.operationId}.json`);
    const targetIdentity = await identity(target).catch(error => { if (missing(error)) return undefined; throw error; });
    const held = await identity(quarantine).catch(error => { if (missing(error)) return undefined; throw error; });
    if (targetIdentity && !same(targetIdentity, record.targetIdentity)) throw new Error("Incomplete clone target was replaced; preserved for review.");
    if (held && !same(held, record.targetIdentity)) throw new Error("Clone cleanup target changed; quarantine preserved for review.");
    // A lost final-write ACK never converts published data into a removable
    // partial installation. An ambiguous publication read refuses cleanup.
    const publication = targetIdentity || held ? await documentSnapshot(targetIdentity ? target : quarantine, Boolean(record.expectedFinalDocumentSha256)) : undefined;
    const published = record.expectedFinalDocumentSha256 && publication?.sha256 === record.expectedFinalDocumentSha256;
    if (record.phase === "complete" || published) {
      if (held) throw new Error("Published installation is retained in quarantine for explicit recovery; nothing was removed.");
      if (published && record.phase !== "complete") { record = { ...record, phase: "complete" }; await publish(path, record, directory); }
      if (targetIdentity && await this.marker(target, record)) { await unlink(join(target, MARKER)); await syncDirectory(target); }
      await unlink(path).catch(error => { if (!missing(error)) throw error; }); await syncDirectory(directory);
      return Object.freeze({ state: "published" });
    }
    if ((record.kind === "import" || record.accountingOperationId) && !writerUnwound)
      throw new Error("Installation writer must unwind before cleanup; exact custody retained.");
    let authorization: { intent: BrainCloneRemovalIntent; advanceJournal(next: Record): void } | undefined;
    if (publication && record.rootIdentity && record.ownerSession && record.ownerBirthToken) {
      // An absent/unknown accounting manifest must retain BYTES, not merely a
      // charge after deletion. Even no-reference operations may have reached
      // Registry PREPARED immediately before journaling their reference.
      if (record.accountingOperationId && !this.options.beforeRemove) return Object.freeze({ state: "retained" });
      authorization = await this.removalIntent(record, directory, publication);
      if (await this.options.beforeRemove?.(authorization.intent) === false) return Object.freeze({ state: "retained" });
      authorization.intent.require();
    }
    if (targetIdentity) {
      if (!record.targetIdentity) throw new Error("Prepared clone has no durable target identity; preserved for review.");
      if (held || record.removal) throw new Error("Installation cleanup has conflicting target/quarantine custody.");
      if (!await this.marker(target, record)) {
        if (record.phase !== "prepared") throw new Error("Incomplete clone lost custody; preserved for review.");
        authorization?.intent.require();
        await rmdir(target); // An unmarked target can only be removed if empty.
        record = { ...record, removal: { stage: "removed", method: "empty-prepared" } }; await publish(path, record, directory);
      } else {
        authorization?.intent.require();
        await rename(target, quarantine); await syncDirectory(record.root); await syncDirectory(directory);
      }
    }
    const remaining = await identity(quarantine).catch(error => { if (missing(error)) return undefined; throw error; });
    if (remaining) {
      if (!same(remaining, record.targetIdentity) || record.removal?.stage === "removed") throw new Error("Clone quarantine was replaced; preserved for review.");
      if (!record.removal) {
        if (!await this.marker(quarantine, record)) throw new Error("Clone quarantine lost its exact ownership marker.");
        record = { ...record, removal: { stage: "quarantined", method: "quarantine" } }; await publish(path, record, directory);
        authorization?.advanceJournal(record);
      }
      // Recheck the SAME pre-admission frontier after relocation/journaling,
      // never hash a mutated document and silently accept a fresh baseline.
      authorization?.intent.require();
      if (!authorization && record.expectedFinalDocumentSha256 && await documentSha(quarantine) === record.expectedFinalDocumentSha256)
        throw new Error("Published installation is retained in quarantine; nothing was removed.");
      await rm(quarantine, { recursive: true, force: false }); await syncDirectory(directory);
    }
    if (!record.removal && (record.kind === "import" || record.accountingOperationId))
      throw new Error("Installation disappeared without a durable removal disposition; accounting retained for review.");
    if (record.removal?.stage === "quarantined") {
      record = { ...record, removal: { ...record.removal, stage: "removed" } }; await publish(path, record, directory);
    }
    if (record.removal && record.rootIdentity && record.targetIdentity) {
      const proof = await this.removalProof(record, directory);
      if (record.accountingOperationId && !this.options.removedProof || await this.options.removedProof?.(proof) === false)
        return Object.freeze({ state: "retained" });
      proof.require();
    }
    if (record.targetIdentity && await this.options.removed?.(record.targetId) === false) return Object.freeze({ state: "retained" });
    await unlink(path).catch(error => { if (!missing(error)) throw error; }); await syncDirectory(directory);
    return Object.freeze({ state: "removed" });
  }
  async recover(): Promise<void> {
    const paths = await this.paths();
    for (const entry of await readdir(paths.directory, { withFileTypes: true })) {
      if (!entry.isFile() || !UUID.test(entry.name.replace(/\.json$/, "")) || !entry.name.endsWith(".json")) continue;
      try {
        const record = checked(await read(join(paths.directory, entry.name)), paths.root, entry.name.slice(0, -5));
        if (record.phase !== "complete" && await (this.options.isOwnerAlive ?? live)(record.ownerPid)) continue;
        await this.cleanup(record, paths.directory, true); // Proven owner death grants cleanup only.
      } catch (error) { this.options.warning?.(error); }
    }
  }
  async pending(targetId: string): Promise<boolean> {
    if (!ID.test(targetId)) return false;
    const paths = await this.paths(), target = join(paths.root, targetId);
    try {
      const marker = await read(join(target, MARKER)) as Record;
      if (!marker || typeof marker.operationId !== "string" || !UUID.test(marker.operationId)) throw new Error("Invalid clone visibility custody.");
      const record = checked(await read(join(paths.directory, `${marker.operationId}.json`)), paths.root, marker.operationId);
      await this.requireRoot(record);
      return record.phase !== "complete" && record.targetId === targetId && same(await identity(target), record.targetIdentity) && await this.marker(target, record);
    } catch (error) { if (missing(error)) return false; throw error; }
  }
}
