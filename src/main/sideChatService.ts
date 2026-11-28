import { randomUUID } from "node:crypto";
import { mkdir, lstat, writeFile, rename, unlink } from "node:fs/promises";
import { join } from "node:path";
import type { SideChatDecision, SideChatDock, SideChatRetainedTurn, SideChatSnapshot, SideChatTurn } from "../shared/sideChat";
import { isSideChatForkId } from "../shared/sideChat";

export interface SideChatTurnResult { text: string; retained: SideChatRetainedTurn[]; }
export interface SideChatRuntime {
  readonly forkId?: string;
  send(input: string, retained: SideChatRetainedTurn[], turnId: string): Promise<SideChatTurnResult>;
  merge(turns: SideChatTurn[], retained: SideChatRetainedTurn[]): Promise<void>;
  dispose(): Promise<void>;
}
export class SideChatUnconfirmedMerge extends Error {
  constructor(cause: unknown) {
    super(`Side chat merge needs confirmation. The temporary fork was kept. ${cause instanceof Error ? cause.message : String(cause)}`);
  }
}
interface Session {
  snapshot: SideChatSnapshot; retained: SideChatRetainedTurn[];
  runtime?: SideChatRuntime; current?: Promise<unknown>; finishing?: Promise<void>;
  effect?: SideChatDecision;
}
interface Options {
  parent(id: string): Promise<{ name: string; directory: string }>;
  start(parentId: string): Promise<SideChatRuntime>;
  admit(parentId: string, bytes: number): Promise<void>;
  checkDisk(path: string, bytes: number): Promise<unknown>;
}
const idPattern = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const shape = <T,>(value: T): T => structuredClone(value);
const text = (value: unknown, allowEmpty: boolean): string => {
  if (typeof value !== "string" || value.includes("\0") ||
    /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(value) ||
    !allowEmpty && !value.trim()) throw new Error("Enter a valid side chat message.");
  return value;
};

export function requireSideChatTurnResult(value: unknown, retained: SideChatRetainedTurn[], turnId: string): asserts value is SideChatTurnResult {
  const response = value as Partial<SideChatTurnResult> | null, rows = response?.retained;
  if (!Array.isArray(rows) || rows.at(-1)?.id !== turnId || typeof response?.text !== "string" || rows.length > retained.length + 1 ||
      rows.some((row, index) => !row || !Array.isArray(row.tokens) || !row.tokens.length ||
        row.tokens.some((token: unknown) => typeof token !== "number" || !Number.isSafeInteger(token) || token < 0) ||
        index < rows.length - 1 && JSON.stringify(row) !== JSON.stringify(retained[retained.length - rows.length + 1 + index])))
    throw new Error("The native side chat returned a different retained-context owner.");
}

/** The renderer never receives the temporary brain identity or numeric tokens. */
export class SideChatService {
  private readonly sessions = new Map<string, Session>();
  private readonly opening = new Map<string, Promise<SideChatSnapshot>>();
  private readonly listeners = new Set<(snapshot: SideChatSnapshot) => void>();
  private closing = false;
  constructor(private readonly options: Options) {}
  subscribe(listener: (snapshot: SideChatSnapshot) => void) { this.listeners.add(listener); return () => this.listeners.delete(listener); }
  private emit(session: Session) {
    for (const listener of this.listeners) try { listener(shape(session.snapshot)); } catch { /* renderer authority is read-only */ }
  }
  private find(id: string) {
    const session = this.sessions.get(id);
    if (!session) throw new Error("This temporary side chat is no longer open.");
    return session;
  }
  get(id: string) { return shape(this.find(id).snapshot); }
  current(parentId: string) {
    const found = [...this.sessions.values()].find(session => session.snapshot.parentId === parentId);
    return found ? shape(found.snapshot) : undefined;
  }
  open(parentId: string, firstQuestion: string = ""): Promise<SideChatSnapshot> {
    if (this.closing || typeof parentId !== "string" || !idPattern.test(parentId) || isSideChatForkId(parentId))
      return Promise.reject(new Error("A side chat must open from a main brain."));
    const current = this.current(parentId);
    if (current) return Promise.resolve(current);
    const pending = this.opening.get(parentId);
    if (pending) return pending;
    const draft = text(firstQuestion, true);
    const operation = (async () => {
      const parent = await this.options.parent(parentId);
      if (this.closing) throw new Error("Omni is closing.");
      await this.options.admit(parentId, Buffer.byteLength(draft) * 4 + 16384);
      if (this.closing) throw new Error("Omni is closing.");
      const snapshot: SideChatSnapshot = { id: randomUUID(), parentId, title: `${parent.name} · Side chat`,
        createdAt: new Date().toISOString(), draft, turns: [], retainedTurnIds: [], state: "open", detached: false };
      const session: Session = { snapshot, retained: [] };
      this.sessions.set(snapshot.id, session); this.emit(session);
      return shape(snapshot);
    })();
    this.opening.set(parentId, operation);
    void operation.finally(() => { if (this.opening.get(parentId) === operation) this.opening.delete(parentId); }).catch(() => undefined);
    return operation;
  }
  setDetached(id: string, detached: boolean, draft?: string, dock?: SideChatDock) {
    const session = this.find(id);
    if (draft !== undefined && !session.current && !session.finishing) session.snapshot.draft = text(draft, true);
    session.snapshot.detached = detached;
    if (!detached && dock !== undefined) session.snapshot.dock = dock;
    else delete session.snapshot.dock;
    this.emit(session);
  }
  send(id: string, input: string): Promise<SideChatSnapshot> {
    const session = this.find(id), snapshot = session.snapshot;
    const message = text(input, false).trim();
    if (this.closing || snapshot.state !== "open" || session.current || session.finishing || snapshot.mergePending || session.effect)
      return Promise.reject(new Error("Wait for the current side chat operation."));
    snapshot.state = "sending"; delete snapshot.error; snapshot.draft = message; this.emit(session);
    const operation = (async () => {
      try {
        const bytes = Buffer.byteLength(JSON.stringify({ turns: snapshot.turns, retained: session.retained, message }));
        await this.options.admit(snapshot.parentId, bytes * 6 + 32768);
        session.runtime ??= await this.options.start(snapshot.parentId);
        const turnId = randomUUID();
        const response = await session.runtime.send(message, session.retained, turnId);
        requireSideChatTurnResult(response, session.retained, turnId);
        session.retained = response.retained;
        snapshot.retainedTurnIds = response.retained.map(row => row.id);
        snapshot.turns.push({ id: turnId, input: message, output: response.text, at: new Date().toISOString() });
        snapshot.draft = ""; snapshot.state = "open"; this.emit(session);
        return shape(snapshot);
      } catch (error) {
        snapshot.state = "open"; snapshot.error = error instanceof Error ? error.message : String(error);
        this.emit(session); throw error;
      }
    })();
    session.current = operation;
    void operation.finally(() => { if (session.current === operation) session.current = undefined; }).catch(() => undefined);
    return operation;
  }
  finish(id: string, decision: SideChatDecision): Promise<void> {
    if (decision !== "close" && decision !== "merge") return Promise.reject(new Error("Choose Close or Merge to main."));
    const session = this.find(id), snapshot = session.snapshot;
    if (session.finishing) return session.finishing;
    if (decision === "close" && snapshot.mergeUnconfirmed)
      return Promise.reject(new Error("Retry the unconfirmed merge before disposing of its temporary fork."));
    if (session.effect && session.effect !== decision)
      return Promise.reject(new Error("The first close decision was already applied. Finish its cleanup."));
    const operation = (async () => {
      try {
        await session.current?.catch(() => undefined);
        delete snapshot.error; snapshot.state = decision === "merge" ? "merging" : "closing"; this.emit(session);
        if (!session.effect) {
          if (decision === "close") await this.archive(snapshot);
          else if (session.runtime && snapshot.turns.length) {
            snapshot.mergePending = true;
            await session.runtime.merge(snapshot.turns, session.retained);
          }
          session.effect = decision;
          delete snapshot.mergeUnconfirmed;
          snapshot.mergePending = true; // disable sends if final disposal needs a retry
        }
        await session.runtime?.dispose();
        snapshot.state = "closed"; this.emit(session); this.sessions.delete(id);
      } catch (error) {
        if (error instanceof SideChatUnconfirmedMerge) snapshot.mergeUnconfirmed = true;
        snapshot.state = "open"; snapshot.error = error instanceof Error ? error.message : String(error);
        this.emit(session); throw error;
      }
    })();
    session.finishing = operation;
    void operation.finally(() => { if (session.finishing === operation) session.finishing = undefined; }).catch(() => undefined);
    return operation;
  }
  private async archive(snapshot: SideChatSnapshot) {
    const parent = await this.options.parent(snapshot.parentId);
    const directory = join(parent.directory, "sidechat");
    await mkdir(directory, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
    const owned = await lstat(directory);
    if (!owned.isDirectory() || owned.isSymbolicLink()) throw new Error("Side chat archive must use the brain's local sidechat directory.");
    const at = new Date().toISOString();
    const name = `${at.replace(/[:.]/g, "-")}-${snapshot.id}.json`;
    const destination = join(directory, name);
    const contents = JSON.stringify({ format: "omni-side-chat", version: 1, parentId: snapshot.parentId, createdAt: snapshot.createdAt,
      closedAt: at, turns: snapshot.turns }, null, 2);
    await this.options.checkDisk(directory, Buffer.byteLength(contents) + 65536);
    const temporary = join(directory, `.${name}.tmp`);
    try {
      await writeFile(temporary, contents, { flag: "wx", mode: 0o600, flush: true });
      await rename(temporary, destination);
    } finally { await unlink(temporary).catch(() => undefined); }
  }
  async close() {
    this.closing = true;
    await Promise.allSettled([...this.opening.values()]);
    await Promise.all([...this.sessions.entries()].flatMap(([id, value]) => value.finishing
      ? [value.finishing] : value.snapshot.mergeUnconfirmed ? [] : [this.finish(id, value.effect ?? "close")]));
  }
}
