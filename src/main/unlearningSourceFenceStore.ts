import { createHash, randomUUID } from "node:crypto";
import { lstat, mkdir, open, readFile, rename, unlink } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { setImmediate as yieldHost } from "node:timers/promises";
import type { NativeUnlearningSourceCutoffs, NativeUnlearningSourceSelection, UnlearningSourceFenceSnapshot } from "../shared/unlearningSources";

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/;
const STORES = new Set(["host-message", "host-trace", "host-action", "host-evidence", "activity-journal", "native-message", "native-trace", "native-action"]);
const tails = new Map<string, Promise<unknown>>();
export type AutomaticTextSourceMatcher = (contentSha256: string, text?: string, signal?: AbortSignal) => boolean | Promise<boolean>;
type SourceMatcher = (store: NativeUnlearningSourceSelection["store"], logicalId: string, payloadSha256: string, turnId?: string) => boolean;
type ModelSource = { store: NativeUnlearningSourceSelection["store"]; logicalId: string; payloadSha256: string; turnId?: string; projection?: unknown };
type TextScanBudget = { windows: number; hashBytes: number };
type ProjectionScanBudget = { values: number; codeUnits: number };
const MAX_EMBEDDED_WINDOWS = 1_000_000, MAX_EMBEDDED_HASH_BYTES = 64 * 1024 * 1024;
const MAX_PROJECTED_VALUES = 32_768, MAX_PROJECTED_CODE_UNITS = 4 * 1024 * 1024;
const nextCodePoint = (value: string, offset: number) => offset + (value.codePointAt(offset)! > 0xffff ? 2 : 1);

/** The fence knows exact span hashes and code-point widths, never plaintext.
 * Scan with two cursors, yielding to the host and refusing excessive work
 * rather than admitting a note that was only partially checked. */
async function allowsEmbeddedSpans(value: string, groups: ReadonlyMap<number, ReadonlySet<string>>, signal?: AbortSignal, budget?: TextScanBudget) {
  if (!groups.size || !value.length) return true;
  let count = 0, bytesPerPoint = 1;
  for (const point of value) {
    const code = point.codePointAt(0)!;
    bytesPerPoint = Math.max(bytesPerPoint, code > 0xffff ? 4 : code > 0x7ff ? 3 : code > 0x7f ? 2 : 1);
    if (++count % 4096 === 0) await yieldHost(undefined, { signal });
  }
  let windows = 0, hashBytes = 0;
  for (const width of groups.keys()) {
    if (width > count) continue;
    const candidates = count - width + 1;
    windows += candidates;
    hashBytes += candidates * width * bytesPerPoint;
    if (windows + (budget?.windows ?? 0) > MAX_EMBEDDED_WINDOWS || hashBytes + (budget?.hashBytes ?? 0) > MAX_EMBEDDED_HASH_BYTES) return false;
  }
  if (budget) { budget.windows += windows; budget.hashBytes += hashBytes; }
  let batchWindows = 0, batchBytes = 0;
  for (const [width, digests] of groups) {
    if (width > count) continue;
    let start = 0, end = 0;
    for (let point = 0; point < width; point++) {
      end = nextCodePoint(value, end);
      if (point % 4096 === 4095) await yieldHost(undefined, { signal });
    }
    for (;;) {
      signal?.throwIfAborted();
      if (digests.has(createHash("sha256").update(value.slice(start, end), "utf8").digest("hex"))) return false;
      batchBytes += width * bytesPerPoint;
      if (++batchWindows >= 1024 || batchBytes >= 256 * 1024) {
        batchWindows = batchBytes = 0;
        await yieldHost(undefined, { signal });
      }
      if (end === value.length) break;
      start = nextCodePoint(value, start); end = nextCodePoint(value, end);
    }
  }
  return true;
}

/** Inspect decoded ledger data rather than its escaped JSON. Keys in a
 * tool's user-controlled record are evidence too. Keep the work bounded. */
async function allowsModelProjection(projection: unknown, allows: AutomaticTextSourceMatcher, budget: ProjectionScanBudget): Promise<boolean> {
  const pending = [projection];
  while (pending.length) {
    if (budget.values <= 0) return false;
    budget.values--;
    const value = pending.pop();
    if (typeof value === "string") {
      if (value.length > budget.codeUnits) return false;
      budget.codeUnits -= value.length;
      if (!await allows(createHash("sha256").update(value, "utf8").digest("hex"), value)) return false;
    } else if (value !== null && typeof value === "object") {
      const array = Array.isArray(value), record = value as Record<string, unknown>;
      for (const key in record) {
        if (!Object.hasOwn(record, key)) continue;
        if (pending.length + (array ? 1 : 2) > budget.values) return false;
        pending.push(record[key]);
        if (!array) pending.push(key);
      }
    } else if (value !== null && value !== undefined && typeof value !== "boolean" && typeof value !== "number") return false;
  }
  return true;
}

function identity(value: unknown): string {
  if (typeof value !== "string" || !ID.test(value)) throw new Error("Invalid forgetting fence owner or operation.");
  return value;
}
function text(value: unknown): string {
  if (typeof value !== "string" || !value || /[\u0000-\u001f\u007f]/.test(value)) throw new Error("Invalid forgetting source identity.");
  return value;
}
function sha(value: unknown): string {
  if (typeof value !== "string" || !SHA.test(value)) throw new Error("Invalid forgetting source hash.");
  return value;
}
function integer(value: unknown): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) throw new Error("Invalid forgetting source extent.");
  return value;
}
function canonical(value: unknown): unknown {
  return Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, canonical(child)])) : value;
}
export function unlearningSelectionSha256(value: Pick<UnlearningSourceFenceSnapshot, "brainId" | "revision" | "selected" | "cutoffs" | "unknownReplayState">): string {
  return createHash("sha256").update(JSON.stringify(canonical({ brainId: value.brainId, revision: value.revision,
    selected: value.selected, cutoffs: value.cutoffs, unknownReplayState: value.unknownReplayState }))).digest("hex");
}
function selection(value: NativeUnlearningSourceSelection): NativeUnlearningSourceSelection {
  if (!value || !STORES.has(value.store) || Object.keys(value).some(key => !["store", "id", "logicalId", "turnId", "sha256", "replacementSha256", "spans", "suppress", "eligibilityOnly", "collapseGroupId"].includes(key)))
    throw new Error("Invalid forgetting source selection.");
  const result: NativeUnlearningSourceSelection = { store: value.store, id: text(value.id), logicalId: text(value.logicalId), sha256: sha(value.sha256) };
  if (value.turnId !== undefined) result.turnId = text(value.turnId);
  if (value.replacementSha256 !== undefined) result.replacementSha256 = sha(value.replacementSha256);
  if (value.suppress !== undefined) { if (value.suppress !== true) throw new Error("Invalid source suppression."); result.suppress = true; }
  if (value.eligibilityOnly !== undefined) {
    if (value.eligibilityOnly !== true || value.replacementSha256 !== undefined || value.spans !== undefined || value.suppress !== true)
      throw new Error("Eligibility-only sources cannot authorize content replacement.");
    result.eligibilityOnly = true;
  }
  if (value.collapseGroupId !== undefined) result.collapseGroupId = identity(value.collapseGroupId);
  if (value.spans !== undefined) {
    if (!Array.isArray(value.spans) || !value.spans.length) throw new Error("Forgetting spans must be explicit.");
    let previous = 0;
    result.spans = value.spans.map(span => {
      if (!span || Object.keys(span).some(key => !["start", "end", "textSha256", "placeholder"].includes(key))) throw new Error("Invalid forgetting span.");
      const start = integer(span.start), end = integer(span.end);
      if (start < previous || end <= start || span.placeholder !== undefined && typeof span.placeholder !== "boolean") throw new Error("Invalid forgetting span extent.");
      previous = end;
      return { start, end, textSha256: sha(span.textSha256), ...(span.placeholder === undefined ? {} : { placeholder: span.placeholder }) };
    });
  }
  if (!result.suppress && !result.spans?.length) throw new Error("A forgetting selection needs exact spans or whole-record suppression.");
  return result;
}
function cutoffs(value: NativeUnlearningSourceCutoffs): NativeUnlearningSourceCutoffs {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).some(key => !["hostConversation", "nativeConversation", "nativeReplay", "nativeReplaySources"].includes(key))) throw new Error("Invalid forgetting source cutoffs.");
  const result: NativeUnlearningSourceCutoffs = {};
  for (const kind of ["hostConversation", "nativeConversation"] as const) {
    const row = value[kind];
    if (row !== undefined) {
      if (Object.keys(row).some(key => !["headSequence", "headSha256", "suffixStartSequence"].includes(key))) throw new Error("Unknown conversation cutoff field.");
      result[kind] = { headSequence: integer(row.headSequence), headSha256: sha(row.headSha256),
        ...(row.suffixStartSequence === undefined ? {} : { suffixStartSequence: integer(row.suffixStartSequence) }) };
      if (row.suffixStartSequence !== undefined && (row.suffixStartSequence < 1 || row.suffixStartSequence > row.headSequence)) throw new Error("Invalid cleanup suffix boundary.");
    }
  }
  const replay = (row: NonNullable<NativeUnlearningSourceCutoffs["nativeReplay"]>) => {
    if (!row || Object.keys(row).some(key => !["maxSequence", "checkpointSha256", "count", "sourceId"].includes(key))) throw new Error("Unknown replay cutoff field.");
    return { maxSequence: integer(row.maxSequence), checkpointSha256: sha(row.checkpointSha256), count: integer(row.count) };
  };
  if (value.nativeReplay !== undefined) result.nativeReplay = replay(value.nativeReplay);
  if (value.nativeReplaySources !== undefined) {
    if (!Array.isArray(value.nativeReplaySources)) throw new Error("Invalid parent replay cutoffs.");
    const seen = new Set<string>();
    result.nativeReplaySources = value.nativeReplaySources.map(row => {
      const sourceId = text(row.sourceId); if (seen.has(sourceId)) throw new Error("Duplicate replay source cutoff."); seen.add(sourceId);
      return { sourceId, ...replay(row) };
    });
  }
  return result;
}
function mergeReplayCutoffs(older: NativeUnlearningSourceCutoffs, newer: NativeUnlearningSourceCutoffs): NativeUnlearningSourceCutoffs {
  type ReplayCutoff = NonNullable<NativeUnlearningSourceCutoffs["nativeReplay"]>;
  const requireExtension = (prior: ReplayCutoff | undefined, next: ReplayCutoff) => {
    if (prior && (next.maxSequence < prior.maxSequence || next.count < prior.count ||
        next.maxSequence === prior.maxSequence &&
          (next.count !== prior.count || next.checkpointSha256 !== prior.checkpointSha256)))
      throw new Error("A forgetting replay boundary cannot move backwards or replace an existing prefix.");
  };
  const prior = older.nativeReplay, next = newer.nativeReplay;
  if (next) requireExtension(prior, next);
  const parents = new Map((older.nativeReplaySources ?? []).map(row => [row.sourceId, row]));
  for (const row of newer.nativeReplaySources ?? []) {
    requireExtension(parents.get(row.sourceId), row);
    parents.set(row.sourceId, row);
  }
  const selectedReplay = next ?? prior;
  return { ...(selectedReplay ? { nativeReplay: selectedReplay } : {}),
    ...(parents.size ? { nativeReplaySources: [...parents.values()] } : {}) };
}
function validated(value: unknown, brainId: string): UnlearningSourceFenceSnapshot {
  const row = value as UnlearningSourceFenceSnapshot;
  if (!row || Object.keys(row).some(key => !["format", "version", "brainId", "revision", "statusRevision", "operationId", "state", "chatConsent", "selected", "cutoffs", "selectionSha256", "hostClean", "nativeClean", "unknownReplayState", "createdAt", "updatedAt"].includes(key)) ||
      row.format !== "omni-unlearning-source-fence" || row.version !== 1 || row.brainId !== brainId ||
      !Number.isSafeInteger(row.revision) || row.revision < 1 || !Number.isSafeInteger(row.statusRevision) || row.statusRevision < 1 ||
      !["selecting", "committing", "complete", "blocked"].includes(row.state) || !["pending", "accepted", "declined"].includes(row.chatConsent) ||
      !["none", "unresolved", "resolved"].includes(row.unknownReplayState) || typeof row.hostClean !== "boolean" || typeof row.nativeClean !== "boolean" ||
      !Array.isArray(row.selected) || !Number.isFinite(Date.parse(row.createdAt)) || !Number.isFinite(Date.parse(row.updatedAt))) throw new Error("Invalid saved forgetting fence.");
  identity(row.operationId);
  const parsed = { ...row, selected: row.selected.map(selection), cutoffs: cutoffs(row.cutoffs) };
  if (sha(row.selectionSha256) !== unlearningSelectionSha256(parsed) || row.state === "complete" && (!row.hostClean || !row.nativeClean || row.chatConsent === "pending")) throw new Error("Forgetting fence integrity failed.");
  return parsed;
}

/** Installation-private policy: brain snapshots and neural output cannot reset
 * forgotten-source tombstones. No target, removed text or tensor is stored. */
export class UnlearningSourceFenceStore {
  readonly root: string;
  constructor(root: string, private readonly admit?: (brainId: string, bytes: number, purpose: string) => Promise<void>) { this.root = resolve(root); }
  path(brainId: string): string { return join(this.root, `${identity(brainId)}.json`); }
  private async directory(): Promise<void> {
    await mkdir(this.root, { recursive: true, mode: 0o700 });
    const info = await lstat(this.root), parent = await lstat(dirname(this.root));
    if (!info.isDirectory() || info.isSymbolicLink() || !parent.isDirectory() || parent.isSymbolicLink()) throw new Error("Forgetting policy root is not an owned regular directory.");
  }
  async read(brainId: string): Promise<UnlearningSourceFenceSnapshot | undefined> {
    const path = this.path(brainId);
    const root = await lstat(this.root).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (!root) return undefined;
    if (!root.isDirectory() || root.isSymbolicLink() || (await lstat(dirname(this.root))).isSymbolicLink()) throw new Error("Forgetting policy root is unsafe.");
    const info = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
    if (!info) return undefined;
    if (!info.isFile() || info.isSymbolicLink() || !Number.isSafeInteger(info.size)) throw new Error("Forgetting policy is not a regular file.");
    await this.admit?.(brainId, info.size * 6 + 65536, "Forgetting policy read");
    const raw = await readFile(path, "utf8"), after = await lstat(path);
    if (after.isSymbolicLink() || after.ino !== info.ino || after.dev !== info.dev || after.size !== info.size || after.mtimeMs !== info.mtimeMs || after.ctimeMs !== info.ctimeMs) throw new Error("Forgetting policy changed during read.");
    return validated(JSON.parse(raw), brainId);
  }
  private async locked<T>(brainId: string, task: () => Promise<T>): Promise<T> {
    const path = this.path(brainId), previous = tails.get(path) ?? Promise.resolve();
    const current = previous.catch(() => undefined).then(task); tails.set(path, current);
    try { return await current; } finally { if (tails.get(path) === current) tails.delete(path); }
  }
  private async write(value: UnlearningSourceFenceSnapshot): Promise<UnlearningSourceFenceSnapshot> {
    validated(value, value.brainId);
    const raw = JSON.stringify(value); await this.admit?.(value.brainId, Buffer.byteLength(raw) * 4 + 65536, "Forgetting policy commit");
    await this.directory();
    const target = this.path(value.brainId), temporary = join(this.root, `${value.brainId}.${randomUUID()}.tmp`);
    let published = false;
    try {
      const file = await open(temporary, "wx", 0o600);
      try { await file.writeFile(raw, "utf8"); await file.sync(); } finally { await file.close(); }
      await rename(temporary, target); published = true;
      try {
        const directory = await open(this.root, "r"); try { await directory.sync(); } finally { await directory.close(); }
      } catch (error) {
        // Node cannot open/fsync directories on some Windows filesystems.
        // The fully synced file and atomic rename remain the commit boundary.
        if (process.platform !== "win32" || !["EPERM", "EISDIR", "EINVAL", "ENOTSUP"].includes((error as NodeJS.ErrnoException).code ?? "")) throw error;
      }
      return structuredClone(value);
    } finally { if (!published) await unlink(temporary).catch(() => undefined); }
  }
  private require(current: UnlearningSourceFenceSnapshot | undefined, expected: UnlearningSourceFenceSnapshot): UnlearningSourceFenceSnapshot {
    if (!current || current.brainId !== expected.brainId || current.operationId !== expected.operationId || current.revision !== expected.revision || current.selectionSha256 !== expected.selectionSha256)
      throw new Error("Forgetting source selection changed; reload its actual policy.");
    return current;
  }
  async begin(brainId: string, operationId: string, initialCutoffs?: NativeUnlearningSourceCutoffs): Promise<UnlearningSourceFenceSnapshot> {
    identity(brainId); identity(operationId);
    const frozenCutoffs = initialCutoffs === undefined ? undefined : cutoffs(initialCutoffs);
    return this.locked(brainId, async () => {
      const prior = await this.read(brainId);
      if (prior && prior.operationId === operationId) return prior;
      if (prior && prior.state !== "complete") throw new Error("An interrupted forgetting source cleanup must be resolved first.");
      const retainedCutoffs = { ...(frozenCutoffs ?? prior?.cutoffs ?? {}),
        ...mergeReplayCutoffs(prior?.cutoffs ?? {}, frozenCutoffs ?? {}) };
      const now = new Date().toISOString();
      const value: UnlearningSourceFenceSnapshot = { format: "omni-unlearning-source-fence", version: 1, brainId,
        revision: (prior?.revision ?? 0) + 1, statusRevision: (prior?.statusRevision ?? 0) + 1, operationId, state: "selecting", chatConsent: "pending",
        selected: prior?.selected ?? [], cutoffs: retainedCutoffs, selectionSha256: "", hostClean: false, nativeClean: false,
        unknownReplayState: frozenCutoffs?.nativeReplay?.count || frozenCutoffs?.nativeReplaySources?.some(row => row.count > 0)
          ? "unresolved" : prior?.unknownReplayState ?? "none", createdAt: prior?.createdAt ?? now, updatedAt: now };
      value.selectionSha256 = unlearningSelectionSha256(value); return this.write(value);
    });
  }
  async assertCurrent(expected: UnlearningSourceFenceSnapshot): Promise<void> { this.require(await this.read(expected.brainId), expected); }
  /** Cancel only a never-committed selection. No removed source/weight is
   * restored; prior completed negative policy remains exactly intact. */
  async cancelSelection(expected: UnlearningSourceFenceSnapshot, previous?: UnlearningSourceFenceSnapshot): Promise<void> {
    await this.locked(expected.brainId, async () => {
      const current = this.require(await this.read(expected.brainId), expected);
      if (current.state !== "selecting" || current.hostClean || current.nativeClean) throw new Error("A committed forgetting cleanup cannot be cancelled by restoring old policy.");
      if (previous) {
        const prior = validated(previous, current.brainId);
        if (prior.state !== "complete" || prior.revision + 1 !== current.revision || prior.createdAt !== current.createdAt ||
            JSON.stringify(prior.selected) !== JSON.stringify(current.selected)) throw new Error("No exact prior completed policy was captured for this selection.");
        await this.write(prior);
      } else {
        if (current.revision !== 1 || current.selected.length) throw new Error("Existing forgotten sources cannot be discarded.");
        await unlink(this.path(current.brainId));
      }
    });
  }
  async fileSha256(expected: UnlearningSourceFenceSnapshot): Promise<string> {
    await this.assertCurrent(expected);
    const raw = await readFile(this.path(expected.brainId), "utf8");
    this.require(validated(JSON.parse(raw), expected.brainId), expected);
    return createHash("sha256").update(raw).digest("hex");
  }
  async commitSelection(expected: UnlearningSourceFenceSnapshot, selected: NativeUnlearningSourceSelection[], limits: NativeUnlearningSourceCutoffs,
    options: { chatConsent: "accepted" | "declined"; unknownReplayState: UnlearningSourceFenceSnapshot["unknownReplayState"]; replanBeforeWrite?: true }): Promise<UnlearningSourceFenceSnapshot> {
    const additions = selected.map(selection).map(row => options.chatConsent === "declined"
      ? { store: row.store, id: row.id, logicalId: row.logicalId, sha256: row.sha256, ...(row.turnId ? { turnId: row.turnId } : {}),
          suppress: true as const, eligibilityOnly: true as const }
      : row), copiedCutoffs = cutoffs(limits);
    return this.locked(expected.brainId, async () => {
      const current = this.require(await this.read(expected.brainId), expected);
      // Replanning is Main-only and called solely after a typed before-first-
      // write head conflict. An unknown/partly committed cleanup never retries.
      if (current.state !== "selecting" && !(options.replanBeforeWrite === true && current.state === "committing" && !current.hostClean && !current.nativeClean))
        throw new Error("Forgetting selection was already committed.");
      const cumulative = [...current.selected];
      for (const row of additions) if (!cumulative.some(old => JSON.stringify(old) === JSON.stringify(row))) cumulative.push(row);
      const mergedCutoffs = { ...current.cutoffs, ...copiedCutoffs,
        ...mergeReplayCutoffs(current.cutoffs, copiedCutoffs) };
      const value: UnlearningSourceFenceSnapshot = { ...current, revision: current.revision + 1, statusRevision: current.statusRevision + 1,
        selected: cumulative, cutoffs: mergedCutoffs, chatConsent: options.chatConsent, unknownReplayState: options.unknownReplayState,
        state: "committing", hostClean: false, nativeClean: false, updatedAt: new Date().toISOString() };
      value.selectionSha256 = unlearningSelectionSha256(value); return this.write(value);
    });
  }
  private async mark(expected: UnlearningSourceFenceSnapshot, side: "hostClean" | "nativeClean"): Promise<UnlearningSourceFenceSnapshot> {
    return this.locked(expected.brainId, async () => {
      const current = this.require(await this.read(expected.brainId), expected);
      if (!["committing", "complete"].includes(current.state)) throw new Error("No committed forgetting selection is ready for cleanup.");
      const value = { ...current, [side]: true, statusRevision: current.statusRevision + 1, updatedAt: new Date().toISOString() };
      if (value.hostClean && value.nativeClean) value.state = "complete";
      return this.write(value);
    });
  }
  markHostClean(expected: UnlearningSourceFenceSnapshot): Promise<UnlearningSourceFenceSnapshot> { return this.mark(expected, "hostClean"); }
  markNativeClean(expected: UnlearningSourceFenceSnapshot): Promise<UnlearningSourceFenceSnapshot> { return this.mark(expected, "nativeClean"); }
  async automaticReplayAllowed(brainId: string, sequence?: number, sourceId?: string): Promise<boolean> {
    const fence = await this.read(brainId); if (!fence) return true;
    if (fence.state !== "complete" || !fence.hostClean || !fence.nativeClean) return false;
    const floor = sourceId === undefined ? fence.cutoffs.nativeReplay : fence.cutoffs.nativeReplaySources?.find(row => row.sourceId === sourceId);
    return sequence !== undefined && Number.isSafeInteger(sequence) && sequence > (floor?.maxSequence ?? Number.MAX_SAFE_INTEGER);
  }
  async allowsSource(brainId: string, store: NativeUnlearningSourceSelection["store"], logicalId: string, payloadSha256: string, turnId?: string): Promise<boolean> {
    return (await this.sourceMatcher(brainId, "model"))(store, logicalId, payloadSha256, turnId);
  }
  /** A copied text source has a new storage identity, but the same text digest. */
  async automaticTextSourceMatcher(brainId: string): Promise<AutomaticTextSourceMatcher> {
    return this.textMatcher(brainId, await this.read(brainId));
  }
  private async textMatcher(brainId: string, fence: UnlearningSourceFenceSnapshot | undefined,
    budget?: TextScanBudget): Promise<AutomaticTextSourceMatcher> {
    if (!fence) return () => true;
    if (fence.state !== "complete" || !fence.hostClean || !fence.nativeClean)
      throw new Error("Automatic text learning waits for Forgetting cleanup to finish.");
    const count = fence.selected.reduce((total, row) => total + 1 + (row.spans?.length ?? 0), 0);
    if (!count) return () => true;
    await this.admit?.(brainId, count * 256 + 4096, "Forgetting automatic text exclusion index");
    const excluded = new Set<string>();
    const spansByWidth = new Map<number, Set<string>>();
    for (const row of fence.selected) {
      excluded.add(row.sha256);
      for (const span of row.spans ?? []) {
        excluded.add(span.textSha256);
        const width = span.end - span.start;
        let group = spansByWidth.get(width);
        if (!group) { group = new Set(); spansByWidth.set(width, group); }
        group.add(span.textSha256);
      }
    }
    const matches = (value: string) => value.length > 0 && excluded.has(createHash("sha256").update(value, "utf8").digest("hex"));
    const matchesLine = (line: string) => {
      const clean = line.trim();
      return matches(line) || clean !== line && matches(clean);
    };
    return (contentSha256, text, signal) => {
      signal?.throwIfAborted();
      if (excluded.has(sha(contentSha256))) return false;
      if (text === undefined) return true;
      const trimmed = text.trim();
      if (trimmed !== text && matches(trimmed)) return false;
      // Compare exact copied lines without materializing a note-sized split
      // array or persisting any forgotten or newly encountered plaintext.
      let start = 0;
      for (const end of text.matchAll(/\r\n?|\n/g)) {
        if (matchesLine(text.slice(start, end.index))) return false;
        start = end.index + end[0].length;
      }
      if (start !== 0 && matchesLine(text.slice(start))) return false;
      return allowsEmbeddedSpans(text, spansByWidth, signal, budget);
    };
  }
  async sourceMatcher(brainId: string, purpose: "storage" | "model" = "storage"): Promise<SourceMatcher> {
    return this.matchSources(await this.read(brainId), purpose);
  }
  private matchSources(fence: UnlearningSourceFenceSnapshot | undefined, purpose: "storage" | "model"): SourceMatcher {
    if (!fence) return () => true;
    if (purpose === "model" && fence.state !== "complete") return () => false;
    const latest = new Map<string, NativeUnlearningSourceSelection>(), turns = new Set<string>();
    const heldSources = new Set<string>(), heldTurns = new Set<string>(), excludedPayloads = new Set<string>();
    for (const row of fence.selected) {
      if (purpose === "model") excludedPayloads.add(row.sha256);
      const key = `${row.store}\0${row.logicalId}`;
      if (row.eligibilityOnly) {
        if (purpose === "model") { heldSources.add(key); if (row.turnId) heldTurns.add(row.turnId); }
        continue;
      }
      latest.set(key, row); if (row.turnId) turns.add(row.turnId);
    }
    return (store, logicalId, payloadSha256, turnId) => {
      const key = `${store}\0${logicalId}`;
      if (excludedPayloads.has(payloadSha256) || heldSources.has(key) || turnId && heldTurns.has(turnId)) return false;
      const row = latest.get(key);
      if (row) return row.replacementSha256 === payloadSha256;
      return !turnId || !turns.has(turnId);
    };
  }
  /** A single checked fence governs the whole model read. The embedded-text
   * budget is shared across the page; visible storage is never modified. */
  async filterModelSources<T>(brainId: string, entries: T[], describe: (entry: T) => ModelSource | undefined): Promise<T[]> {
    const fence = await this.read(brainId);
    if (!fence) return entries;
    if (fence.state !== "complete") return [];
    const permits = this.matchSources(fence, "model");
    const permitsText = fence.selected.length ? await this.textMatcher(brainId, fence, { windows: 0, hashBytes: 0 }) : undefined;
    const projectionBudget = { values: MAX_PROJECTED_VALUES, codeUnits: MAX_PROJECTED_CODE_UNITS };
    if (permitsText) await this.admit?.(brainId, MAX_PROJECTED_VALUES * 16, "Forgetting model evidence scan");
    const eligible: T[] = [];
    for (const entry of entries) {
      const selected = describe(entry);
      if (!selected || !permits(selected.store, selected.logicalId, selected.payloadSha256, selected.turnId)) continue;
      if (permitsText && selected.projection !== undefined &&
          !await allowsModelProjection(selected.projection, permitsText, projectionBudget)) continue;
      eligible.push(entry);
    }
    await this.assertCurrent(fence);
    return eligible;
  }
  async assertSnapshotAllowed(brainId: string, marker: unknown): Promise<void> {
    const fence = await this.read(brainId); if (!fence) return;
    const value = marker as { revision?: number; selectionSha256?: string } | undefined;
    if (fence.state !== "complete" || !fence.hostClean || !fence.nativeClean || !value || value.revision !== fence.revision || value.selectionSha256 !== fence.selectionSha256)
      throw new Error("This saved state predates current forgetting cleanup and cannot be restored automatically.");
  }
}
