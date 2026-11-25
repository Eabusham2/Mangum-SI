import { createHash, randomUUID } from "node:crypto";
import type { ProcessMemoryIdentity, ProcessMemoryReceipt } from "../shared/processMemory";
import { PROCESS_MEMORY_FORMAT, PROCESS_MEMORY_MAX_BYTES, PROCESS_MEMORY_MAX_REGIONS } from "../shared/processMemory";
import { PROCESS_MEMORY_WORKSPACE_ACTIONS, PROCESS_MEMORY_WORKSPACE_FORMAT, type ProcessMemoryCaptureMode, type ProcessMemoryContextResult,
  type ProcessMemoryExactContextProof, type ProcessMemorySegment, type ProcessMemorySnapshot, type ProcessMemorySnapshotPage, type ProcessMemoryValueType } from "../shared/processMemoryWorkspace";
import type { ProcessMemoryService } from "./processMemoryService";
import { ProcessMemoryOperationError } from "./processMemoryBridge";
import { memoryAddress, memoryBytes, memoryId, memoryIdentity, memoryKeys, memoryObject, memorySha, memoryWhole, processMemoryCanonical, processMemoryHash } from "./processMemoryFormat";
import { ProcessMemoryWorkspaceStore, type MemoryWorkspaceLease } from "./processMemoryWorkspaceStore";
import { withProcessMemoryWorkspaceBoundary } from "./processMemoryWorkspacePortability";

export interface ProcessMemoryExactContextSource {
  format: "omni-memory-exact-context-jsonl-1";
  requestId: string;
  snapshotId: string;
  snapshotSha256: string;
  capturedBytes: number;
  /** Exact UTF-8 bytes of the records below, not an approximate token ratio. */
  encodedBytes: number;
  /** Single-consumer, checked stream. Each yielded record's lease lasts to next(). */
  records(): AsyncIterable<string>;
}
export interface ProcessMemoryWorkspaceDependencies {
  brainDirectory(brainId: string): Promise<string>;
  adapter: Pick<ProcessMemoryService, "execute">;
  /** Main-owned current lifecycle/tool/DMA policy, never model-supplied. */
  assertCurrent(brainId: string, signal: AbortSignal, kind: "live" | "retained"): Promise<void>;
  admit(brainId: string, bytes: number, purpose: string): Promise<MemoryWorkspaceLease>;
  reserveWrite(root: string, bytes: number): Promise<void>;
  /** Root must wire a real exact native receiver; omitted means unavailable. */
  exactContext?(brainId: string, source: ProcessMemoryExactContextSource, signal: AbortSignal): Promise<ProcessMemoryExactContextProof>;
  now?: () => number;
}
export class ProcessMemoryWorkspaceError extends Error {
  constructor(message: string, readonly output: unknown) { super(message); this.name = "ProcessMemoryWorkspaceError"; }
}
const same = (a: unknown, b: unknown) => processMemoryCanonical(a) === processMemoryCanonical(b);
const address = (value: bigint) => `0x${value.toString(16)}`;
const size = (segment: ProcessMemorySegment) => Number(BigInt(segment.end) - BigInt(segment.start));
const name = (value: unknown): string => { if (typeof value !== "string" || !value.trim() || value.length > 4096 || /[\r\n\0]/.test(value)) throw new Error("Use a bounded plain memory section/group name."); return value.trim(); };
const mode = (value: unknown): ProcessMemoryCaptureMode => { if (value === undefined) return "auto"; if (value !== "auto" && value !== "full" && value !== "partial") throw new Error("Choose auto, full or partial memory context."); return value; };
function typed(bytes: Buffer, type: ProcessMemoryValueType): unknown {
  if (type === "bytes") return undefined; if (type === "hex") return bytes.toString("hex");
  if (type === "utf8" || type === "utf16le") return new TextDecoder(type === "utf8" ? "utf-8" : "utf-16le", { fatal: true }).decode(bytes);
  const readers: Record<string, [number, (offset: number) => number | bigint]> = { u8: [1, offset => bytes.readUInt8(offset)], i8: [1, offset => bytes.readInt8(offset)],
    u16le: [2, offset => bytes.readUInt16LE(offset)], i16le: [2, offset => bytes.readInt16LE(offset)], u32le: [4, offset => bytes.readUInt32LE(offset)], i32le: [4, offset => bytes.readInt32LE(offset)],
    u64le: [8, offset => bytes.readBigUInt64LE(offset)], i64le: [8, offset => bytes.readBigInt64LE(offset)], f32le: [4, offset => bytes.readFloatLE(offset)], f64le: [8, offset => bytes.readDoubleLE(offset)] };
  const reader = readers[type]; if (!reader || bytes.length % reader[0]) throw new Error("Typed memory read has an unknown type or incomplete value width.");
  const values: Array<number | string> = []; for (let offset = 0; offset < bytes.length; offset += reader[0]) { const value = reader[1](offset); values.push(typeof value === "bigint" ? value.toString() : !Number.isFinite(value) ? String(value) : Object.is(value, -0) ? "-0" : value); } return values;
}
function pattern(value: unknown): Buffer {
  const row = memoryObject(value); memoryKeys(row, ["type", "value"]);
  if (row.type === "bytes") return memoryBytes(row.value);
  if (row.type === "utf8") { if (typeof row.value !== "string" || !row.value.length || Buffer.byteLength(row.value) > PROCESS_MEMORY_MAX_BYTES) throw new Error("Search text must fit one bounded pattern page."); return Buffer.from(row.value, "utf8"); }
  const widths: Record<string, number> = { u8: 1, i8: 1, u16le: 2, i16le: 2, u32le: 4, i32le: 4, u64le: 8, i64le: 8, f32le: 4, f64le: 8 };
  const type = String(row.type), width = widths[type]; if (!width) throw new Error("Unsupported memory search value type."); const bytes = Buffer.alloc(width);
  if (type === "u64le" || type === "i64le") { if (typeof row.value !== "string" || !/^-?(?:0|[1-9][0-9]*)$/.test(row.value) || row.value.length > 21) throw new Error("Use exact decimal text for 64-bit search values."); const value = BigInt(row.value); if (type === "u64le") bytes.writeBigUInt64LE(value); else bytes.writeBigInt64LE(value); }
  else { if (typeof row.value !== "number" || !Number.isFinite(row.value) || !type.startsWith("f") && !Number.isSafeInteger(row.value)) throw new Error("Use an exact supported numeric search value.");
    const writer = ({ u8: () => bytes.writeUInt8(Number(row.value)), i8: () => bytes.writeInt8(Number(row.value)), u16le: () => bytes.writeUInt16LE(Number(row.value)), i16le: () => bytes.writeInt16LE(Number(row.value)),
      u32le: () => bytes.writeUInt32LE(Number(row.value)), i32le: () => bytes.writeInt32LE(Number(row.value)), f32le: () => bytes.writeFloatLE(Number(row.value)), f64le: () => bytes.writeDoubleLE(Number(row.value)) } as Record<string, () => void>)[type];
    if (!writer) throw new Error("Unsupported memory search value writer."); writer(); }
  return bytes;
}

/** Exact-value workspace over the existing OS-permitted adapter, never a RAM bypass. */
export class ProcessMemoryWorkspace {
  private readonly active = new Map<string, { brainId: string; controller: AbortController; work: Promise<unknown> }>();
  private readonly capturing = new Set<string>();
  private closing = false;
  constructor(private readonly dependencies: ProcessMemoryWorkspaceDependencies) {}
  private now(): string { return new Date(this.dependencies.now?.() ?? Date.now()).toISOString(); }
  private async current(brainId: string, signal: AbortSignal, kind: "live" | "retained"): Promise<void> { signal.throwIfAborted(); if (this.closing) throw new Error("Memory workspace is closing."); await this.dependencies.assertCurrent(brainId, signal, kind); signal.throwIfAborted(); }
  async execute(brainId: string, action: string, args: Record<string, unknown>, requestId: string, signal: AbortSignal): Promise<unknown> {
    memoryId(brainId); memoryId(requestId); memoryObject(args); if (!(PROCESS_MEMORY_WORKSPACE_ACTIONS as readonly string[]).includes(action)) throw new Error("Unsupported memory workspace action.");
    const key = `${brainId}\0${requestId}`; if (this.active.has(key)) throw new Error("This exact memory workspace request is already active.");
    const controller = new AbortController(), combined = AbortSignal.any([signal, controller.signal]);
    const work = this.dispatch(brainId, action, args, requestId, combined); this.active.set(key, { brainId, controller, work });
    try {
      const output = await work;
      if (action !== "write-snapshot") {
        try { await this.current(brainId, combined, action === "capture" ? "live" : "retained"); }
        catch (error) { throw new ProcessMemoryWorkspaceError(error instanceof Error ? error.message : "Memory workspace authority changed before delivery.", { state: "cancelled", noValuesDelivered: true, automaticRetry: false }); }
      }
      return output;
    } catch (error) {
      if (action !== "write-snapshot") {
        try { await this.current(brainId, combined, action === "capture" ? "live" : "retained"); }
        catch {
          const prior = error instanceof ProcessMemoryWorkspaceError && error.output && typeof error.output === "object" ? error.output as Record<string, unknown> : {};
          const outcome = prior.sourceOutcome && typeof prior.sourceOutcome === "object" ? prior.sourceOutcome as Record<string, unknown> : undefined;
          const { dataBase64: _bytes, ...safeOutcome } = outcome ?? {};
          throw new ProcessMemoryWorkspaceError("Current memory authority changed; no newly read values were delivered.", { ...prior, state: "cancelled", noValuesDelivered: true, automaticRetry: false, ...(outcome ? { sourceOutcome: safeOutcome } : {}) });
        }
      }
      throw error;
    } finally { if (this.active.get(key)?.work === work) this.active.delete(key); }
  }
  private projected(snapshot: ProcessMemorySnapshot, store?: ProcessMemoryWorkspaceStore): ProcessMemorySnapshot {
    if (!["planning", "capturing"].includes(snapshot.state) || this.capturing.has(snapshot.id)) return snapshot;
    const result: ProcessMemorySnapshot = { ...snapshot, state: "partial", failure: "The earlier capture was interrupted. It is retained evidence, not a live capture, and was not automatically resumed." };
    if (store) { result.expectedBytes = 0; result.segmentCount = 0; result.capturedBytes = 0; result.pageCount = 0;
      for (const segment of store.segments(snapshot.id)) { result.expectedBytes += size(segment); result.segmentCount++; } for (const page of store.pages(snapshot.id)) { result.capturedBytes += page.length; result.pageCount++; }
      result.contentSha256 = store.contentSha256(result);
    } return result;
  }
  private checked(store: ProcessMemoryWorkspaceStore, id: string): ProcessMemorySnapshot {
    const snapshot = this.projected(store.snapshot(memoryId(id)), store); if (["planning", "capturing"].includes(snapshot.state)) throw new Error("This snapshot is still capturing; inspect its progress before reading values.");
    let bytes = 0, pages = 0, segments = 0; for (const page of store.pages(snapshot.id)) { bytes += page.length; pages++; } for (const _segment of store.segments(snapshot.id)) segments++;
    if (bytes !== snapshot.capturedBytes || pages !== snapshot.pageCount || segments !== snapshot.segmentCount) throw new Error("Memory snapshot coverage index changed.");
    const contentSha256 = store.contentSha256(snapshot); if (snapshot.contentSha256 && snapshot.contentSha256 !== contentSha256) throw new Error("Memory snapshot content commitment changed."); return { ...snapshot, contentSha256 };
  }
  private async dispatch(brainId: string, action: string, args: Record<string, unknown>, requestId: string, signal: AbortSignal): Promise<unknown> {
    const kind = action === "capture" || action === "write-snapshot" ? "live" : "retained"; await this.current(brainId, signal, kind);
    const root = await this.dependencies.brainDirectory(brainId);
    const mutating = ["capture", "name"].includes(action) || action === "group" && args.operation !== "get";
    const work = async (): Promise<unknown> => {
    await this.current(brainId, signal, kind); const lease = await this.dependencies.admit(brainId, 1024 * 1024, "DMA workspace index/cache"); let store: ProcessMemoryWorkspaceStore | undefined;
    try {
      store = await ProcessMemoryWorkspaceStore.open(root, brainId, { admit: (bytes, purpose) => this.dependencies.admit(brainId, bytes, purpose), reserveWrite: bytes => this.dependencies.reserveWrite(root, bytes) }, ["capture", "name"].includes(action) || action === "group" && args.operation !== "get");
      if (!store) { if (action === "snapshots") return { snapshots: [], liveAuthority: false }; throw new Error("This brain has no retained memory workspace."); }
      await this.current(brainId, signal, kind);
      if (action === "capture") return await this.capture(store, brainId, args, requestId, signal);
      if (action === "snapshots") { memoryKeys(args, ["after", "limit"]); const limit = memoryWhole(args.limit ?? 20, PROCESS_MEMORY_MAX_REGIONS), rows = store.snapshots(args.after === undefined ? "" : memoryId(args.after), limit + 1); return { snapshots: rows.slice(0, limit).map(value => this.projected(value, store)), ...(rows.length > limit ? { nextAfter: rows[limit - 1]!.id } : {}), liveAuthority: false }; }
      const snapshot = action === "snapshot" ? this.projected(store.snapshot(memoryId(args.snapshotId)), store) : this.checked(store, memoryId(args.snapshotId));
      if (action === "snapshot") { memoryKeys(args, ["snapshotId", "after", "limit"]); const after = memoryWhole(args.after ?? 0, Number.MAX_SAFE_INTEGER, 0), limit = memoryWhole(args.limit ?? 50, PROCESS_MEMORY_MAX_REGIONS), segments = store.segmentPage(snapshot.id, after, limit); return { snapshot, segments, ...(after + segments.length < snapshot.segmentCount ? { nextAfter: after + segments.length } : {}) }; }
      if (action === "name") { memoryKeys(args, ["snapshotId", "segmentId", "name", "expectedRevision"]); return store.name(snapshot.id, memoryId(args.segmentId), args.name === null ? null : name(args.name), memoryWhole(args.expectedRevision, Number.MAX_SAFE_INTEGER - 1, 0)); }
      if (action === "group") return this.group(store, snapshot, args);
      if (action === "context") { memoryKeys(args, ["snapshotId", "mode"]); return await this.context(store, snapshot, brainId, mode(args.mode), requestId, signal); }
      if (action === "read-snapshot") {
        memoryKeys(args, ["snapshotId", "segmentId", "offset", "length", "type"]); const segment = store.segment(snapshot.id, memoryId(args.segmentId)), offset = memoryWhole(args.offset ?? 0, size(segment), 0), length = memoryWhole(args.length, PROCESS_MEMORY_MAX_BYTES);
        return await this.readRange(store, snapshot, segment, offset, length, brainId, signal, bytes => ({ snapshotId: snapshot.id, contentSha256: snapshot.contentSha256, segmentId: segment.id,
          address: address(BigInt(segment.start) + BigInt(offset)), offset, length, dataBase64: bytes.toString("base64"), dataSha256: processMemoryHash(bytes), type: args.type ?? "bytes", ...((args.type ?? "bytes") === "bytes" ? {} : { values: typed(bytes, args.type as ProcessMemoryValueType) }), freshness: snapshot.freshness, liveAuthority: false }));
      }
      if (action === "search") return await this.search(store, snapshot, args, brainId, signal);
      if (action === "analyze") return await this.analyze(store, snapshot, args, brainId, signal);
      if (action === "write-snapshot") return await this.write(store, snapshot, args, brainId, requestId, signal);
      throw new Error("Unsupported memory workspace action.");
    } finally { try { store?.close(); } finally { await lease.release(); } }
    };
    return mutating ? withProcessMemoryWorkspaceBoundary(root, work) : work();
  }
  private async native(brainId: string, action: string, args: Record<string, unknown>, requestId: string, signal: AbortSignal): Promise<ProcessMemoryReceipt> {
    await this.current(brainId, signal, "live"); const value = await this.dependencies.adapter.execute(brainId, action, args, requestId, signal);
    await this.current(brainId, signal, "live"); const receipt = memoryObject(value) as unknown as ProcessMemoryReceipt;
    if (receipt.format !== PROCESS_MEMORY_FORMAT || receipt.operation !== action || receipt.operationId !== requestId) throw new Error("Memory adapter returned no exact operation receipt.");
    if (receipt.state !== "complete") throw new ProcessMemoryOperationError(receipt.error ?? `Process-memory ${receipt.state}.`, receipt);
    if (!receipt.identity) throw new Error("Completed memory adapter receipt has no exact process identity."); memoryIdentity(receipt.identity); return receipt;
  }
  private async capture(store: ProcessMemoryWorkspaceStore, brainId: string, args: Record<string, unknown>, requestId: string, signal: AbortSignal): Promise<unknown> {
    memoryKeys(args, ["targetId", "mode", "scope", "ranges"]); const targetId = memoryId(args.targetId), requestedMode = mode(args.mode), scope = args.scope ?? "readable";
    if (scope !== "readable" && scope !== "ranges" || scope === "readable" && args.ranges !== undefined) throw new Error("Choose readable regions or exact explicit ranges, not both.");
    const argumentsSha256 = processMemoryHash(processMemoryCanonical(args)), previous = store.request(requestId);
    if (previous) { if (previous.argumentsSha256 !== argumentsSha256) throw new Error("Memory capture request ID has different operands."); return { snapshot: this.projected(previous, store), context: { requestedMode, mode: "segmented", state: "not-requested", snapshotId: previous.id, reason: "Retained capture only; no live read or context admission was repeated." } }; }
    const snapshot: ProcessMemorySnapshot = { format: PROCESS_MEMORY_WORKSPACE_FORMAT, id: randomUUID(), brainId, requestId, argumentsSha256, requestedMode, scope,
      state: "planning", startedAt: this.now(), expectedBytes: 0, capturedBytes: 0, segmentCount: 0, pageCount: 0, excludedRegions: 0, atomicSnapshot: false, freshness: "source-time-immutable", liveAuthority: false };
    await this.dependencies.reserveWrite(store.root, 16384); store.save(snapshot); this.capturing.add(snapshot.id);
    const add = (start: string, end: string) => { const length = Number(BigInt(end) - BigInt(start)); if (!Number.isSafeInteger(length) || length < 1 || !Number.isSafeInteger(snapshot.expectedBytes + length)) throw new Error("The memory scope exceeds exact address/byte accounting.");
      store.addSegment(snapshot.id, { id: `section-${snapshot.segmentCount}`, ordinal: snapshot.segmentCount, start, end, name: null, revision: 0 }); snapshot.segmentCount++; snapshot.expectedBytes += length; };
    try {
      let cursor = "0x0", lastEnd = 0n, pageOrdinal = 0;
      if (scope === "ranges") {
        if (!Array.isArray(args.ranges) || !args.ranges.length || args.ranges.length > PROCESS_MEMORY_MAX_REGIONS) throw new Error("Provide a bounded request page of exact ranges; capture-readable traverses every permitted region.");
        const ranges = args.ranges.map(value => { const row = memoryObject(value); memoryKeys(row, ["start", "end"]); return { start: memoryAddress(row.start), end: memoryAddress(row.end) }; }).sort((a, b) => BigInt(a.start) < BigInt(b.start) ? -1 : 1);
        for (const range of ranges) { if (BigInt(range.start) < lastEnd || BigInt(range.end) <= BigInt(range.start)) throw new Error("Memory ranges overlap or are empty."); add(range.start, range.end); lastEnd = BigInt(range.end); }
        const receipt = await this.native(brainId, "regions", { targetId, limit: 1 }, processMemoryHash(`${requestId}:identity`), signal); snapshot.identity = receipt.identity;
      } else for (;;) {
        const receipt = await this.native(brainId, "regions", { targetId, afterAddress: cursor, limit: PROCESS_MEMORY_MAX_REGIONS }, processMemoryHash(`${requestId}:regions:${pageOrdinal++}`), signal);
        if (snapshot.identity && !same(snapshot.identity, receipt.identity)) throw new Error("The selected process identity changed during region enumeration."); snapshot.identity = receipt.identity;
        if (!Array.isArray(receipt.regions) || receipt.regions.length > PROCESS_MEMORY_MAX_REGIONS) throw new Error("Memory adapter returned an invalid region page.");
        for (const region of receipt.regions) { const start = memoryAddress(region.start), end = memoryAddress(region.end); if (BigInt(start) < lastEnd || BigInt(end) <= BigInt(start) || typeof region.readable !== "boolean") throw new Error("Memory region scope is unordered or invalid.");
          if (region.readable) add(start, end); else snapshot.excludedRegions++; lastEnd = BigInt(end); }
        if (receipt.endOfRegions === true) break; const next = memoryAddress(receipt.nextAddress); if (BigInt(next) <= BigInt(cursor) || BigInt(next) < lastEnd) throw new Error("Memory region enumeration did not advance."); cursor = next;
      }
      snapshot.state = "capturing"; store.save(snapshot);
      for (const segment of store.segments(snapshot.id)) for (let offset = 0; offset < size(segment);) {
        const length = Math.min(PROCESS_MEMORY_MAX_BYTES, size(segment) - offset), at = address(BigInt(segment.start) + BigInt(offset));
        const transfer = await this.dependencies.admit(brainId, length * 8 + 65536, "native DMA capture transfer");
        try {
          let receipt: ProcessMemoryReceipt, interrupted: unknown;
          try { receipt = await this.native(brainId, "read", { targetId, address: at, length }, processMemoryHash(`${requestId}:read:${snapshot.pageCount}`), signal); }
          catch (error) { const partial = (error as { receipt?: ProcessMemoryReceipt }).receipt; if (!partial || partial.state !== "partial" || !partial.dataBase64) throw error; receipt = partial; interrupted = error; }
          await this.current(brainId, signal, "live");
          if (!same(snapshot.identity, receipt.identity) || receipt.requestedBytes !== length || !receipt.dataBase64) throw new Error("Memory capture changed identity or exact byte coverage.");
          const bytes = memoryBytes(receipt.dataBase64); if (bytes.length !== receipt.transferredBytes || bytes.length > length || processMemoryHash(bytes) !== receipt.dataSha256 || receipt.state === "complete" && bytes.length !== length) throw new Error("Memory capture bytes failed their exact count/hash.");
          await store.writePage(snapshot.id, { ordinal: snapshot.pageCount, segmentId: segment.id, address: at, length: bytes.length, sha256: processMemoryHash(bytes), observedAt: this.now() }, bytes);
          snapshot.pageCount++; snapshot.capturedBytes += bytes.length; offset += bytes.length; store.save(snapshot); if (interrupted) throw interrupted;
        } finally { await transfer.release(); }
      }
      if (snapshot.capturedBytes !== snapshot.expectedBytes) throw new Error("The captured scope is incomplete."); snapshot.state = "complete"; snapshot.finishedAt = this.now(); snapshot.contentSha256 = store.contentSha256(snapshot); store.save(snapshot);
    } catch (error) {
      snapshot.state = signal.aborted ? "cancelled" : "partial"; snapshot.finishedAt = this.now(); snapshot.failure = error instanceof Error ? error.message : "Memory capture interrupted."; snapshot.contentSha256 = store.contentSha256(snapshot);
      try { store.save(snapshot); } catch { snapshot.failure += " The final metadata save failed; existing pages/intent were preserved and must not be treated as a complete capture."; }
      throw new ProcessMemoryWorkspaceError(snapshot.failure, { snapshot, context: { requestedMode, mode: "segmented", state: "incomplete", snapshotId: snapshot.id }, ...(error instanceof ProcessMemoryOperationError ? { sourceOutcome: error.receipt } : {}) });
    } finally { this.capturing.delete(snapshot.id); }
    return { snapshot, context: await this.context(store, snapshot, brainId, requestedMode, requestId, signal) };
  }
  private async readRange<T>(store: ProcessMemoryWorkspaceStore, snapshot: ProcessMemorySnapshot, segment: ProcessMemorySegment, offset: number, length: number, brainId: string, signal: AbortSignal, work: (bytes: Buffer) => Promise<T> | T): Promise<T> {
    if (!Number.isSafeInteger(offset + length) || offset < 0 || length < 1 || length > PROCESS_MEMORY_MAX_BYTES || offset + length > size(segment)) throw new Error("Memory range is outside this section or transfer page.");
    const lease = await this.dependencies.admit(brainId, length * 12 + 65536, "typed DMA snapshot page");
    try { const bytes = Buffer.alloc(length), start = BigInt(segment.start) + BigInt(offset), end = start + BigInt(length); let covered = 0;
      for (const page of store.pages(snapshot.id, segment.id)) { const pageStart = BigInt(page.address), pageEnd = pageStart + BigInt(page.length); if (pageEnd <= start) continue; if (pageStart >= end) break;
        if (pageStart > start + BigInt(covered)) throw new Error("The snapshot has an uncaptured gap at the requested address."); await this.current(brainId, signal, "retained");
        await store.withPage(snapshot.id, page, data => { const a = Number(start > pageStart ? start - pageStart : 0n), b = Number(end < pageEnd ? end - pageStart : BigInt(page.length)); data.copy(bytes, covered, a, b); covered += b - a; }); }
      if (covered !== length) throw new Error("The snapshot has no complete captured coverage for this range."); await this.current(brainId, signal, "retained"); return await work(bytes);
    } finally { await lease.release(); }
  }
  private selection(store: ProcessMemoryWorkspaceStore, snapshot: ProcessMemorySnapshot, args: Record<string, unknown>): { segmentId?: string; groupId?: string; groupRevision?: number } {
    if (args.segmentId !== undefined && args.groupId !== undefined) throw new Error("Select one section or one group, not both.");
    const segmentId = args.segmentId === undefined ? undefined : memoryId(args.segmentId), groupId = args.groupId === undefined ? undefined : memoryId(args.groupId);
    if (segmentId) store.segment(snapshot.id, segmentId); return { ...(segmentId ? { segmentId } : {}), ...(groupId ? { groupId, groupRevision: store.group(snapshot.id, groupId).revision } : {}) };
  }
  private async search(store: ProcessMemoryWorkspaceStore, snapshot: ProcessMemorySnapshot, args: Record<string, unknown>, brainId: string, signal: AbortSignal): Promise<unknown> {
    memoryKeys(args, ["snapshotId", "segmentId", "groupId", "pattern", "after", "limit"]); const needle = pattern(args.pattern), selection = this.selection(store, snapshot, args), limit = memoryWhole(args.limit ?? 50, PROCESS_MEMORY_MAX_REGIONS);
    const binding = processMemoryHash(processMemoryCanonical({ snapshotId: snapshot.id, contentSha256: snapshot.contentSha256, selection, patternSha256: processMemoryHash(needle) }));
    let afterOrdinal = 0, afterOffset = 0;
    if (args.after !== undefined) { if (typeof args.after !== "string" || args.after.length > 4096 || !/^[A-Za-z0-9_-]+$/.test(args.after)) throw new Error("Invalid memory search cursor."); const cursor = memoryObject(JSON.parse(Buffer.from(args.after, "base64url").toString("utf8"))); memoryKeys(cursor, ["binding", "ordinal", "offset"]);
      if (cursor.binding !== binding) throw new Error("Memory search cursor belongs to different bytes, pattern or group revision."); afterOrdinal = memoryWhole(cursor.ordinal, snapshot.segmentCount, 0); afterOffset = memoryWhole(cursor.offset, Number.MAX_SAFE_INTEGER, 0); }
    const result: Array<{ segmentId: string; address: string; offset: number }> = [], lease = await this.dependencies.admit(brainId, needle.length * 8 + PROCESS_MEMORY_MAX_BYTES * 8, "DMA cross-page search overlap");
    try { for (const segment of store.segments(snapshot.id, selection.segmentId, selection.groupId)) {
      if (segment.ordinal < afterOrdinal) continue; let offset = segment.ordinal === afterOrdinal ? afterOffset : 0, carry = Buffer.alloc(0); if (offset > size(segment)) throw new Error("Memory search cursor exceeds its section.");
      for (; offset < size(segment);) { const count = Math.min(PROCESS_MEMORY_MAX_BYTES, size(segment) - offset); let nextAfter: string | undefined;
        await this.readRange(store, snapshot, segment, offset, count, brainId, signal, bytes => {
          const window = carry.length ? Buffer.concat([carry, bytes]) : bytes, base = offset - carry.length; let found = -1;
          while ((found = window.indexOf(needle, found + 1)) !== -1) { const at = base + found; result.push({ segmentId: segment.id, address: address(BigInt(segment.start) + BigInt(at)), offset: at });
            if (result.length === limit) { nextAfter = Buffer.from(JSON.stringify({ binding, ordinal: segment.ordinal, offset: at + 1 })).toString("base64url"); break; } }
          carry = Buffer.from(window.subarray(Math.max(0, window.length - needle.length + 1)));
        });
        if (nextAfter) return { snapshotId: snapshot.id, contentSha256: snapshot.contentSha256, matches: result, nextAfter, complete: false, freshness: snapshot.freshness }; offset += count;
      }
    } return { snapshotId: snapshot.id, contentSha256: snapshot.contentSha256, matches: result, complete: true, freshness: snapshot.freshness }; } finally { await lease.release(); }
  }
  private async analyze(store: ProcessMemoryWorkspaceStore, snapshot: ProcessMemorySnapshot, args: Record<string, unknown>, brainId: string, signal: AbortSignal): Promise<unknown> {
    memoryKeys(args, ["snapshotId", "segmentId", "groupId"]); const selected = this.selection(store, snapshot, args), histogram = Array<number>(256).fill(0); let examinedBytes = 0, expectedBytes = 0;
    for (const segment of store.segments(snapshot.id, selected.segmentId, selected.groupId)) { expectedBytes += size(segment); for (const page of store.pages(snapshot.id, segment.id)) { await this.current(brainId, signal, "retained"); await store.withPage(snapshot.id, page, bytes => { for (const byte of bytes) histogram[byte] = histogram[byte]! + 1; examinedBytes += bytes.length; }); } }
    let entropy = 0; if (examinedBytes) for (const count of histogram) if (count) { const probability = count / examinedBytes; entropy -= probability * Math.log2(probability); }
    await this.current(brainId, signal, "retained"); return { snapshotId: snapshot.id, contentSha256: snapshot.contentSha256, examinedBytes, expectedBytes, coverageComplete: examinedBytes === expectedBytes, byteHistogram: histogram, entropyBitsPerByte: entropy, sourceTimeOnly: true, semanticMeaningInferred: false };
  }
  private group(store: ProcessMemoryWorkspaceStore, snapshot: ProcessMemorySnapshot, args: Record<string, unknown>): unknown {
    memoryKeys(args, ["snapshotId", "groupId", "operation", "name", "segmentIds", "expectedRevision", "after", "limit"]); const groupId = memoryId(args.groupId);
    if (args.operation === "get") return store.group(snapshot.id, groupId, memoryWhole(args.after ?? 0, Number.MAX_SAFE_INTEGER, 0), memoryWhole(args.limit ?? 50, PROCESS_MEMORY_MAX_REGIONS));
    if (!["set", "add", "remove", "delete"].includes(String(args.operation))) throw new Error("Unsupported memory group operation.");
    const members = args.segmentIds ?? []; if (!Array.isArray(members) || members.length > PROCESS_MEMORY_MAX_REGIONS) throw new Error("Group updates use bounded member pages; add further pages explicitly.");
    return store.changeGroup(snapshot.id, groupId, args.operation as "set" | "add" | "remove" | "delete", args.name === undefined ? undefined : name(args.name), [...new Set(members.map(memoryId))], memoryWhole(args.expectedRevision, Number.MAX_SAFE_INTEGER - 1, 0));
  }
  private async context(store: ProcessMemoryWorkspaceStore, snapshot: ProcessMemorySnapshot, brainId: string, requestedMode: ProcessMemoryCaptureMode, requestId: string, signal: AbortSignal): Promise<ProcessMemoryContextResult> {
    const result: ProcessMemoryContextResult = { requestedMode, mode: "segmented", state: requestedMode === "partial" ? "not-requested" : snapshot.state === "complete" ? "unavailable" : "incomplete", snapshotId: snapshot.id, ...(snapshot.contentSha256 ? { snapshotSha256: snapshot.contentSha256 } : {}) };
    if (requestedMode === "partial") return result;
    if (snapshot.state !== "complete" || !snapshot.contentSha256) { if (requestedMode === "full") throw new ProcessMemoryWorkspaceError("Full context requires every requested byte, not an incomplete snapshot.", { snapshot, context: result }); return result; }
    const header = `${JSON.stringify({ format: "omni-memory-exact-context-jsonl-1", snapshotId: snapshot.id, snapshotSha256: snapshot.contentSha256, identity: snapshot.identity, expectedBytes: snapshot.expectedBytes, capturedBytes: snapshot.capturedBytes, atomicSnapshot: false, freshness: snapshot.freshness })}\n`;
    const record = (page: ProcessMemorySnapshotPage, dataBase64: string) => `${JSON.stringify({ segmentId: page.segmentId, address: page.address, length: page.length, sha256: page.sha256, observedAt: page.observedAt, dataBase64 })}\n`;
    let encodedBytes = Buffer.byteLength(header); for (const page of store.pages(snapshot.id)) encodedBytes += Buffer.byteLength(record(page, "")) + Math.ceil(page.length / 3) * 4;
    if (!Number.isSafeInteger(encodedBytes)) throw new Error("Exact DMA encoding exceeds safe byte accounting."); result.encodedBytes = encodedBytes;
    if (!this.dependencies.exactContext) { result.reason = "The exact native context receiver is not configured. Snapshot values remain available through segmented tools; recurrent summaries are not full-value context."; if (requestedMode === "full") throw new ProcessMemoryWorkspaceError(result.reason, { snapshot, context: result }); return result; }
    let consumed = false, finished = false, emittedBytes = 0, rawBytes = 0, pages = 0; const digest = createHash("sha256"), dependencies = this.dependencies, current = () => this.current(brainId, signal, "retained");
    let iterator: AsyncGenerator<string> | undefined;
    const records = async function* (): AsyncGenerator<string> {
        await current(); digest.update(header); emittedBytes += Buffer.byteLength(header); yield header;
        for (const page of store.pages(snapshot.id)) {
          await current(); const lease = await dependencies.admit(brainId, page.length * 12 + 65536, "exact DMA context record");
          try { const line = await store.withPage(snapshot.id, page, bytes => record(page, bytes.toString("base64"))); digest.update(line); emittedBytes += Buffer.byteLength(line); rawBytes += page.length; pages++; yield line; } finally { await lease.release(); }
        }
        await current(); finished = true;
      };
    const source: ProcessMemoryExactContextSource = { format: "omni-memory-exact-context-jsonl-1", requestId, snapshotId: snapshot.id, snapshotSha256: snapshot.contentSha256, capturedBytes: snapshot.capturedBytes, encodedBytes,
      records: () => { if (consumed) throw new Error("Exact DMA context stream has only one current receiver."); consumed = true; iterator = records(); return iterator; } };
    let proof: ProcessMemoryExactContextProof;
    try { proof = await this.dependencies.exactContext(brainId, source, signal); } finally { await iterator?.return(undefined); }
    await current();
    if (proof.receiver !== "native-exact-context-v1" || !["admitted", "unavailable", "insufficient-context", "stale"].includes(proof.state) || proof.requestId !== requestId || proof.snapshotId !== snapshot.id || proof.snapshotSha256 !== snapshot.contentSha256 || proof.encodedBytes !== encodedBytes || !Number.isSafeInteger(proof.requiredTokens) || proof.requiredTokens < 0 || !Number.isSafeInteger(proof.remainingTokens) || proof.remainingTokens < 0 || typeof proof.contextRevision !== "string" || !proof.contextRevision.length)
      throw new Error("Exact memory context receiver returned no current snapshot/encoding/capacity binding.");
    result.state = proof.state; result.requiredTokens = proof.requiredTokens; result.remainingTokens = proof.remainingTokens; result.contextRevision = proof.contextRevision; if (proof.reason) result.reason = proof.reason;
    if (proof.state === "admitted") {
      if (!proof.exactValues || !finished || emittedBytes !== encodedBytes || rawBytes !== snapshot.capturedBytes || pages !== snapshot.pageCount || proof.requiredTokens > proof.remainingTokens || proof.encodingSha256 !== digest.digest("hex")) throw new Error("Full DMA context was not completely consumed and admitted as exact current values.");
      result.mode = "full";
    } else if (requestedMode === "full") throw new ProcessMemoryWorkspaceError("The complete DMA values were not admitted into the current native context.", { snapshot, context: result });
    return result;
  }
  private async write(store: ProcessMemoryWorkspaceStore, snapshot: ProcessMemorySnapshot, args: Record<string, unknown>, brainId: string, requestId: string, signal: AbortSignal): Promise<unknown> {
    memoryKeys(args, ["snapshotId", "segmentId", "targetId", "offset", "dataBase64", "expectedBeforeSha256"]); const targetId = memoryId(args.targetId), segment = store.segment(snapshot.id, memoryId(args.segmentId)), bytes = memoryBytes(args.dataBase64), expected = memorySha(args.expectedBeforeSha256), offset = memoryWhole(args.offset ?? 0, size(segment), 0);
    await this.readRange(store, snapshot, segment, offset, bytes.length, brainId, signal, original => { if (processMemoryHash(original) !== expected) throw new Error("The approved preimage does not match these exact saved bytes."); });
    const identity = await this.native(brainId, "regions", { targetId, limit: 1 }, processMemoryHash(`${requestId}:write-identity`), signal);
    if (!same(identity.identity, snapshot.identity)) throw new Error("The fresh live target is not the saved process incarnation. No write was attempted.");
    await this.current(brainId, signal, "live");
    // Existing adapter owns current read-write lease, live preimage comparison,
    // exact write journal, real/partial receipts and no post-ACK-loss replay.
    return this.dependencies.adapter.execute(brainId, "write", { targetId, address: address(BigInt(segment.start) + BigInt(offset)), dataBase64: bytes.toString("base64"), expectedBeforeSha256: expected }, processMemoryHash(`${requestId}:write`), signal);
  }
  async forget(brainId: string): Promise<void> { const owned = [...this.active.values()].filter(value => value.brainId === brainId); for (const value of owned) value.controller.abort(new Error("The DMA workspace owner was unloaded/retired.")); await Promise.allSettled(owned.map(value => value.work)); }
  async shutdown(): Promise<void> { this.closing = true; const owned = [...this.active.values()]; for (const value of owned) value.controller.abort(new Error("DMA workspace is closing.")); await Promise.allSettled(owned.map(value => value.work)); }
}
