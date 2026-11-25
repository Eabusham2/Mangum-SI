/** Main-only saved reply origin; no neural/runtime/effect authority. */
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { constants as bufferConstants } from "node:buffer";
import { createHash } from "node:crypto";
import { constants, fstatSync, lstatSync, readSync, realpathSync, type BigIntStats } from "node:fs";
import { open, type FileHandle } from "node:fs/promises";
import { isAbsolute, join, resolve } from "node:path";
import { HostReceiveRamLease, SharedResourceRegistry, type HostReceiveMemoryReading } from "./sharedResourceRegistry";
import { ChatOutputReceiveExpectation } from "./chatOutputCustody";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember } from "./nativeJsonValues";
import { UltraNativeHostTreeWire } from "./ultraNativeTreeWire";
import { ultraPointer } from "./executionCheckpointPortability";

export interface ChatOutputSavedOriginOwnerContext {
  readonly brainDirectory: string;
  readonly brainId: string;
  readonly turnId: string;
  readonly inputSha256: string;
  readonly executionId: string | null;
  readonly registry: SharedResourceRegistry;
  readonly memoryReading: () => Promise<HostReceiveMemoryReading>;
}

export interface SavedChatPublication {
  readonly brainId: string; readonly originalRequestId: string;
  readonly originalMethod: "chat" | "resume_chat" | "resume_inherited_chat";
  readonly turnId: string; readonly inputSha256: string; readonly executionId: string | null;
  readonly lastStreamSequence: number; readonly outputTokens: number; readonly publishedText: string;
}
type Row = Record<string, any>;
type Held = { handle: FileHandle; path: string; stat?: BigIntStats; directory: boolean; mutableRoot: boolean;
  sha256?: string; closed: boolean };
const key = {}, issued = new WeakSet<ChatOutputSavedOrigin>(), retirements = new Set<ChatOutputSavedOrigin>();
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, SHA = /^[a-f0-9]{64}$/, CHECKPOINT = /^[a-f0-9]{32}$/;
const hash = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Saved chat origin requires a closed dictionary.");
  return value as Row;
};
function fields(value: Row, names: readonly string[]): void {
  if (Object.keys(value).length !== names.length || names.some(name => !Object.hasOwn(value, name)))
    throw new Error("Saved chat origin has unknown or missing fields.");
}
function integer(value: unknown, minimum = 0): number {
  if (!Number.isSafeInteger(value) || Number(value) < minimum) throw new Error("Saved chat origin requires exact nonnegative integer frontiers.");
  return Number(value);
}
function jsonWire(wire: string): string { return canonicalNativeJsonMember(`{"value":${wire}}`, "value"); }
function same(left: unknown, right: unknown): boolean { return jsonWire(JSON.stringify(left)) === jsonWire(JSON.stringify(right)); }
function wireInteger(wire: string, path: string | readonly string[]): number {
  const value = canonicalNativeJsonMember(wire, path);
  if (!/^(?:0|[1-9][0-9]*)$/.test(value)) throw new Error("Saved chat integer protocol tags changed their original wire type.");
  return integer(Number(value));
}
function encodedFieldPath(value: unknown, base: readonly string[], name: string): string[] {
  const source = row(value); map(source);
  const index = source.entries.findIndex((pair: unknown[]) => pair[0] === name);
  if (index < 0) throw new Error("Saved chat original encoded field is absent.");
  return [...base, "entries", String(index), "1"];
}
function map(value: unknown): Row {
  const source = row(value); fields(source, ["kind", "entries"]);
  if (source.kind !== "map" || !Array.isArray(source.entries)) throw new Error("Saved chat origin requires exact encoded map entries.");
  const output: Row = Object.create(null);
  for (const pair of source.entries) {
    if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || Object.hasOwn(output, pair[0]))
      throw new Error("Saved chat origin has malformed or duplicate encoded keys.");
    output[pair[0]] = pair[1];
  }
  return output;
}
function statIdentity(left: BigIntStats, right: BigIntStats, directory: boolean): boolean {
  return left.dev === right.dev && left.ino === right.ino && left.birthtimeNs === right.birthtimeNs &&
    (directory || left.size === right.size && left.mtimeNs === right.mtimeNs && left.ctimeNs === right.ctimeNs && left.nlink === right.nlink);
}
function closedHostTree(body: Row): void {
  const inventory = new Set<string>(), referenced = new Set<string>(); let bytes = 0, nodes = 0;
  for (const value of body.blobs) {
    const blob = row(value); fields(blob, ["sha256", "size"]);
    if (typeof blob.sha256 !== "string" || !SHA.test(blob.sha256) || inventory.has(blob.sha256)) throw new Error("Saved host byte-reference inventory differs.");
    inventory.add(blob.sha256); bytes = integer(bytes + integer(blob.size));
  }
  const visit = (node: any, depth: number): void => {
    if (depth > 128 || ++nodes > body.nodeCount || !Array.isArray(node)) throw new Error("Saved host tree exceeds its closed admitted metadata.");
    const [tag, value] = node;
    if (tag === "n" && node.length === 1) return;
    if (node.length !== 2) throw new Error("Saved host tree has unknown fields.");
    if (tag === "d") {
      if (!Array.isArray(value)) throw new Error("Saved host dictionary differs.");
      const keys = new Set<string>();
      for (const pair of value) {
        if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || keys.has(pair[0])) throw new Error("Saved host dictionary has duplicate fields.");
        keys.add(pair[0]); visit(pair[1], depth + 1);
      }
    } else if (["l", "t"].includes(tag) && Array.isArray(value)) { for (const child of value) visit(child, depth + 1); }
    else if (tag === "x" && typeof value === "string" && inventory.has(value)) referenced.add(value);
    else if (tag === "s" && typeof value === "string" || tag === "b" && typeof value === "boolean" ||
        tag === "f" && typeof value === "number" && Number.isFinite(value) || tag === "i" && typeof value === "string" && /^(?:0|-?[1-9][0-9]*)$/.test(value)) return;
    else throw new Error("Saved host tree contains unknown typed data.");
  };
  visit(body.tree, 0);
  if (nodes !== body.nodeCount || bytes !== body.payloadBytes || referenced.size !== inventory.size) throw new Error("Saved host node/byte-reference inventory does not close.");
}

/** Issued by an actual Main resume owner, never by BEGIN, error JSON or old RPC data.
 * It proves only the original publication metadata. Tensor/blob execution,
 * completion, effects, provider permissions and new-root ledger proof are separate.
 * Callers retain this owner until their no-more-origin-consumption boundary.
 */
export class ChatOutputSavedOrigin {
  #files: Held[] = []; #leases: HostReceiveRamLease[] = []; #buffers: Buffer[] = [];
  #scratch?: Buffer; #publication?: Readonly<SavedChatPublication>;
  #phase: "preparing" | "prepared" | "dispatched" | "closing" | "closed" = "preparing";
  #attempted = false;
  #preparing = false; #closingOperation = false;
  #dispatch?: Readonly<{ rawId: string; method: string }>;
  #rootMetadataSha256?: string; #hostManifestSha256?: string; #capsuleSha256?: string;
  constructor(issuer: object, private readonly expectation: ChatOutputReceiveExpectation,
    private readonly child: ChildProcessWithoutNullStreams, private readonly context: Readonly<ChatOutputSavedOriginOwnerContext>) {
    if (issuer !== key || !(expectation instanceof ChatOutputReceiveExpectation) || !(context.registry instanceof SharedResourceRegistry))
      throw new Error("Saved chat origin has no private Main issuer.");
    expectation.requireSavedOriginOwner(context, child); issued.add(this);
  }
  private current(): void {
    if (!issued.has(this) || this.#phase === "closing" || this.#phase === "closed") throw new Error("Saved chat origin has no open issued lifetime.");
    this.expectation.requireSavedOriginOwner(this.context, this.child);
    for (const held of this.#files) {
      if (held.closed || !held.stat) throw new Error("Saved chat origin retains an incomplete descriptor guard.");
      const actual = fstatSync(held.handle.fd, { bigint: true });
      if (held.mutableRoot && this.#phase === "dispatched") {
        // Atomic replacement can unlink this OLD selected inode. Its original
        // bytes, width and modification time remain authoritative, never the
        // newer named root. Read/hash that same retained FD, not its new name.
        if (!actual.isFile() || actual.dev !== held.stat.dev || actual.ino !== held.stat.ino ||
            actual.birthtimeNs !== held.stat.birthtimeNs || actual.size !== held.stat.size ||
            actual.mtimeNs !== held.stat.mtimeNs || actual.nlink < 0n || actual.nlink > 1n)
          throw new Error("Saved chat original root FD changed after dispatch.");
      } else {
        const named = lstatSync(held.path, { bigint: true });
        if (named.isSymbolicLink() || !statIdentity(held.stat, named, held.directory) || !statIdentity(held.stat, actual, held.directory))
          throw new Error("Saved chat origin selected file/path changed.");
      }
      if (held.sha256 && this.#scratch) {
        const digest = createHash("sha256"); let offset = 0;
        while (offset < Number(held.stat.size)) {
          const bytes = readSync(held.handle.fd, this.#scratch, 0, Math.min(this.#scratch.length, Number(held.stat.size) - offset), offset);
          if (!bytes) throw new Error("Saved chat original FD ended before its selected source size.");
          digest.update(this.#scratch.subarray(0, bytes)); offset += bytes;
        }
        if (digest.digest("hex") !== held.sha256) throw new Error("Saved chat original FD content changed.");
      }
    }
  }
  require(): void { this.current(); if (!this.#publication) throw new Error("Saved chat origin has not authenticated its publication."); }
  publication(): Readonly<SavedChatPublication> { this.require(); return this.#publication!; }
  sourceIdentity(): Readonly<{ rootMetadataSha256: string; hostManifestSha256: string; capsuleSha256: string }> {
    this.require(); return Object.freeze({ rootMetadataSha256: this.#rootMetadataSha256!,
      hostManifestSha256: this.#hostManifestSha256!, capsuleSha256: this.#capsuleSha256! });
  }
  bindDispatch(rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    this.require();
    if (this.#phase !== "prepared" || child !== this.child) throw new Error("Saved chat origin can bind only its one actual dispatch.");
    this.expectation.requireSavedOriginDispatch(this.context, rawId, method, child);
    this.current(); this.#dispatch = Object.freeze({ rawId, method }); this.#phase = "dispatched";
  }
  requireBound(expectation: ChatOutputReceiveExpectation, rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    if (!issued.has(this) || expectation !== this.expectation || child !== this.child || this.#phase !== "dispatched" ||
        !this.#dispatch || this.#dispatch.rawId !== rawId || this.#dispatch.method !== method)
      throw new Error("Saved chat origin has no exact privately dispatched Main transport.");
    this.require();
  }
  private async file(path: string, directory = false, mutableRoot = false): Promise<Held> {
    this.current();
    const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (directory ? constants.O_DIRECTORY ?? 0 : 0));
    // Retain the FD before the first fallible stat, including factory failure.
    const held: Held = { handle, path, directory, mutableRoot, closed: false }; this.#files.push(held);
    const stat = fstatSync(handle.fd, { bigint: true }); held.stat = stat;
    if (directory ? !stat.isDirectory() : !stat.isFile() || stat.nlink !== 1n) throw new Error("Saved chat origin requires independently owned regular metadata.");
    this.current(); return held;
  }
  private async json(path: string, expectedSha?: string, mutableRoot = false): Promise<{ value: Row; wire: string }> {
    const held = await this.file(path, false, mutableRoot), bytes = Number(held.stat!.size), forecast = bytes * 96 + 262144;
    if (!Number.isSafeInteger(bytes) || bytes < 2 || bytes > bufferConstants.MAX_LENGTH || bytes > bufferConstants.MAX_STRING_LENGTH || !Number.isSafeInteger(forecast))
      throw new Error("Saved chat origin metadata awaits an exactly representable allocation.");
    const lease = await this.context.registry.reserveHostReceive(this.context.brainId, this.child.pid!, bytes, forecast,
      this.context.memoryReading, () => this.current());
    this.#leases.push(lease); this.current();
    const raw = Buffer.allocUnsafeSlow(bytes); lease.bindBacking(raw); this.#buffers.push(raw);
    this.#scratch ??= Buffer.allocUnsafeSlow(32768);
    for (let offset = 0; offset < bytes;) {
      this.current(); const read = await held.handle.read(raw, offset, Math.min(32768, bytes - offset), offset);
      this.current(); if (!read.bytesRead) throw new Error("Saved chat metadata ended before its admitted exact size."); offset += read.bytesRead;
    }
    const sha = hash(raw); if (expectedSha !== undefined && sha !== expectedSha) throw new Error("Saved chat selected metadata checksum differs.");
    held.sha256 = sha; this.current();
    const wire = new TextDecoder("utf-8", { fatal: true }).decode(raw);
    jsonWire(wire); // Reject malformed/duplicate JSON without erasing source numeric lexemes.
    return { value: row(JSON.parse(wire)), wire };
  }
  private async directory(path: string): Promise<void> { await this.file(path, true); }
  async prepare(selection?: Readonly<{ checkpointId: string }>): Promise<void> {
    this.current();
    if (this.#phase !== "preparing" || this.#attempted) throw new Error("Saved chat origin preparation cannot reselect or rebaseline its source.");
    if (selection !== undefined && (typeof selection !== "object" || selection === null ||
        Object.keys(selection).join(",") !== "checkpointId" || typeof selection.checkpointId !== "string" || !CHECKPOINT.test(selection.checkpointId)))
      throw new Error("Saved chat origin selection only names its exact selected checkpoint.");
    this.#attempted = true; this.#preparing = true;
    try { await this.prepareSource(selection); }
    catch (error) { if (error instanceof Error) Object.assign(error, { retirementOwner: this }); throw error; }
    finally { this.#preparing = false; }
  }
  private async prepareSource(selection?: Readonly<{ checkpointId: string }>): Promise<void> {
    const context = this.context, base = resolve(context.brainDirectory), engine = join(base, "engine");
    if (!isAbsolute(base) || realpathSync(base) !== base) throw new Error("Saved chat origin cannot traverse a symlinked Main directory.");
    await this.directory(base); await this.directory(engine);
    const selected = await this.json(join(engine, "brain.json"), undefined, true), metadata = selected.value;
    if (metadata.brain_id !== context.brainId || metadata.config?.hardware_tier !== "ultra-workstation") throw new Error("Saved chat origin selected another brain/architecture.");
    if (metadata.ultra_connected !== undefined || context.executionId !== null)
      throw new Error("Saved chat Complete2 CURRENT-child origin is not yet qualified; no fallback source is selected.");
    if (metadata.ultraMetadataPublication !== undefined) throw new Error("Saved chat metadata-only ancestry requires its separate qualified provenance reader.");
    const parent = row(metadata.ultra_state); fields(parent, ["format", "version", "pointer", "metadataSha256"]);
    const pointer = ultraPointer(parent.pointer), pointerWire = canonicalNativeJsonMember(selected.wire, ["ultra_state", "pointer"]);
    if (parent.format !== "omni-ultra-complete-brain-state" || parent.version !== 1 ||
        canonicalNativeJsonMember(selected.wire, ["ultra_state", "version"]) !== "1" ||
        canonicalNativeJsonMember(pointerWire, "version") !== "1" ||
        !/^(?:0|[1-9][0-9]*)$/.test(canonicalNativeJsonMember(pointerWire, "revision")) ||
        pointer.owner !== `brain-ultra-complete:${hash(context.brainId)}` || !SHA.test(parent.metadataSha256) ||
        hash(omitNativeJsonObjectMember(selected.wire, "ultra_state")) !== parent.metadataSha256)
      throw new Error("Saved chat origin has no exact selected Complete parent metadata seal.");
    const store = join(engine, "ultra-state"), hostRoot = join(store, "host"), generation = join(hostRoot, pointer.generation);
    await this.directory(store); await this.directory(hostRoot); await this.directory(generation);
    const owner = await this.json(join(hostRoot, "OWNER.json")), marker = await this.json(join(generation, "generation.json"));
    if (!same(owner.value, { format: "omni-ultra-state-owner", version: 1, owner: pointer.owner }) ||
        !same(marker.value, { format: "omni-ultra-state-generation", version: 1, owner: pointer.owner,
          generation: pointer.generation, revision: pointer.revision }) || wireInteger(owner.wire, "version") !== 1 ||
        wireInteger(marker.wire, "version") !== 1 || wireInteger(marker.wire, "revision") !== pointer.revision)
      throw new Error("Saved chat selected host owner/generation differs.");
    await this.directory(join(generation, "blobs"));
    const manifest = await this.json(join(generation, "manifest.json"), pointer.manifestSha256), body = manifest.value;
    fields(body, ["format", "version", "owner", "generation", "revision", "tree", "nodeCount", "payloadBytes", "blobs"]);
    if (body.format !== "omni-ultra-state" || body.version !== 1 || body.owner !== pointer.owner ||
        body.generation !== pointer.generation || body.revision !== pointer.revision || !Array.isArray(body.blobs))
      throw new Error("Saved chat origin has another actual host manifest.");
    integer(body.nodeCount, 1); integer(body.payloadBytes);
    if (wireInteger(manifest.wire, "version") !== 1 || wireInteger(manifest.wire, "revision") !== pointer.revision)
      throw new Error("Saved host manifest protocol integer tags differ.");
    wireInteger(manifest.wire, "nodeCount"); wireInteger(manifest.wire, "payloadBytes"); closedHostTree(body);
    const tree = new UltraNativeHostTreeWire(manifest.wire), binding = row(tree.value("binding"));
    if (tree.value("format") !== "omni-ultra-complete-brain-state" || tree.integer("version") !== 1 ||
        tree.integer("revision") !== pointer.revision || tree.value("brainId") !== context.brainId ||
        tree.json("metadata") !== omitNativeJsonObjectMember(selected.wire, "ultra_state") ||
        !same(tree.value("neural"), row(metadata.mutable_state).pointer) ||
        !same(tree.value("memory"), row(row(metadata.substrate).persistence).pointer))
      throw new Error("Saved chat Complete host metadata/component seal differs.");
    fields(binding, ["format", "version", "neural", "memory", "parameterChecksum", "replay", "working"]);
    if (binding.format !== "omni-ultra-ingestion-generation-binding" || binding.version !== 1 || !SHA.test(binding.parameterChecksum) ||
        !same(binding.neural, metadata.mutable_state) || !same(binding.memory, metadata.substrate.persistence))
      throw new Error("Saved chat actual Complete host learned binding differs.");
    for (const name of ["replay", "working"]) {
      const history = row(binding[name]); fields(history, ["count", "highWaterId", "allocationSequence", "rowSha256"]);
      integer(history.count); integer(history.highWaterId); integer(history.allocationSequence);
      if (history.allocationSequence < history.highWaterId || !SHA.test(history.rowSha256)) throw new Error("Saved chat host history binding differs.");
    }
    const capsule = row(metadata.ultra_execution), checkpoint = capsule.checkpointId;
    if (typeof checkpoint !== "string" || !CHECKPOINT.test(checkpoint)) throw new Error("Saved chat origin has no exact selected execution checkpoint.");
    if (selection !== undefined && selection.checkpointId !== checkpoint) throw new Error("Saved chat origin is not the requested actual selected checkpoint.");
    const capsuleWire = canonicalNativeJsonMember(selected.wire, "ultra_execution"), capsuleSha = hash(capsuleWire);
    await this.directory(join(engine, ".execution")); await this.directory(join(engine, ".execution", checkpoint));
    const saved = await this.json(join(engine, ".execution", checkpoint, `m-${capsuleSha}.json`), capsuleSha);
    if (jsonWire(saved.wire) !== capsuleWire) throw new Error("Saved chat capsule differs from its actual selected parent.");
    const value = saved.value, frontier = row(value.frontier), state = row(value.neuralState), worker = row(value.worker), presentation = row(value.presentation);
    if (value.format !== "omni-native-execution-checkpoint" || value.version !== 3 || value.ultraNative !== true ||
        value.brainId !== context.brainId || value.status !== "suspended" || value.phase !== "reply-finalization" ||
        frontier.phase !== "native-chat-finalization-boundary" || frontier.exactSupportedResume !== true || frontier.checkpointId !== checkpoint ||
        frontier.turnId !== context.turnId || frontier.inputSha256 !== context.inputSha256 ||
        worker.brainId !== context.brainId || worker.turnId !== context.turnId || worker.lastStreamSequence !== frontier.lastStreamSequence ||
        worker.publishedText !== presentation.publishedText || !same(worker.actions, presentation.actions))
      throw new Error("Saved chat origin lost its actual finalization root/input/worker frontier.");
    if (state.format !== "omni-ultra-execution-neural-binding" || state.version !== 1 ||
        !same(state.neural, binding.neural) || !same(state.memory, binding.memory) || state.parameterChecksum !== binding.parameterChecksum ||
        !same(row(value.binding).mutable, binding.neural) || !same(value.binding.substrate, binding.memory) ||
        value.binding.coreSha256 !== binding.parameterChecksum || value.binding.brainId !== context.brainId || value.binding.turnId !== context.turnId ||
        hash(canonicalNativeJsonMember(saved.wire, "binding")) !== value.bindingId)
      throw new Error("Saved chat origin execution/Complete host bindings differ.");
    const payload = map(value.payload), cursor = row(payload.cursor);
    fields(payload, ["context", "cursor", "continuation", "privateRngOwner", "activityClock"]);
    fields(cursor, ["kind", "fields"]);
    if (cursor.kind !== "native-chat-finalization-v1") throw new Error("Saved chat origin is not the exact completed-finalization cursor.");
    const actual = map(cursor.fields), publication = map(actual.publication), continuation = map(payload.continuation), savedContext = map(payload.context);
    const rng = map(payload.privateRngOwner), clock = map(payload.activityClock);
    fields(actual, ["format", "version", "brainId", "turnId", "inputSha256", "generated", "inputLength", "emissionStart", "metadata", "publication"]);
    fields(publication, ["brainId", "originalRequestId", "originalMethod", "turnId", "inputSha256", "executionId", "lastStreamSequence", "outputTokens", "publishedText"]);
    if (actual.format !== "omni-native-chat-finalization" || actual.version !== 1 || actual.brainId !== context.brainId ||
        actual.turnId !== context.turnId || actual.inputSha256 !== context.inputSha256 ||
        savedContext.turn_id !== context.turnId || savedContext.input_sha256 !== context.inputSha256 ||
        !same(savedContext.generated, actual.generated) || savedContext.clean !== presentation.input ||
        continuation.format !== "omni-chat-finalization-continuation" || continuation.version !== 1 || continuation.phase !== "reply-finalization" ||
        (Object.hasOwn(continuation, "pendingBestWorkEndFeedback") && continuation.pendingBestWorkEndFeedback !== true))
      throw new Error("Saved chat original cursor/continuation differs.");
    fields(rng, ["format", "version", "brainId", "sampler", "host"]);
    fields(clock, ["format", "version", "elapsed", "paused"]);
    if (rng.format !== "omni-ultra-private-execution-rng" || rng.version !== 1 || rng.brainId !== context.brainId ||
        rng.sampler !== "typed-native-cursor" || rng.host !== "complete-native-parent" || clock.format !== "omni-native-activity-clock" ||
        clock.version !== 1 || clock.paused !== true || !Number.isFinite(clock.elapsed) || clock.elapsed < 0 || !same(clock, metadata.activity_clock))
      throw new Error("Saved chat private RNG/paused clock metadata differs.");
    const inputLength = integer(actual.inputLength, 1), emissionStart = integer(actual.emissionStart, inputLength), generated = row(actual.generated);
    const descriptor = row(row(value.files)[generated.file]);
    if (generated.kind !== "tensor" || typeof generated.file !== "string" || !/^t-\d+\.safetensors$/.test(generated.file) ||
        descriptor.dtype !== "torch.int64" || !Array.isArray(descriptor.shape) || descriptor.shape.length !== 2 || descriptor.shape[0] !== 1 ||
        integer(descriptor.shape[1], emissionStart) - inputLength !== integer(frontier.sampledTokens) ||
        emissionStart - inputLength !== integer(frontier.publishedTokens) || value.minimumContextTokens !== inputLength)
      throw new Error("Saved chat original generated-token descriptor/frontier differs.");
    if (publication.brainId !== context.brainId || publication.turnId !== context.turnId || publication.inputSha256 !== context.inputSha256 ||
        publication.executionId !== null || typeof publication.originalRequestId !== "string" || !ID.test(publication.originalRequestId) ||
        !["chat", "resume_chat"].includes(publication.originalMethod) || typeof publication.publishedText !== "string" ||
        integer(publication.lastStreamSequence) !== frontier.lastStreamSequence || publication.publishedText !== presentation.publishedText ||
        integer(publication.outputTokens) !== frontier.publishedTokens)
      throw new Error("Saved chat original publication differs from its actual Main root owner/frontier.");
    const cursorPath = encodedFieldPath(value.payload, ["payload"], "cursor"), actualPath = [...cursorPath, "fields"];
    const publicationPath = encodedFieldPath(cursor.fields, actualPath, "publication");
    for (const name of ["lastStreamSequence", "outputTokens"]) wireInteger(saved.wire, encodedFieldPath(actual.publication, publicationPath, name));
    for (const name of ["version", "inputLength", "emissionStart"]) wireInteger(saved.wire, encodedFieldPath(cursor.fields, actualPath, name));
    wireInteger(saved.wire, "version"); wireInteger(saved.wire, "minimumContextTokens");
    for (const name of ["lastStreamSequence", "sampledTokens", "publishedTokens"]) wireInteger(saved.wire, ["frontier", name]);
    this.current();
    this.#publication = Object.freeze({ ...publication }) as Readonly<SavedChatPublication>;
    this.#rootMetadataSha256 = hash(selected.wire); this.#hostManifestSha256 = pointer.manifestSha256; this.#capsuleSha256 = capsuleSha;
    this.#phase = "prepared"; this.require();
  }
  async close(): Promise<void> {
    if (!issued.has(this)) throw new Error("Saved chat origin cleanup has another issuer.");
    if (this.#phase === "closed") return;
    this.#phase = "closing"; this.#publication = undefined; this.#dispatch = undefined;
    if (this.#preparing || this.#closingOperation) {
      retirements.add(this);
      throw Object.assign(new Error("Saved chat origin retains its in-flight preparation/cleanup; retry the same owner after it settles."), { retirementOwner: this });
    }
    this.#closingOperation = true;
    try {
      for (const held of [...this.#files].reverse()) if (!held.closed) { await held.handle.close(); held.closed = true; }
      for (const lease of this.#leases) await lease.endAllocationPhase();
      this.#buffers = []; this.#scratch = undefined; this.#phase = "closed"; retirements.delete(this);
    } catch (error) {
      retirements.add(this); if (error instanceof Error) Object.assign(error, { retirementOwner: this }); throw error;
    } finally { this.#closingOperation = false; }
  }
  static issue(expectation: ChatOutputReceiveExpectation, child: ChildProcessWithoutNullStreams): ChatOutputSavedOrigin {
    if (!(expectation instanceof ChatOutputReceiveExpectation) ||
        expectation.savedOriginOwner !== ChatOutputReceiveExpectation.prototype.savedOriginOwner ||
        expectation.requireSavedOriginOwner !== ChatOutputReceiveExpectation.prototype.requireSavedOriginOwner ||
        expectation.requireSavedOriginDispatch !== ChatOutputReceiveExpectation.prototype.requireSavedOriginDispatch)
      throw new Error("Saved chat origin requires an unchanged actual Main expectation issuer.");
    const context = expectation.savedOriginOwner(child);
    return new ChatOutputSavedOrigin(key, expectation, child, context);
  }
}

export const issueChatOutputSavedOrigin = ChatOutputSavedOrigin.issue;
