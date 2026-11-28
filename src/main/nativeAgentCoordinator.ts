import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { lstat, open, rename, unlink } from "node:fs/promises";
import { join } from "node:path";
import { brainArchitectureChoice, isArchitectureChoice, requireSameMergeArchitecture } from "../shared/brainArchitecture";
import { NativeAgentAdmissionPending } from "./nativeAgentMessageRunner";
import type { AgentMergePreview, ArchitectureChoice, BrainDocument, BrainSummary } from "../shared/types";
import type { AgentParentMessage, NativeAgentCoordinatorEvent, NativeAgentJob, NativeAgentMergeJob, NativeAgentMessageJob, NativeAgentMessageReceipt, NativeAgentSummary } from "../shared/nativeAgents";
export type { NativeAgentCoordinatorEvent, NativeAgentJob, NativeAgentMergeJob, NativeAgentMessageJob, NativeAgentMessageReceipt, NativeAgentSummary } from "../shared/nativeAgents";
export interface NativeAgentCoordinatorAuthority { epoch: string; revision: string; enabled: boolean }
type Metadata = Pick<BrainDocument, "id" | "name" | "config" | "lineage" | "updatedAt">;
export interface NativeAgentCoordinatorOptions {
  repository: {
    list(): Promise<readonly Pick<BrainSummary, "id" | "parentId" | "instanceKind">[]>;
    get(id: string, includeState: false): Promise<Metadata>;
  };
  /** Exact Main-owned direct-parent relation; root-family membership is insufficient. */
  parentFor(childId: string): string | undefined | Promise<string | undefined>;
  childStatus(childId: string): NativeAgentSummary["state"] | Promise<NativeAgentSummary["state"]>;
  parentReady(parentId: string): boolean | Promise<boolean>;
  /** Shared native/helper slot+RCC observation. A false result leaves work queued. */
  canDispatchMessage?(parentId: string): boolean | Promise<boolean>;
  authority(parentId: string): Promise<NativeAgentCoordinatorAuthority>;
  sendChild(parentId: string, childId: string, text: string, signal: AbortSignal, turnId: string,
    assertCurrent: () => Promise<void>): Promise<NativeAgentMessageReceipt>;
  previewMerge(childId: string, parentId: string, assertCurrent?: () => Promise<void>, signal?: AbortSignal): Promise<AgentMergePreview>;
  merge(childId: string, parentId: string, reviewToken: string, assertCurrent?: () => Promise<void>, signal?: AbortSignal): Promise<Pick<BrainDocument, "id" | "updatedAt">>;
  brainRoot(parentId: string): string | Promise<string>;
  admitWrite(parentId: string, bytes: number): Promise<void>;
  admitRead?(parentId: string, bytes: number): Promise<void>;
  now?: () => Date;
  uuid?: () => string;
}
interface Seal { rootId: string; architecture: ArchitectureChoice }
/** The live pairing is Main-owned and never serialized. The marker prevents a
 * recovered queued job from being promoted to an unrestricted Studio job. */
interface CompanionOrigin { signal: AbortSignal; assertCurrent(): Promise<void> }
interface ReviewedRevisions { parentUpdatedAt: string; childUpdatedAt: string }
export interface CompanionNativeMergePreview {
  parentId: string; childId: string; sourceName: string; targetName: string; preview: AgentMergePreview;
}
interface CompanionReviewSeal extends ReviewedRevisions {
  epoch: number; authority: NativeAgentCoordinatorAuthority; preview: AgentMergePreview;
}
interface StoredJob {
  job: NativeAgentJob; authority: NativeAgentCoordinatorAuthority; seal: Seal;
  origin?: "companion"; reviewedRevisions?: ReviewedRevisions;
}
interface Document { format: "omni-native-agent-coordination"; version: 1; parentId: string; jobs: StoredJob[]; incoming?: AgentParentMessage[] }
interface Active { controller: AbortController; done: Promise<void>; stored: StoredJob }
const FILE = "native-agent-coordination.json";
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const unsettled = new Set(["sending", "previewing", "applying"]);
const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
function id(value: unknown): string {
  if (typeof value !== "string" || !ID.test(value)) throw new Error("Native-agent coordination requires an exact saved identity.");
  return value;
}
function words(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.includes("\0")) throw new Error("Native-agent messages need nonempty text.");
  return value;
}
function canonical(value: unknown): string {
  const sort = (item: unknown): unknown => Array.isArray(item) ? item.map(sort) : item && typeof item === "object"
    ? Object.fromEntries(Object.entries(item).filter(([, child]) => child !== undefined).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, sort(child)])) : item;
  return JSON.stringify(sort(value));
}
function message(error: unknown): string { return (error instanceof Error ? error.message : String(error)).replace(/[\r\n\0]+/g, " ").slice(0, 1000); }

/** Coordination only: all native chat/merge work remains in its existing services. */
export class NativeAgentCoordinator {
  private readonly documents = new Map<string, Document>();
  private readonly queues = new Map<string, Promise<unknown>>();
  private readonly active = new Map<string, Active>();
  private readonly closing = new Set<string>();
  private readonly epochs = new Map<string, number>();
  private readonly listeners = new Set<(event: NativeAgentCoordinatorEvent) => void>();
  private readonly lastErrors = new Map<string, string>();
  private readonly replyAcks = new WeakSet<NativeAgentMessageJob>();
  private readonly companionOrigins = new Map<string, CompanionOrigin>();
  private readonly companionMergeReviews = new WeakMap<CompanionNativeMergePreview, CompanionReviewSeal>();
  private closed = false;
  constructor(private readonly options: NativeAgentCoordinatorOptions) {}
  private now(): string { return (this.options.now?.() ?? new Date()).toISOString(); }
  private uuid(): string { return id(this.options.uuid?.() ?? randomUUID()); }
  private key(parent: string, job: string): string { return `${parent}:${job}`; }
  private epoch(parent: string): number { return this.epochs.get(parent) ?? 0; }
  private requireOpen(parent: string, epoch = this.epoch(parent)): void {
    if (this.closed || this.closing.has(parent) || this.epoch(parent) !== epoch) throw new Error("Native-agent owner is closed or superseded.");
  }
  private queue<T>(parent: string, work: () => Promise<T>): Promise<T> {
    const next = (this.queues.get(parent) ?? Promise.resolve()).catch(() => undefined).then(work);
    this.queues.set(parent, next);
    void next.finally(() => { if (this.queues.get(parent) === next) this.queues.delete(parent); }).catch(() => undefined);
    return next;
  }
  private async root(parent: string): Promise<string> {
    const root = await this.options.brainRoot(parent), stat = await lstat(root);
    if (!stat.isDirectory() || stat.isSymbolicLink()) throw new Error("Native-agent data requires its private parent directory.");
    return root;
  }
  private async write(doc: Document): Promise<void> {
    const body = canonical(doc), digest = createHash("sha256").update(body).digest("hex"), payload = `{"document":${body},"sha256":"${digest}"}`;
    const bytes = Buffer.byteLength(payload) * 3 + 4096;
    if (!Number.isSafeInteger(bytes)) throw new Error("Native-agent data exceeds finite RCC accounting.");
    await this.options.admitWrite(doc.parentId, bytes);
    const root = await this.root(doc.parentId), target = join(root, FILE), temporary = join(root, `${FILE}.${this.uuid()}.tmp`);
    let created = false;
    try {
      const handle = await open(temporary, "wx", 0o600); created = true;
      try { await handle.writeFile(payload, "utf8"); await handle.sync(); } finally { await handle.close(); }
      await rename(temporary, target); created = false;
    } finally { if (created) await unlink(temporary).catch(() => undefined); }
  }
  private validate(doc: Document, parent: string): void {
    if (doc?.format !== "omni-native-agent-coordination" || doc.version !== 1 || doc.parentId !== parent || !Array.isArray(doc.jobs)) throw new Error("Native-agent coordination owner/format mismatch.");
    const ids = new Set<string>(), requests = new Set<string>();
    const messages = new Set<string>();
    if (doc.incoming !== undefined && !Array.isArray(doc.incoming)) throw new Error("Invalid agent inbox.");
    for (const row of doc.incoming ?? []) {
      id(row.id); id(row.senderId); words(row.text);
      if (row.parentId !== parent || row.senderId === parent || !["native", "helper"].includes(row.senderKind) ||
          !["queued", "dispatching", "steered", "delivered", "interrupted"].includes(row.state) ||
          row.forkFrom !== undefined && !["self", "parent"].includes(row.forkFrom) || messages.has(row.id))
        throw new Error("Invalid agent inbox message.");
      messages.add(row.id);
    }
    for (const stored of doc.jobs) {
      const job = stored.job; id(job.id); id(job.childId); id(job.requestId);
      if (job.parentId !== parent || job.childId === parent || ids.has(job.id) || requests.has(job.requestId) || !["message", "merge"].includes(job.kind) ||
          !["queued", "sending", "previewing", "applying", "complete", "applied", "failed", "interrupted", "cancelled"].includes(job.state) ||
          stored.origin !== undefined && stored.origin !== "companion" ||
          (stored.origin === "companion" && job.kind === "merge") !== Boolean(stored.reviewedRevisions))
        throw new Error("Native-agent coordination contains an invalid job.");
      ids.add(job.id); requests.add(job.requestId); this.authority(stored.authority); id(stored.seal.rootId);
      if (!isArchitectureChoice(stored.seal.architecture)) throw new Error("Native-agent architecture seal is invalid.");
      if (job.kind === "message") words(job.text);
      else if (job.sourceRetained !== true || job.mergePolicy !== "existing-reviewed-native-overlay") throw new Error("Native-agent merge policy changed.");
      else if (stored.reviewedRevisions) {
        if (typeof stored.reviewedRevisions.parentUpdatedAt !== "string" || typeof stored.reviewedRevisions.childUpdatedAt !== "string" || !job.preview)
          throw new Error("The companion merge lost its exact saved review.");
        this.checkPreview(parent, job.childId, job.preview);
      }
    }
  }
  private async load(parent: string): Promise<Document> {
    const existing = this.documents.get(parent); if (existing) return existing;
    let handle;
    try { handle = await open(join(await this.root(parent), FILE), constants.O_RDONLY | constants.O_NOFOLLOW); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      const empty: Document = { format: "omni-native-agent-coordination", version: 1, parentId: parent, jobs: [] };
      this.documents.set(parent, empty); return empty;
    }
    let doc: Document;
    try {
      const info = await handle.stat();
      if (!info.isFile() || info.nlink !== 1) throw new Error("Native-agent coordination must be a private regular file.");
      const bytes = info.size * 4 + 4096;
      if (!Number.isSafeInteger(bytes)) throw new Error("Native-agent data has no finite RCC size.");
      await (this.options.admitRead ?? this.options.admitWrite)(parent, bytes);
      const wrapper = JSON.parse(await handle.readFile("utf8")) as { document: Document; sha256: string };
      if (createHash("sha256").update(canonical(wrapper.document)).digest("hex") !== wrapper.sha256) throw new Error("Native-agent coordination checksum failed.");
      doc = wrapper.document; this.validate(doc, parent);
    } finally { await handle.close(); }
    let changed = false;
    for (const row of doc.incoming ?? []) if (row.state === "dispatching") { row.state = "interrupted"; changed = true; }
    for (const { job, origin } of doc.jobs) {
      if (unsettled.has(job.state)) {
        job.state = "interrupted"; job.updatedAt = this.now();
        job.error = "The host stopped before a confirmed outcome. This operation will not be replayed."; changed = true;
      } else if (origin === "companion" && job.state === "queued") {
        job.state = "cancelled"; job.updatedAt = this.now();
        job.error = "The original companion pairing cannot be restored for dispatch."; changed = true;
      }
    }
    if (changed) await this.write(doc);
    for (const stored of doc.jobs) if (stored.job.kind === "message" && stored.job.state === "complete" && stored.job.reply) this.replyAcks.add(stored.job);
    this.documents.set(parent, doc); return doc;
  }
  private authority(value: NativeAgentCoordinatorAuthority): NativeAgentCoordinatorAuthority {
    if (!value || typeof value.epoch !== "string" || !value.epoch || typeof value.revision !== "string" || !value.revision || typeof value.enabled !== "boolean")
      throw new Error("Native-agent permission authority cannot be verified.");
    return clone(value);
  }
  private async family(parent: string, child: string, expected?: Seal): Promise<{ parent: Metadata; child: Metadata; seal: Seal }> {
    if (parent === child || await this.options.parentFor(child) !== parent) throw new Error("Only this exact parent's native agent fork is accessible.");
    const [target, source] = await Promise.all([this.options.repository.get(parent, false), this.options.repository.get(child, false)]);
    if (target.id !== parent || source.id !== child || source.lineage.parentId !== parent || source.lineage.rootId !== target.lineage.rootId)
      throw new Error("Native-agent direct lineage or immutable origin changed.");
    const seal = { rootId: id(target.lineage.rootId), architecture: requireSameMergeArchitecture([target.config, source.config]) };
    if (expected && canonical(expected) !== canonical(seal)) throw new Error("Native-agent family or architecture changed after the request.");
    return { parent: target, child: source, seal };
  }
  private async requireListedCompanionFork(parent: string, child: string): Promise<void> {
    // Imported or duplicated instances can retain lineage metadata. The
    // companion only controls the saved native forks it is allowed to list.
    if (!(await this.options.repository.list()).some(row => row.id === child && row.parentId === parent && row.instanceKind === "fork"))
      throw new Error("This brain is not a listed native fork of the selected parent.");
  }
  private async current(parent: string, child: string, stored: StoredJob, epoch: number, signal: AbortSignal): Promise<void> {
    signal.throwIfAborted(); this.requireOpen(parent, epoch);
    const fresh = this.authority(await this.options.authority(parent));
    if (!fresh.enabled || canonical(fresh) !== canonical(stored.authority)) throw new Error("Native-agent permissions changed after this queued request.");
    await this.family(parent, child, stored.seal);
    if (stored.origin === "companion") await this.requireCompanionOrigin(stored);
    signal.throwIfAborted(); this.requireOpen(parent, epoch);
  }
  private companionOrigin(stored: StoredJob): CompanionOrigin | undefined {
    return stored.origin === "companion" ? this.companionOrigins.get(this.key(stored.job.parentId, stored.job.id)) : undefined;
  }
  private async requireCompanionOrigin(stored: StoredJob): Promise<void> {
    const origin = this.companionOrigin(stored);
    if (!origin) throw new Error("The original companion pairing is unavailable.");
    origin.signal.throwIfAborted(); await origin.assertCurrent(); origin.signal.throwIfAborted();
  }
  private emit(parentId: string, job?: NativeAgentJob, error?: string): void {
    const event: NativeAgentCoordinatorEvent = { parentId, ...(job ? { job: clone(job) } : {}), ...(error ? { error } : {}) };
    for (const listener of this.listeners) { try { listener(clone(event)); } catch { /* UI is not authority. */ } }
  }
  subscribe(listener: (event: NativeAgentCoordinatorEvent) => void): () => void { this.listeners.add(listener); return () => this.listeners.delete(listener); }

  async list(parentId: string): Promise<NativeAgentSummary[]> {
    const parent = id(parentId), result: NativeAgentSummary[] = [];
    for (const row of await this.options.repository.list()) {
      if (row.id === parent || row.instanceKind && row.instanceKind !== "fork" || row.parentId && row.parentId !== parent || await this.options.parentFor(row.id) !== parent) continue;
      const child = await this.family(parent, row.id);
      result.push({ id: row.id, parentId: parent, name: child.child.name, rootId: child.seal.rootId, architecture: brainArchitectureChoice(child.child.config), state: await this.options.childStatus(row.id), kind: "native" });
    }
    return result;
  }
  message(parentId: string, childId: string, input: { requestId: string; text: string }, current?: () => Promise<void>): Promise<NativeAgentMessageJob> {
    return this.enqueue(id(parentId), id(childId), id(input.requestId), words(input.text), current) as Promise<NativeAgentMessageJob>;
  }
  async canMessage(parentId: string): Promise<boolean> { return this.authority(await this.options.authority(id(parentId))).enabled; }
  messageCompanion(parentId: string, childId: string, input: { requestId: string; text: string },
    origin: CompanionOrigin): Promise<NativeAgentMessageJob> {
    const current = async () => { origin.signal.throwIfAborted(); await origin.assertCurrent(); origin.signal.throwIfAborted(); };
    return this.enqueue(id(parentId), id(childId), id(input.requestId), words(input.text), current, origin) as Promise<NativeAgentMessageJob>;
  }
  private checkPreview(parent: string, child: string, preview: AgentMergePreview): void {
    if (preview.sourceBrainId !== child || preview.targetBrainId !== parent || !/^[a-f0-9]{64}$/.test(preview.reviewToken))
      throw new Error("Native merge preview belongs to another source or parent.");
  }
  private requireReviewedRevisions(family: { parent: Metadata; child: Metadata }, review: ReviewedRevisions): void {
    if (family.parent.updatedAt !== review.parentUpdatedAt || family.child.updatedAt !== review.childUpdatedAt)
      throw new Error("The exact fork or parent changed. Review the merge again.");
  }
  async previewCompanionMerge(parentId: string, childId: string, origin: CompanionOrigin): Promise<CompanionNativeMergePreview> {
    const parent = id(parentId), child = id(childId), epoch = this.epoch(parent);
    const checkOrigin = async () => {
      origin.signal.throwIfAborted(); this.requireOpen(parent, epoch);
      await origin.assertCurrent(); origin.signal.throwIfAborted(); this.requireOpen(parent, epoch);
    };
    await checkOrigin();
    await this.requireListedCompanionFork(parent, child);
    const selected = await this.family(parent, child), authority = this.authority(await this.options.authority(parent));
    if (!authority.enabled || !await this.options.parentReady(parent) || await this.options.childStatus(child) !== "idle" ||
        this.options.canDispatchMessage && !await this.options.canDispatchMessage(parent))
      throw new Error("Merge review requires the exact idle fork, idle loaded parent, and an available agent slot.");
    const revisions = { parentUpdatedAt: selected.parent.updatedAt, childUpdatedAt: selected.child.updatedAt };
    const current = async () => {
      await checkOrigin();
      if (canonical(this.authority(await this.options.authority(parent))) !== canonical(authority))
        throw new Error("Native-agent permissions changed during this merge review.");
      this.requireReviewedRevisions(await this.family(parent, child, selected.seal), revisions);
      await checkOrigin();
    };
    await current();
    const preview = await this.options.previewMerge(child, parent, current, origin.signal);
    this.checkPreview(parent, child, preview);
    if (preview.substrate.weightsAveraged !== false || !await this.options.parentReady(parent) || await this.options.childStatus(child) !== "idle")
      throw new Error("The native merge preview lost its quiet exact owner.");
    await current();
    const review = { parentId: parent, childId: child, sourceName: selected.child.name, targetName: selected.parent.name, preview };
    this.companionMergeReviews.set(review, { ...revisions, epoch, authority, preview: clone(preview) });
    return review;
  }
  queueCompanionMerge(parentId: string, childId: string, requestId: string, review: CompanionNativeMergePreview,
    origin: CompanionOrigin): Promise<NativeAgentMergeJob> {
    const parent = id(parentId), child = id(childId), reviewed = this.companionMergeReviews.get(review);
    if (!reviewed || review.parentId !== parent || review.childId !== child || reviewed.preview.conflicts.length ||
        reviewed.preview.learnedMiniRoles === 0)
      throw new Error("This exact companion merge does not have an applicable Main review.");
    this.companionMergeReviews.delete(review);
    const current = async () => { origin.signal.throwIfAborted(); await origin.assertCurrent(); origin.signal.throwIfAborted(); };
    return this.enqueue(parent, child, id(requestId), undefined, current, origin, reviewed) as Promise<NativeAgentMergeJob>;
  }
  /** Main-authenticated agent delivery within the existing saved owner. */
  async receiveParentMessage(input: Omit<AgentParentMessage, "state">, current: () => Promise<void>): Promise<AgentParentMessage> {
    const parent = id(input.parentId), sender = id(input.senderId), key = id(input.id);
    if (parent === sender || Buffer.byteLength(words(input.text)) > 3800 ||
        !["native", "helper"].includes(input.senderKind) || input.forkFrom !== undefined && !["self", "parent"].includes(input.forkFrom) ||
        input.senderKind === "helper" && input.forkFrom === "self") throw new Error("Invalid agent message or native fork source.");
    return this.queue(parent, async () => {
      this.requireOpen(parent); await current();
      if (input.senderKind === "native") await this.family(parent, sender);
      const doc = await this.load(parent), rows = doc.incoming ??= [];
      const prior = rows.find(row => row.id === key);
      if (prior) {
        if (canonical({ ...prior, state: "queued" }) !== canonical({ ...input, state: "queued" })) throw new Error("Agent message identity was reused.");
        return clone(prior);
      }
      const row: AgentParentMessage = { ...input, state: "queued" };
      await current(); this.requireOpen(parent); rows.push(row);
      try { await this.write(doc); } catch (error) { rows.pop(); throw error; }
      return clone(row);
    });
  }
  async parentInbox(parentId: string): Promise<AgentParentMessage[]> {
    const parent = id(parentId);
    return this.queue(parent, async () => clone((await this.load(parent)).incoming ?? []));
  }
  async settleParentMessage(parentId: string, messageId: string, from: AgentParentMessage["state"], to: AgentParentMessage["state"]): Promise<boolean> {
    const parent = id(parentId), key = id(messageId);
    return this.queue(parent, async () => {
      this.requireOpen(parent);
      const doc = await this.load(parent), row = doc.incoming?.find(value => value.id === key);
      if (!row || row.state !== from) return false;
      row.state = to;
      try { await this.write(doc); } catch (error) { row.state = from; throw error; }
      return true;
    });
  }
  queueMerge(parentId: string, childId: string, input: { requestId: string }, current?: () => Promise<void>): Promise<NativeAgentMergeJob> {
    return this.enqueue(id(parentId), id(childId), id(input.requestId), undefined, current) as Promise<NativeAgentMergeJob>;
  }
  private enqueue(parent: string, child: string, requestId: string, content?: string, current?: () => Promise<void>,
    companion?: CompanionOrigin, reviewed?: CompanionReviewSeal): Promise<NativeAgentJob> {
    const epoch = this.epoch(parent);
    return this.queue(parent, async () => {
      this.requireOpen(parent, epoch); await current?.();
      const doc = await this.load(parent), prior = doc.jobs.find(item => item.job.requestId === requestId);
      const kind = content === undefined ? "merge" : "message";
      if (companion) await this.requireListedCompanionFork(parent, child);
      if (prior) {
        if (prior.job.childId !== child || prior.job.kind !== kind || Boolean(prior.origin) !== Boolean(companion) ||
            prior.job.kind === "message" && prior.job.text !== content) throw new Error("Native-agent request id was reused for different work.");
        if (companion) { await this.family(parent, child, prior.seal); await current?.(); }
        return clone(prior.job);
      }
      if (kind === "merge" && doc.jobs.some(item => item.job.kind === "merge" && item.job.childId === child && ["queued", "previewing", "applying", "interrupted"].includes(item.job.state)))
        throw new Error("This fork already has a pending or unconfirmed merge. Inspect that job; do not repeat its effects.");
      const family = await this.family(parent, child), authority = this.authority(await this.options.authority(parent));
      if (!authority.enabled) throw new Error("Agents are disabled for this parent.");
      if (reviewed) {
        if (reviewed.epoch !== epoch || canonical(reviewed.authority) !== canonical(authority)) throw new Error("The companion merge review is no longer current.");
        this.requireReviewedRevisions(family, reviewed);
      }
      await current?.(); this.requireOpen(parent, epoch);
      const now = this.now(), common = { id: this.uuid(), requestId, parentId: parent, childId: child, createdAt: now, updatedAt: now };
      const job: NativeAgentJob = content === undefined ? { ...common, kind: "merge", state: "queued", sourceRetained: true,
        mergePolicy: "existing-reviewed-native-overlay", ...(reviewed ? { preview: reviewed.preview } : {}) }
        : { ...common, kind: "message", text: content, state: "queued" };
      doc.jobs.push({ job, authority, seal: family.seal, ...(companion ? { origin: "companion" } : {}),
        ...(reviewed ? { reviewedRevisions: { parentUpdatedAt: reviewed.parentUpdatedAt, childUpdatedAt: reviewed.childUpdatedAt } } : {}) });
      try { await this.write(doc); }
      catch (error) { doc.jobs.splice(doc.jobs.findIndex(item => item.job === job), 1); throw error; }
      try { await current?.(); this.requireOpen(parent, epoch); }
      catch (error) {
        job.state = "cancelled"; job.error = "The request was superseded before dispatch: " + message(error); job.updatedAt = this.now();
        await this.write(doc); this.emit(parent, job); throw error;
      }
      if (companion) this.companionOrigins.set(this.key(parent, job.id), companion);
      this.emit(parent, job); return clone(job);
    });
  }
  async jobs(parentId: string): Promise<NativeAgentJob[]> { const parent = id(parentId); return this.queue(parent, async () => clone((await this.load(parent)).jobs.map(item => item.job))); }
  async status(parentId: string, jobId: string): Promise<NativeAgentJob> {
    const parent = id(parentId), selected = id(jobId);
    return this.queue(parent, async () => { const stored = (await this.load(parent)).jobs.find(item => item.job.id === selected); if (!stored) throw new Error("Native-agent job was not found for this parent."); return clone(stored.job); });
  }
  /** Main-only terminal receipt recovery. Never exposed as a tool/IPC action.
   * The message runner supplies this only after actual Core/ledger/close ACKs.
   */
  async recoverReply(parentId: string, receipt: NativeAgentMessageReceipt): Promise<NativeAgentMessageJob> {
    const parent = id(parentId);
    if (!receipt || typeof receipt !== "object" || Array.isArray(receipt) ||
        ![Object.prototype, null].includes(Object.getPrototypeOf(receipt)) ||
        Reflect.ownKeys(receipt).some(key => typeof key !== "string" || !["childId", "turnId", "text", "messageId"].includes(key)) ||
        typeof receipt.text !== "string" || receipt.text.includes("\0")) throw new Error("Recovery needs the actual closed scalar native reply receipt.");
    const actual: NativeAgentMessageReceipt = { childId: id(receipt.childId), turnId: id(receipt.turnId),
      messageId: id(receipt.messageId), text: receipt.text };
    // The original dispatch may still be settling its interruption record.
    // Join outside the persistence queue, then attach its real closed result.
    const active = this.active.get(this.key(parent, actual.turnId));
    if (active) await active.done.catch(() => undefined);
    return this.queue(parent, async () => {
      await this.root(parent);
      const doc = await this.load(parent), stored = doc.jobs.find(item => item.job.id === actual.turnId);
      if (!stored || stored.job.kind !== "message" || stored.job.parentId !== parent || stored.job.childId !== actual.childId)
        throw new Error("Native reply recovery belongs to another parent, child or message job.");
      const job = stored.job;
      if (!["sending", "interrupted", "failed", "cancelled", "complete"].includes(job.state)) throw new Error("This native message has no dispatched outcome to recover.");
      if (job.reply && canonical(job.reply) !== canonical(actual)) throw new Error("Native reply recovery cannot replace a different committed reply.");
      if (job.state === "complete" && job.reply && this.replyAcks.has(job)) return clone(job);
      const before = clone(job);
      job.reply = clone(actual); job.state = "complete"; job.updatedAt = this.now();
      job.detail = "Recovered confirmed saved reply after cleanup."; delete job.error;
      // An old failed write cannot become a successful no-op from cached
      // state. Only a known previous durable ACK makes identical retries cheap.
      try { await this.write(doc); }
      catch (error) { stored.job = before; throw error; }
      this.replyAcks.add(job);
      this.emit(parent, job); return clone(job);
    });
  }
  cancel(parentId: string, jobId: string): Promise<NativeAgentJob> { return this.cancelJob(parentId, jobId); }
  stopCompanionMessage(parentId: string, jobId: string, requireCurrent: () => Promise<void>): Promise<NativeAgentJob> {
    return this.cancelJob(parentId, jobId, { kind: "message", requireCurrent });
  }
  ownsCompanionMerge(parentId: string, jobId: string, signal?: AbortSignal): boolean {
    return Boolean(signal && !signal.aborted && this.companionOrigins.get(this.key(parentId, jobId))?.signal === signal);
  }
  stopCompanionMerge(parentId: string, jobId: string, origin: CompanionOrigin): Promise<NativeAgentJob> {
    return this.cancelJob(parentId, jobId, { kind: "merge", requireCurrent: origin.assertCurrent, signal: origin.signal });
  }
  private async cancelJob(parentId: string, jobId: string,
    companion?: { kind: NativeAgentJob["kind"]; requireCurrent: () => Promise<void>; signal?: AbortSignal }): Promise<NativeAgentJob> {
    const parent = id(parentId), selected = id(jobId);
    return this.queue(parent, async () => {
      const doc = await this.load(parent), stored = doc.jobs.find(item => item.job.id === selected); if (!stored) throw new Error("Native-agent job was not found for this parent.");
      const job = stored.job;
      if (companion) {
        if (job.kind !== companion.kind || job.kind === "merge" &&
            !this.ownsCompanionMerge(parent, selected, companion.signal))
          throw new Error("This is not a matching native job that this companion can stop.");
        await this.requireListedCompanionFork(parent, job.childId);
        await this.family(parent, job.childId, stored.seal);
        await companion.requireCurrent(); this.requireOpen(parent); companion.signal?.throwIfAborted();
        if (!["queued", job.kind === "merge" ? "previewing" : "sending"].includes(job.state) || job.cancellationRequested) return clone(job);
      }
      if (job.state === "applying") { job.detail = "The existing merge is applying. Its actual outcome will be retained; it cannot be claimed cancelled."; }
      else if (["queued", "previewing", "sending"].includes(job.state)) {
        job.cancellationRequested = true; this.active.get(this.key(parent, selected))?.controller.abort(new Error("Native-agent operation cancelled."));
        if (job.state === "queued") { job.state = "cancelled"; this.companionOrigins.delete(this.key(parent, selected)); }
      }
      job.updatedAt = this.now(); await this.write(doc); this.emit(parent, job); return clone(job);
    });
  }
  async tick(parentId?: string): Promise<void> {
    if (this.closed) return;
    const parents = parentId ? [id(parentId)] : [...this.documents.keys()];
    for (const parent of parents) {
      if (this.closing.has(parent)) continue;
      try {
        await this.queue(parent, async () => {
          this.requireOpen(parent); const doc = await this.load(parent);
          const parentActive = [...this.active.values()].filter(active => active.stored.job.parentId === parent);
          if (parentActive.some(active => active.stored.job.kind === "merge")) return;
          const activeChildren = new Set(parentActive.map(active => active.stored.job.childId));
          let activeCount = parentActive.length;
          for (const stored of doc.jobs) {
            if (stored.job.state !== "queued" || this.active.has(this.key(parent, stored.job.id))) continue;
            // An earlier requested merge is a barrier: let existing messages
            // finish, rather than allowing new messages to starve its writer.
            if (stored.job.kind === "merge" && activeCount > 0) break;
            if (activeChildren.has(stored.job.childId)) continue;
            try {
              if (stored.origin === "companion") await this.requireCompanionOrigin(stored);
              const child = await this.options.childStatus(stored.job.childId);
              if (child !== "idle" || stored.job.kind === "merge" && !await this.options.parentReady(parent)) {
                if (stored.job.kind === "merge") break;
                continue;
              }
              if ((stored.job.kind === "message" || stored.reviewedRevisions) &&
                  this.options.canDispatchMessage && !await this.options.canDispatchMessage(parent)) continue;
              if (stored.origin === "companion") await this.requireListedCompanionFork(parent, stored.job.childId);
              const epoch = this.epoch(parent), controller = new AbortController();
              await this.current(parent, stored.job.childId, stored, epoch, controller.signal);
              stored.job.state = stored.job.kind === "merge" ? "previewing" : "sending"; stored.job.updatedAt = this.now();
              delete stored.job.error; delete stored.job.detail;
              await this.write(doc); this.requireOpen(parent, epoch); this.emit(parent, stored.job);
              const active: Active = { controller, stored, done: Promise.resolve() };
              this.active.set(this.key(parent, stored.job.id), active);
              active.done = Promise.resolve().then(() => this.dispatch(doc, stored, active, epoch));
              void active.done.catch(error => this.emit(parent, undefined, message(error)));
              activeChildren.add(stored.job.childId); activeCount++;
              if (stored.job.kind === "merge") break;
            } catch (error) {
              const origin = this.companionOrigin(stored);
              stored.job.state = stored.origin === "companion" && (!origin || origin.signal.aborted) ? "cancelled" : "failed";
              this.companionOrigins.delete(this.key(parent, stored.job.id));
              stored.job.error = message(error); stored.job.updatedAt = this.now();
              await this.write(doc); this.emit(parent, stored.job);
            }
          }
        });
        this.lastErrors.delete(parent);
      } catch (error) {
        const detail = message(error);
        if (this.lastErrors.get(parent) !== detail) { this.lastErrors.set(parent, detail); this.emit(parent, undefined, detail); }
      }
    }
  }
  private async dispatch(doc: Document, stored: StoredJob, active: Active, epoch: number): Promise<void> {
    const job = stored.job, origin = this.companionOrigin(stored);
    const signal = origin ? AbortSignal.any([active.controller.signal, origin.signal]) : active.controller.signal;
    let effectStarted = false;
    try {
      await this.current(job.parentId, job.childId, stored, epoch, signal);
      if (job.kind === "message") {
        effectStarted = true;
        const result = await this.options.sendChild(job.parentId, job.childId, job.text, signal, job.id,
          () => this.current(job.parentId, job.childId, stored, epoch, signal));
        if (result.childId !== job.childId || result.turnId !== job.id || typeof result.text !== "string") throw new Error("Native-agent message result belongs to another child or turn.");
        job.reply = clone(result); job.state = "complete";
      } else {
        if (!await this.options.parentReady(job.parentId) || await this.options.childStatus(job.childId) !== "idle") { job.state = "queued"; return; }
        const before = await this.family(job.parentId, job.childId, stored.seal);
        const reviewed = stored.reviewedRevisions;
        if (reviewed) this.requireReviewedRevisions(before, reviewed);
        const preview = await this.options.previewMerge(job.childId, job.parentId, () => this.current(job.parentId, job.childId, stored, epoch, signal), signal);
        await this.current(job.parentId, job.childId, stored, epoch, signal);
        this.checkPreview(job.parentId, job.childId, preview);
        if (reviewed && (preview.reviewToken !== job.preview?.reviewToken || preview.conflicts.length || preview.substrate.weightsAveraged !== false))
          throw new Error("The reviewed native merge plan changed. Review it again before applying.");
        const after = await this.family(job.parentId, job.childId, stored.seal);
        if (reviewed) this.requireReviewedRevisions(after, reviewed);
        if (!await this.options.parentReady(job.parentId) || await this.options.childStatus(job.childId) !== "idle" || before.parent.updatedAt !== after.parent.updatedAt || before.child.updatedAt !== after.child.updatedAt) {
          job.state = "queued";
          job.detail = "Waiting for both current brain revisions to be idle before a fresh merge preview.";
          if (!reviewed) delete job.preview;
          return;
        }
        job.preview = clone(preview); job.state = "applying"; job.updatedAt = this.now();
        await this.queue(job.parentId, () => this.write(doc)); this.emit(job.parentId, job);
        await this.current(job.parentId, job.childId, stored, epoch, signal);
        if (!await this.options.parentReady(job.parentId) || await this.options.childStatus(job.childId) !== "idle") {
          job.state = "queued"; if (!reviewed) delete job.preview; return;
        }
        effectStarted = true;
        // Existing service takes its normal two-brain writer and validates
        // the reviewed worker state/revisions. No conversion or raw edit.
        const merged = await this.options.merge(job.childId, job.parentId, preview.reviewToken, () => this.current(job.parentId, job.childId, stored, epoch, signal), signal);
        if (merged.id !== job.parentId || typeof merged.updatedAt !== "string") throw new Error("Native merge returned another target.");
        await this.family(job.parentId, job.childId, stored.seal);
        job.result = { brainId: merged.id, updatedAt: merged.updatedAt }; job.state = "applied";
      }
    } catch (error) {
      if (job.kind === "message" && error instanceof NativeAgentAdmissionPending && error.parentId === job.parentId &&
          error.childId === job.childId && error.requestId === job.id) {
        // This private marker proves no lease or native/effect dispatch ever
        // happened. Only that exact refusal may retry its same durable job.
        if (signal.aborted || this.closed || this.closing.has(job.parentId) || this.epoch(job.parentId) !== epoch) {
          job.state = "cancelled"; job.error = "The undispatched request was cancelled before shared admission.";
        } else {
          job.state = "queued"; job.detail = "Waiting for shared agent admission: " + message(error); delete job.error;
        }
      } else {
        job.error = message(error);
        job.state = effectStarted ? "interrupted" : signal.aborted ? "cancelled" : "failed";
      }
    } finally {
      job.updatedAt = this.now();
      try {
        await this.queue(job.parentId, () => this.write(doc));
        if (job.kind === "message" && job.state === "complete" && job.reply) this.replyAcks.add(job);
        this.emit(job.parentId, job);
      }
      finally {
        const key = this.key(job.parentId, job.id);
        if (this.active.get(key) === active) this.active.delete(key);
        if (job.state !== "queued") this.companionOrigins.delete(key);
      }
    }
  }
  async wait(parentId: string, jobId: string): Promise<NativeAgentJob> {
    const parent = id(parentId), selected = id(jobId), active = this.active.get(this.key(parent, selected));
    if (active) await active.done; return this.status(parent, selected);
  }
  async closeOwner(parentId: string): Promise<void> {
    const parent = id(parentId); this.closing.add(parent); this.epochs.set(parent, this.epoch(parent) + 1);
    try {
      const active = [...this.active.values()].filter(value => value.stored.job.parentId === parent);
      for (const value of active) if (value.stored.job.state !== "applying") value.controller.abort(new Error("Native-agent parent closed."));
      await Promise.all(active.map(value => value.done));
      await this.queue(parent, async () => {
        const doc = await this.load(parent); let changed = false;
        for (const value of doc.jobs) if (value.job.state === "queued") {
          value.job.state = "cancelled"; value.job.updatedAt = this.now(); changed = true;
          this.companionOrigins.delete(this.key(parent, value.job.id));
        }
        if (changed) await this.write(doc);
      });
    } finally { this.closing.delete(parent); }
  }
  async close(): Promise<void> {
    this.closed = true;
    const active = [...this.active.values()];
    for (const value of active) if (value.stored.job.state !== "applying") value.controller.abort(new Error("Native-agent coordinator closed."));
    try { await Promise.all(active.map(value => value.done)); }
    finally { this.companionOrigins.clear(); this.listeners.clear(); }
  }
}
