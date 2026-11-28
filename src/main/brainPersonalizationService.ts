import { constants } from "node:fs";
import { chmod, lstat, mkdir, open, rename, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { randomUUID } from "node:crypto";
import type { BrainRepository } from "./brainRepository";
import type { BrainService, RuntimeJobManager } from "./brainService";
import type { PersonalizedBuildMaterial, PersonalizedBuildMaterialService } from "./personalizedBuildMaterial";
import type { UserProfileResourceAdmission } from "./userProfileService";
import { profileRecord, profileRevision, type UserProfilePersonalizationResult, type UserProfilePersonalizationStatus } from "../shared/userProfile";

const ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
const HASH = /^[a-f0-9]{64}$/;
const CHUNK = 64 * 1024;
const missing = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT";
const invalid = () => new Error("The private personalization status is invalid or changed. No learning status was replaced.");
interface RecordState {
  learned?: { sha256: string; revision: number };
  lastSeen?: string;
  lastPrompted?: string;
  pending?: { material: PersonalizedBuildMaterial; jobId?: string };
}
interface State { format: "omni-brain-personalization"; version: 1; records: Record<string, RecordState> }
const queues = new Map<string, Promise<unknown>>();

export interface BrainPersonalizationServiceOptions {
  repository: Pick<BrainRepository, "get" | "markPersonalized">;
  materials: Pick<PersonalizedBuildMaterialService, "estimate" | "stage" | "claim" | "verifiedSource" | "attachJob"
    | "commitManifest" | "completeSelection" | "prepareRetry" | "abandonRetry" | "retire">;
  jobs: Pick<RuntimeJobManager, "startBuildResource" | "startIngestion" | "wait" | "list">;
  service: Pick<BrainService, "preflightStart"> & Partial<Pick<BrainService, "requireInstanceLoaded">>;
  statePath: string;
  resources?: UserProfileResourceAdmission;
}

/** Explicit private lessons use ordinary ingestion and its existing RCC/growth
 * guards. Persisted status contains only hashes, revisions and opaque IDs;
 * neither the status API nor Config receives user facts or private paths.
 */
export class BrainPersonalizationService {
  private readonly starting = new Map<string, Promise<UserProfilePersonalizationResult>>();
  private readonly running = new Map<string, { result: UserProfilePersonalizationResult; done: Promise<void> }>();
  constructor(private readonly options: BrainPersonalizationServiceOptions) {}
  private id(id: string): void { if (!ID.test(id)) throw new Error("Invalid brain identity for personalization."); }
  private async directory(create: boolean) {
    const path = dirname(this.options.statePath);
    if (create) await mkdir(path, { recursive: true, mode: 0o700 });
    const info = await lstat(path).catch(error => { if (missing(error)) return undefined; throw error; });
    if (info && (!info.isDirectory() || info.isSymbolicLink())) throw invalid();
    if (create && process.platform !== "win32") await chmod(path, 0o700);
    return Boolean(info);
  }
  private async load() {
    const empty: State = { format: "omni-brain-personalization", version: 1, records: Object.create(null) as Record<string, RecordState> };
    if (!await this.directory(false)) return { state: empty, before: undefined };
    const before = await lstat(this.options.statePath).catch(error => { if (missing(error)) return undefined; throw error; });
    if (!before) return { state: empty, before };
    if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1 || !Number.isSafeInteger(before.size)) throw invalid();
    await this.options.resources?.admitMemory?.(before.size * 28 + CHUNK, "read private personalization status");
    const file = await open(this.options.statePath, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
    try {
      const opened = await file.stat();
      if (opened.dev !== before.dev || opened.ino !== before.ino || opened.size !== before.size || opened.nlink !== 1 || !opened.isFile()) throw invalid();
      const buffer = Buffer.allocUnsafe(before.size); let offset = 0;
      while (offset < buffer.length) {
        const { bytesRead } = await file.read(buffer, offset, Math.min(CHUNK, buffer.length - offset), offset);
        if (!bytesRead) break; offset += bytesRead;
      }
      const after = await file.stat();
      if (offset !== before.size || after.size !== before.size || after.mtimeMs !== before.mtimeMs || after.ctimeMs !== before.ctimeMs) throw invalid();
      let parsed: unknown; try { parsed = JSON.parse(buffer.toString("utf8")); } catch { throw invalid(); }
      const row = profileRecord(parsed, ["format", "version", "records"], "Private personalization status");
      if (row.format !== empty.format || row.version !== 1 || !row.records || typeof row.records !== "object" || Array.isArray(row.records)) throw invalid();
      const records: Record<string, RecordState> = Object.create(null) as Record<string, RecordState>;
      for (const [id, value] of Object.entries(row.records)) {
        this.id(id);
        const record = profileRecord(value, ["learned", "lastSeen", "lastPrompted", "pending"], "Private personalization record");
        for (const key of ["lastSeen", "lastPrompted"]) if (record[key] !== undefined && (typeof record[key] !== "string" || !HASH.test(record[key] as string))) throw invalid();
        if (record.learned !== undefined) {
          const learned = profileRecord(record.learned, ["sha256", "revision"], "Learned personalization status");
          if (typeof learned.sha256 !== "string" || !HASH.test(learned.sha256)) throw invalid();
          profileRevision(learned.revision);
        }
        if (record.pending !== undefined) {
          const pending = profileRecord(record.pending, ["material", "jobId"], "Pending personalization status");
          const material = profileRecord(pending.material, ["selectionId", "bytes", "revision", "sha256"], "Pending personalization material");
          if (typeof material.selectionId !== "string" || !ID.test(material.selectionId) || typeof material.bytes !== "number" || !Number.isSafeInteger(material.bytes)
              || material.bytes < 1 || typeof material.sha256 !== "string" || !HASH.test(material.sha256)
              || pending.jobId !== undefined && (typeof pending.jobId !== "string" || !ID.test(pending.jobId))) throw invalid();
          profileRevision(material.revision);
        }
        records[id] = record as unknown as RecordState;
      }
      return { state: { ...empty, records }, before };
    } finally { await file.close(); }
  }
  private transaction<T>(work: (state: State) => Promise<{ value: T; changed: boolean }>): Promise<T> {
    const previous = queues.get(this.options.statePath) ?? Promise.resolve();
    const operation = previous.catch(() => undefined).then(async () => {
      const run = async () => {
        const { state, before } = await this.load(), outcome = await work(state);
        if (!outcome.changed) return outcome.value;
        const forecast = Object.keys(state.records).reduce((sum, id) => sum + id.length + 2048, 1024);
        await this.options.resources?.admitMemory?.(forecast * 4, "serialize private personalization status");
        const contents = JSON.stringify(state), bytes = Buffer.byteLength(contents, "utf8");
        await this.options.resources?.checkWrite?.(bytes);
        await this.directory(true);
        const path = join(dirname(this.options.statePath), `.personalization-${randomUUID()}.tmp`);
        try {
          const file = await open(path, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL, 0o600);
          try { await file.writeFile(contents, "utf8"); await file.sync(); } finally { await file.close(); }
          const current = await lstat(this.options.statePath).catch(error => { if (missing(error)) return undefined; throw error; });
          if (before ? !current || current.isSymbolicLink() || current.dev !== before.dev || current.ino !== before.ino
              || current.size !== before.size || current.mtimeMs !== before.mtimeMs || current.ctimeMs !== before.ctimeMs : Boolean(current)) throw invalid();
          await rename(path, this.options.statePath);
        } finally { await rm(path, { force: true }); }
        return outcome.value;
      };
      return this.options.resources?.run ? this.options.resources.run(run) : run();
    });
    queues.set(this.options.statePath, operation);
    void operation.finally(() => { if (queues.get(this.options.statePath) === operation) queues.delete(this.options.statePath); }).catch(() => undefined);
    return operation;
  }
  async check(brainId: string): Promise<UserProfilePersonalizationStatus> {
    this.id(brainId);
    if ((await this.options.repository.get(brainId)).config.personalized !== true)
      return { personalized: false, revision: 0, hasFacts: false, shouldPrompt: false };
    return this.transaction(async state => {
      const facts = await this.options.materials.estimate(true), record = state.records[brainId] ?? {};
      const hasFacts = facts.bytes > 0, contentChanged = record.lastSeen !== facts.sha256;
      const shouldPrompt = hasFacts && record.learned?.sha256 !== facts.sha256
        && (contentChanged || record.lastPrompted !== facts.sha256);
      record.lastSeen = facts.sha256;
      if (shouldPrompt) record.lastPrompted = facts.sha256;
      state.records[brainId] = record;
      return { value: { personalized: true, revision: facts.revision, hasFacts, shouldPrompt }, changed: contentChanged || shouldPrompt };
    });
  }
  async recordInitial(brainId: string, material: PersonalizedBuildMaterial): Promise<void> {
    this.id(brainId);
    const source = await this.options.materials.verifiedSource(material.selectionId, brainId);
    if (source.state !== "complete" || source.material.sha256 !== material.sha256 || source.material.revision !== material.revision
        || source.material.bytes !== material.bytes) throw invalid();
    await this.recordLearned(brainId, source.material);
  }
  private async recordLearned(brainId: string, material: PersonalizedBuildMaterial): Promise<void> {
    await this.transaction(async state => {
      const record = state.records[brainId] ?? {};
      record.learned = { sha256: material.sha256, revision: material.revision };
      record.lastSeen = record.lastPrompted = material.sha256;
      if (record.pending?.material.selectionId === material.selectionId) delete record.pending;
      state.records[brainId] = record;
      return { value: undefined, changed: true };
    });
  }
  start(brainId: string): Promise<UserProfilePersonalizationResult> {
    this.id(brainId);
    const running = this.running.get(brainId); if (running) return Promise.resolve({ ...running.result });
    const starting = this.starting.get(brainId); if (starting) return starting;
    const operation = this.startOne(brainId);
    this.starting.set(brainId, operation);
    void operation.finally(() => { if (this.starting.get(brainId) === operation) this.starting.delete(brainId); }).catch(() => undefined);
    return operation;
  }
  private async startOne(brainId: string): Promise<UserProfilePersonalizationResult> {
    const brain = await this.options.repository.get(brainId);
    // Connected Mini's packed regional learner accepts its actual native
    // Encode operation, not the ordinary private pretrain request format.
    const connectedMiniProfile = brain.config.nativeArchitecture?.formatVersion === 9;
    const policy = connectedMiniProfile ? "encode" : "pretrain";
    if (connectedMiniProfile) this.options.service.requireInstanceLoaded?.(brainId);
    const facts = await this.options.materials.estimate(true);
    if (!facts.bytes) return { state: "empty", revision: facts.revision };
    await this.options.service.preflightStart(brainId);
    let pending = await this.transaction(async state => ({ value: state.records[brainId]?.pending, changed: false }));
    if (pending) {
      const source = await this.options.materials.verifiedSource(pending.material.selectionId, brainId);
      if (source.material.sha256 !== pending.material.sha256 || source.material.revision !== pending.material.revision
          || source.material.bytes !== pending.material.bytes) throw invalid();
      const liveId = pending.jobId ?? source.runtimeJobId;
      const live = this.options.jobs.list(brainId).find(job => job.id === liveId);
      if (live && ["queued", "running", "cancelling"].includes(live.state)) return this.observe(brainId, source.material, live.id);
      if (pending.material.sha256 !== facts.sha256) {
        const previous = pending.material.selectionId;
        await this.options.materials.prepareRetry(previous, brainId);
        await this.transaction(async state => {
          const record = state.records[brainId];
          if (record?.pending?.material.selectionId === previous) delete record.pending;
          return { value: undefined, changed: true };
        });
        await this.options.materials.abandonRetry(previous, brainId);
        pending = undefined;
      }
    }
    if (!pending) {
      const material = await this.options.materials.stage(true);
      if (!material) return { state: "empty", revision: (await this.options.materials.estimate(true)).revision };
      await this.options.materials.claim(material.selectionId, brainId);
      pending = { material };
      await this.transaction(async state => {
        const record = state.records[brainId] ?? {}; record.pending = pending;
        record.lastSeen = record.lastPrompted = material.sha256; state.records[brainId] = record;
        return { value: undefined, changed: true };
      });
    } else await this.options.materials.prepareRetry(pending.material.selectionId, brainId);
    const material = pending.material, source = await this.options.materials.verifiedSource(material.selectionId, brainId);
    const job = source.manifestId ? this.options.jobs.startIngestion(
      { brainId, manifestId: source.manifestId, policy, epochs: 1, resume: true }, undefined, connectedMiniProfile)
      : this.options.jobs.startBuildResource({ brainId, selectionId: material.selectionId, policy, epochs: 1 }, source.paths,
        manifestId => this.options.materials.commitManifest(material.selectionId, manifestId),
        () => this.options.materials.completeSelection(material.selectionId), undefined, connectedMiniProfile);
    let ready!: () => void;
    const setup = new Promise<void>(resolve => { ready = resolve; });
    const result = this.observe(brainId, material, job.id, setup);
    try {
      await this.options.materials.attachJob(material.selectionId, job.id);
      await this.transaction(async state => {
        const current = state.records[brainId]?.pending;
        if (current?.material.selectionId === material.selectionId) current.jobId = job.id;
        return { value: undefined, changed: Boolean(current) };
      });
    } finally { ready(); }
    return result;
  }
  private observe(brainId: string, material: PersonalizedBuildMaterial, jobId: string, setup = Promise.resolve()): UserProfilePersonalizationResult {
    const result: UserProfilePersonalizationResult = { state: "started", revision: material.revision, jobId };
    const done = Promise.resolve().then(async () => {
      const finished = await this.options.jobs.wait(jobId, undefined, 0);
      await setup; // Fast jobs cannot retire their source before host setup finishes.
      if (finished.state !== "complete") { await this.options.materials.prepareRetry(material.selectionId, brainId); return; }
      await this.options.materials.completeSelection(material.selectionId);
      const source = await this.options.materials.verifiedSource(material.selectionId, brainId);
      if (source.state !== "complete" || source.material.sha256 !== material.sha256 || source.material.bytes !== material.bytes
          || source.material.revision !== material.revision) throw invalid();
      await this.options.repository.markPersonalized(brainId);
      await this.recordLearned(brainId, source.material);
      await this.options.materials.retire(material.selectionId);
    }).catch(() => undefined).finally(() => { if (this.running.get(brainId)?.done === done) this.running.delete(brainId); });
    this.running.set(brainId, { result, done });
    return result;
  }
}
