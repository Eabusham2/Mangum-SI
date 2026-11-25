import { createHash } from "node:crypto";
import { chmod, lstat, mkdir } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { MODEL_CATALOG_FORMAT, MODEL_CATALOG_IMPORT_FORMAT, MODEL_CATALOG_PAGE_SIZE, MODEL_CATALOG_REMOTE_ENDPOINTS,
  MODEL_CATALOG_TRANSFER_BYTES, modelCatalogId, modelCatalogLabel, modelCatalogScopeIdentity, normalizeModelCatalogScope,
  type ModelCatalogApi, type ModelCatalogEntry, type ModelCatalogExport, type ModelCatalogExportResult, type ModelCatalogImport,
  type ModelCatalogMutation, type ModelCatalogObservation, type ModelCatalogPage, type ModelCatalogPageQuery, type ModelCatalogRemove,
  type ModelCatalogSave, type ModelCatalogScope } from "../shared/modelCatalog";
import type { ApiTeacherModelDiscoveryResult } from "../shared/types";
import type { ExternalAdviceModelDiscoveryResult } from "../shared/externalAdvice";
import type { ExternalAdviceProvider } from "../shared/externalAdvice";
import { APP_MODEL_CONNECTIONS_ID } from "../shared/externalAdvice";
import { providerEndpointConfigurable } from "../shared/modelProviders";
import { requireDiskWrite } from "./diskSpace";
import { sqliteFilename } from "./sqliteFilename";

const MAX_SCOPE_BYTES = 12 * 1024 * 1024, MAX_CATALOG_BYTES = 48 * 1024 * 1024, MAX_SCOPES = 512, MAX_OBSERVATIONS = 3;
const hash = (value: string): string => createHash("sha256").update(value).digest("hex");
const object = (value: unknown): Record<string, unknown> => { if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("A typed model-catalog request is required."); return value as Record<string, unknown>; };
function fields(value: unknown, allowed: string[]): void { if (Object.keys(object(value)).some(key => !allowed.includes(key))) throw new Error("Model catalog does not accept unknown or credential-bearing fields."); }
function revision(value: unknown): number { if (!Number.isSafeInteger(value) || Number(value) < 0) throw new Error("A current model-catalog revision is required."); return Number(value); }
function timestamp(value: unknown): string { if (typeof value !== "string" || !Number.isFinite(Date.parse(value))) throw new Error("Model observation timestamp is invalid."); return new Date(value).toISOString(); }
interface ScopeRow { revision: number; body: string }
interface ModelRow { id: string; body: string }
export interface ModelCatalogServiceOptions {
  root: string;
  assertAdviceOwner(brainId: string): Promise<unknown>;
  /** Production defaults to the existing disk reserve. Inert storage fixtures may inject it. */
  admitWrite?(additionalBytes: number): Promise<unknown>;
}

/** Device-owned choices/observations. Nothing here contacts a provider or starts a model. */
export class ModelCatalogService implements ModelCatalogApi {
  private db?: DatabaseSync;
  private initializing?: Promise<void>;
  private closed = false;
  constructor(private readonly options: ModelCatalogServiceOptions) {
    if (!isAbsolute(options.root)) throw new Error("Model catalog requires a device-owned absolute directory.");
  }
  async initialize(): Promise<void> {
    if (this.closed) throw new Error("Model catalog is closed.");
    if (this.db) return;
    this.initializing ??= this.open();
    try { await this.initializing; } catch (error) { this.initializing = undefined; throw error; }
  }
  private async admit(bytes: number): Promise<void> {
    await (this.options.admitWrite?.(bytes) ?? requireDiskWrite(this.options.root, { operationWriteBytes: bytes }));
  }
  private async open(): Promise<void> {
    await mkdir(this.options.root, { recursive: true, mode: 0o700 });
    const directory = await lstat(this.options.root);
    if (!directory.isDirectory() || directory.isSymbolicLink()) throw new Error("Model catalog is not a private regular directory.");
    const path = join(this.options.root, "catalog.sqlite3");
    try { const info = await lstat(path); if (!info.isFile() || info.isSymbolicLink()) throw new Error("Model catalog database is not a regular file."); }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    await this.admit(1024 * 1024);
    if (this.closed) throw new Error("Model catalog is closed.");
    const db = new DatabaseSync(sqliteFilename(path));
    try {
      db.exec("PRAGMA page_size=4096; PRAGMA max_page_count=16384; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON;");
      db.exec(`CREATE TABLE IF NOT EXISTS model_catalog_meta(version INTEGER PRIMARY KEY CHECK(version=1)) STRICT;
        INSERT OR IGNORE INTO model_catalog_meta(version) VALUES(1);
        CREATE TABLE IF NOT EXISTS model_catalog_scopes(id TEXT PRIMARY KEY,body TEXT NOT NULL,revision INTEGER NOT NULL CHECK(revision>=1)) STRICT;
        CREATE TABLE IF NOT EXISTS model_catalog_models(scope_id TEXT NOT NULL,id TEXT NOT NULL,body TEXT NOT NULL,
          PRIMARY KEY(scope_id,id),FOREIGN KEY(scope_id) REFERENCES model_catalog_scopes(id) ON DELETE CASCADE) STRICT;`);
      await chmod(path, 0o600);
      if (this.closed) throw new Error("Model catalog is closed.");
      this.db = db;
    } catch (error) { db.close(); throw error; }
  }
  close(): void { this.closed = true; this.db?.close(); this.db = undefined; }
  private database(): DatabaseSync { if (!this.db || this.closed) throw new Error("Model catalog is unavailable or closed."); return this.db; }
  private async scope(value: ModelCatalogScope): Promise<{ scope: ModelCatalogScope; key: string }> {
    const scope = normalizeModelCatalogScope(value);
    await this.initialize();
    if (scope.owner === "advice") await this.options.assertAdviceOwner(scope.brainId);
    this.database();
    return { scope, key: hash(modelCatalogScopeIdentity(scope)) };
  }
  private current(key: string, scope: ModelCatalogScope): number {
    const row = this.database().prepare("SELECT body,revision FROM model_catalog_scopes WHERE id=?").get(key) as unknown as ScopeRow | undefined;
    if (row && row.body !== modelCatalogScopeIdentity(scope)) throw new Error("Model catalog owner identity failed validation.");
    return row?.revision ?? 0;
  }
  private transaction<T>(operation: () => T): T {
    const db = this.database(); db.exec("BEGIN IMMEDIATE");
    try { const result = operation(); db.exec("COMMIT"); return result; } catch (error) { db.exec("ROLLBACK"); throw error; }
  }
  private next(key: string, scope: ModelCatalogScope, expected: number): number {
    const db = this.database(), current = this.current(key, scope);
    if (current !== revision(expected)) throw new Error("Model catalog changed. Reload the saved catalog before applying this edit.");
    if (!current) {
      if (Number(db.prepare("SELECT COUNT(*) AS count FROM model_catalog_scopes").get()!.count) >= MAX_SCOPES) throw new Error("The device saved-catalog scope limit was reached; no catalog was partially written.");
      db.prepare("INSERT INTO model_catalog_scopes(id,body,revision) VALUES(?,?,1)").run(key, modelCatalogScopeIdentity(scope));
    } else db.prepare("UPDATE model_catalog_scopes SET revision=? WHERE id=?").run(current + 1, key);
    return current + 1;
  }
  private entry(key: string, id: string, provider: ExternalAdviceProvider): ModelCatalogEntry | undefined {
    const row = this.database().prepare("SELECT id,body FROM model_catalog_models WHERE scope_id=? AND id=?").get(key, id) as unknown as ModelRow | undefined;
    if (!row) return undefined;
    const entry = JSON.parse(row.body) as ModelCatalogEntry;
    if (entry.id !== id || modelCatalogId(entry.id, provider) !== id || !Number.isSafeInteger(entry.revision) || entry.revision < 1 ||
        !Array.isArray(entry.observations) || entry.observations.length > MAX_OBSERVATIONS) throw new Error("Saved model-catalog entry is invalid.");
    return entry;
  }
  private put(key: string, entry: ModelCatalogEntry): void {
    this.database().prepare("INSERT INTO model_catalog_models(scope_id,id,body) VALUES(?,?,?) ON CONFLICT(scope_id,id) DO UPDATE SET body=excluded.body").run(key, entry.id, JSON.stringify(entry));
  }
  private capacity(key: string): void {
    const db = this.database();
    if (Number(db.prepare("SELECT COALESCE(SUM(length(CAST(body AS BLOB))),0) AS bytes FROM model_catalog_models WHERE scope_id=?").get(key)!.bytes) > MAX_SCOPE_BYTES ||
        Number(db.prepare("SELECT COALESCE(SUM(length(CAST(body AS BLOB))),0) AS bytes FROM model_catalog_models").get()!.bytes) > MAX_CATALOG_BYTES) throw new Error("The saved model-catalog byte budget was reached; no partial changes were kept. The full live provider list remains separate.");
  }
  private mutation(scope: ModelCatalogScope, nextRevision: number, changed: number): ModelCatalogMutation {
    return { scope, revision: nextRevision, changed, source: "device-saved-catalog", currentAvailabilityVerified: false };
  }

  async page(value: ModelCatalogScope, query: ModelCatalogPageQuery = {}): Promise<ModelCatalogPage> {
    fields(query, ["after", "filter", "limit", "expectedRevision"]);
    const { scope, key } = await this.scope(value), current = this.current(key, scope);
    if (query.expectedRevision !== undefined && revision(query.expectedRevision) !== current) throw new Error("Model catalog changed. Reload its first page.");
    const limit = query.limit ?? MODEL_CATALOG_PAGE_SIZE;
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > MODEL_CATALOG_PAGE_SIZE || typeof (query.filter ?? "") !== "string" || (query.filter?.length ?? 0) > 200) throw new Error("Model catalog page/filter is invalid.");
    const filter = (query.filter ?? "").trim().toLocaleLowerCase();
    let after = "";
    if (query.after !== undefined) {
      if (typeof query.after !== "string" || query.after.length > 2048) throw new Error("Model catalog cursor is invalid.");
      let cursor: Record<string, unknown>; try { cursor = JSON.parse(Buffer.from(query.after, "base64url").toString("utf8")); } catch { throw new Error("Model catalog cursor is invalid."); }
      fields(cursor, ["key", "revision", "filter", "after"]);
      if (cursor.key !== key || cursor.revision !== current || cursor.filter !== filter) throw new Error("Model catalog page belongs to another owner, endpoint, filter or revision. Reload it.");
      after = modelCatalogId(cursor.after, scope.provider);
    }
    const like = `%${filter.replace(/[\\%_]/g, character => `\\${character}`)}%`, db = this.database();
    const total = Number(db.prepare("SELECT COUNT(*) AS count FROM model_catalog_models WHERE scope_id=? AND LOWER(id) LIKE ? ESCAPE '\\'").get(key, like)!.count);
    const rows = db.prepare("SELECT id,body FROM model_catalog_models WHERE scope_id=? AND id>? AND LOWER(id) LIKE ? ESCAPE '\\' ORDER BY id LIMIT ?").all(key, after, like, limit + 1) as unknown as ModelRow[];
    const entries = rows.slice(0, limit).map(row => this.entry(key, row.id, scope.provider)!);
    return { format: MODEL_CATALOG_FORMAT, version: 1, scope, revision: current, entries, total,
      ...(rows.length > limit && entries.length ? { nextAfter: Buffer.from(JSON.stringify({ key, revision: current, filter, after: entries.at(-1)!.id })).toString("base64url") } : {}),
      source: "device-saved-catalog", currentAvailabilityVerified: false, generationCompatibilityVerified: false };
  }
  async save(input: ModelCatalogSave): Promise<ModelCatalogMutation> {
    fields(input, ["scope", "expectedRevision", "id", "label", "previousId"]);
    const id = modelCatalogId(input.id, input.scope?.provider), label = modelCatalogLabel(input.label), previousId = input.previousId === undefined ? id : modelCatalogId(input.previousId, input.scope?.provider);
    const { scope, key } = await this.scope(input.scope); await this.admit(256 * 1024);
    if (scope.owner === "advice") await this.options.assertAdviceOwner(scope.brainId);
    return this.transaction(() => {
      const next = this.next(key, scope, input.expectedRevision), prior = this.entry(key, id, scope.provider), at = new Date().toISOString();
      if (previousId !== id) { if (!this.entry(key, previousId, scope.provider)) throw new Error("The model being edited no longer exists."); if (prior) throw new Error("That model ID is already saved; edit it directly rather than overwriting its observations."); this.database().prepare("DELETE FROM model_catalog_models WHERE scope_id=? AND id=?").run(key, previousId); }
      this.put(key, { id, ...(label ? { label } : {}), origin: "user", savedByUser: true, revision: (prior?.revision ?? 0) + 1,
        createdAt: prior?.createdAt ?? at, updatedAt: at, observations: prior?.observations ?? [], observationsTruncated: prior?.observationsTruncated ?? false });
      this.capacity(key); return this.mutation(scope, next, 1);
    });
  }
  async remove(input: ModelCatalogRemove): Promise<ModelCatalogMutation> {
    fields(input, ["scope", "expectedRevision", "id"]); const id = modelCatalogId(input.id, input.scope?.provider), { scope, key } = await this.scope(input.scope);
    await this.admit(256 * 1024); if (scope.owner === "advice") await this.options.assertAdviceOwner(scope.brainId);
    return this.transaction(() => { const next = this.next(key, scope, input.expectedRevision);
      const removed = this.database().prepare("DELETE FROM model_catalog_models WHERE scope_id=? AND id=?").run(key, id);
      if (!removed.changes) throw new Error("The saved model no longer exists. Reload its catalog.");
      return this.mutation(scope, next, Number(removed.changes)); });
  }
  async export(input: ModelCatalogExport): Promise<ModelCatalogExportResult> {
    fields(input, ["scope", "expectedRevision"]); const { scope, key } = await this.scope(input.scope), current = this.current(key, scope);
    if (revision(input.expectedRevision) !== current) throw new Error("Model catalog changed. Reload it before export.");
    const entries = (this.database().prepare("SELECT id FROM model_catalog_models WHERE scope_id=? ORDER BY id").all(key) as unknown as Array<{ id: string }>).map(row => this.entry(key, row.id, scope.provider)!);
    // Owner IDs, credential revisions, keys, grants and active requests are not export fields.
    const contents = JSON.stringify({ format: MODEL_CATALOG_IMPORT_FORMAT, version: 1, provider: scope.provider, ...(scope.endpoint ? { endpoint: scope.endpoint } : {}), exportedAt: new Date().toISOString(),
      currentAvailabilityVerified: false, generationCompatibilityVerified: false,
      entries: entries.map(({ id, label, observations, observationsTruncated }) => ({ id, ...(label ? { label } : {}), observations, observationsTruncated })) });
    if (Buffer.byteLength(contents) > MODEL_CATALOG_TRANSFER_BYTES) throw new Error("The catalog exceeds the bounded export size. Remove unwanted saved entries/observations before exporting.");
    return { scope, revision: current, contents, models: entries.length, credentialsIncluded: false };
  }
  async import(input: ModelCatalogImport): Promise<ModelCatalogMutation> {
    fields(input, ["scope", "expectedRevision", "contents", "mode"]);
    if (typeof input.contents !== "string" || Buffer.byteLength(input.contents) > MODEL_CATALOG_TRANSFER_BYTES || !["merge", "replace"].includes(input.mode)) throw new Error("Model catalog import is invalid or exceeds 16 MiB.");
    const { scope, key } = await this.scope(input.scope);
    let imported: Record<string, unknown>; try { imported = object(JSON.parse(input.contents)); } catch { throw new Error("Model catalog import must be a valid catalog JSON document."); }
    fields(imported, ["format", "version", "provider", "endpoint", "exportedAt", "currentAvailabilityVerified", "generationCompatibilityVerified", "entries"]);
    if (imported.format !== MODEL_CATALOG_IMPORT_FORMAT || imported.version !== 1 || imported.provider !== scope.provider || imported.endpoint !== scope.endpoint || imported.currentAvailabilityVerified !== false || imported.generationCompatibilityVerified !== false || !Array.isArray(imported.entries)) throw new Error("Imported catalog belongs to another provider/endpoint or claims live availability. Choose its exact destination and review the file.");
    timestamp(imported.exportedAt);
    const seen = new Set<string>(), at = new Date().toISOString();
    const entries = imported.entries.map(value => {
      fields(value, ["id", "label", "observations", "observationsTruncated"]); const row = object(value), id = modelCatalogId(row.id, scope.provider), label = modelCatalogLabel(row.label);
      if (seen.has(id) || !Array.isArray(row.observations) || row.observations.length > MAX_OBSERVATIONS || typeof row.observationsTruncated !== "boolean") throw new Error("Imported catalog has duplicate IDs or invalid bounded observation history."); seen.add(id);
      const observations = row.observations.map(value => this.observation(object(value), scope, true));
      return { id, ...(label ? { label } : {}), observations, observationsTruncated: row.observationsTruncated, origin: "imported" as const, savedByUser: true,
        revision: 1, createdAt: at, updatedAt: at };
    });
    await this.admit(Buffer.byteLength(input.contents) * 4 + 512 * 1024); if (scope.owner === "advice") await this.options.assertAdviceOwner(scope.brainId);
    return this.transaction(() => {
      const next = this.next(key, scope, input.expectedRevision);
      if (input.mode === "replace") this.database().prepare("DELETE FROM model_catalog_models WHERE scope_id=?").run(key);
      for (const entry of entries) { const prior = this.entry(key, entry.id, scope.provider); this.put(key, { ...entry, revision: (prior?.revision ?? 0) + 1,
        createdAt: prior?.createdAt ?? at, observations: [...(prior?.observations ?? []), ...entry.observations].slice(-MAX_OBSERVATIONS),
        observationsTruncated: entry.observationsTruncated || prior?.observationsTruncated === true || (prior?.observations.length ?? 0) + entry.observations.length > MAX_OBSERVATIONS }); }
      this.capacity(key); return this.mutation(scope, next, entries.length);
    });
  }
  private observation(value: Record<string, unknown>, scope: ModelCatalogScope, imported = false): ModelCatalogObservation {
    fields(value, ["kind", "discoveredAt", "recordedAt", "sourceEndpoint", "requestId", "generationCompatibilityVerified"]);
    const source = scope.provider === "ollama" ? `${new URL(scope.endpoint!).origin}/api/tags` : providerEndpointConfigurable(scope.provider) ? `${scope.endpoint}/models` : MODEL_CATALOG_REMOTE_ENDPOINTS[scope.provider];
    if (!source || value.sourceEndpoint !== source || !["provider-observed", "imported-observation"].includes(String(value.kind)) ||
        value.generationCompatibilityVerified !== false || typeof value.requestId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value.requestId) ||
        /(?:\bsk-[A-Za-z0-9_-]{12,}\b|\bAIza[A-Za-z0-9_-]{16,}\b|\bgsk_[A-Za-z0-9_-]{12,}\b|\bou-[A-Za-z0-9_-]{12,}\b)/.test(value.requestId)) throw new Error("Saved model observation has another source or invalid/credential-bearing provenance.");
    return { kind: imported ? "imported-observation" : "provider-observed", discoveredAt: timestamp(value.discoveredAt), recordedAt: imported ? new Date().toISOString() : timestamp(value.recordedAt),
      sourceEndpoint: source, requestId: value.requestId, generationCompatibilityVerified: false };
  }
  async observeTeacher(result: ApiTeacherModelDiscoveryResult, requireCurrent: () => Promise<void>): Promise<void> {
    const endpoint = result.provider === "ollama" ? `${new URL(result.sourceEndpoint).origin}/v1` : providerEndpointConfigurable(result.provider) && result.sourceEndpoint.endsWith("/models") ? result.sourceEndpoint.slice(0, -"/models".length) : undefined;
    return this.observe({ owner: "teacher", provider: result.provider, ...(endpoint ? { endpoint } : {}) }, result, requireCurrent);
  }
  async observeAdvice(result: ExternalAdviceModelDiscoveryResult, requireCurrent: () => Promise<void>): Promise<void> {
    return this.observe({ owner: "advice", brainId: result.brainId, channel: result.channel, provider: result.provider,
      ...(providerEndpointConfigurable(result.provider) ? { endpoint: result.endpoint } : {}) }, result, requireCurrent);
  }
  async observeConnections(result: ExternalAdviceModelDiscoveryResult, requireCurrent: () => Promise<void>): Promise<void> {
    if (result.brainId !== APP_MODEL_CONNECTIONS_ID) throw new Error("App-wide connection observations require the installation-owned discovery source.");
    return this.observe({ owner: "connections", channel: result.channel, provider: result.provider,
      ...(providerEndpointConfigurable(result.provider) ? { endpoint: result.endpoint } : {}) }, result, requireCurrent);
  }
  private async observe(value: ModelCatalogScope, result: ApiTeacherModelDiscoveryResult, requireCurrent: () => Promise<void>): Promise<void> {
    if (result.format !== "omni-api-teacher-model-discovery" || result.version !== 1 || result.complete !== true || result.generationCompatibilityVerified !== false ||
        !Array.isArray(result.models) || Buffer.byteLength(JSON.stringify(result.models)) > MODEL_CATALOG_TRANSFER_BYTES) throw new Error("Only complete byte-admitted provider observations may update the saved model catalog; the live list was not truncated.");
    const { scope, key } = await this.scope(value), observed = this.observation({ kind: "provider-observed", discoveredAt: result.discoveredAt,
      recordedAt: new Date().toISOString(), sourceEndpoint: result.sourceEndpoint, requestId: result.requestId, generationCompatibilityVerified: false }, scope);
    const models = new Map<string, string | undefined>();
    for (const row of result.models) { if (row.provider !== scope.provider) throw new Error("A provider catalog cannot retain another provider's model IDs."); models.set(modelCatalogId(row.id, scope.provider), modelCatalogLabel(row.displayName)); }
    await this.admit(models.size * 4096 + 512 * 1024);
    await requireCurrent(); // Last asynchronous origin/credential/cancellation fence before synchronous commit.
    this.transaction(() => {
      const next = this.next(key, scope, this.current(key, scope)); void next;
      for (const [id, label] of models) {
        const prior = this.entry(key, id, scope.provider), observations = prior?.observations ?? [], duplicate = observations.some(row => row.kind === "provider-observed" && row.requestId === observed.requestId && row.sourceEndpoint === observed.sourceEndpoint && row.discoveredAt === observed.discoveredAt);
        const combined = duplicate ? observations : [...observations, observed];
        const retainedLabel = prior?.savedByUser ? prior.label : prior?.label ?? label;
        this.put(key, { id, ...(retainedLabel ? { label: retainedLabel } : {}), origin: prior?.origin ?? "provider-observed", savedByUser: prior?.savedByUser ?? false,
          revision: (prior?.revision ?? 0) + 1, createdAt: prior?.createdAt ?? observed.recordedAt, updatedAt: observed.recordedAt,
          observations: combined.slice(-MAX_OBSERVATIONS), observationsTruncated: prior?.observationsTruncated === true || combined.length > MAX_OBSERVATIONS });
      }
      this.capacity(key);
    });
  }
}
