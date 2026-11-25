import { createHash } from "node:crypto";
import { lstatSync } from "node:fs";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { PluginBackendApi, PluginBackendConfigureRequest, PluginBackendDescriptor, PluginBackendEnvelope, PluginBackendModuleDefinition, PluginBackendSelection, PluginBackendSnapshot } from "../shared/pluginBackend";
import type { OmniPluginPackage, PluginCatalogEntry, PluginInstanceAccess } from "../shared/plugins";
import { canonicalPluginPackage } from "./pluginCatalog";
import { backendModuleSourceSha256, normalizeBackendSelections } from "./pluginBackendValidation";
import { PluginRuntimeStore } from "./pluginRuntimeStore";
import { RUNTIME_SHA, runtimeId, runtimeJson, runtimeKeys, runtimeObject } from "./pluginRuntimeValidation";
import { sqliteFilename } from "./sqliteFilename";

/** Never ship native executable source to inspection, metadata, or control RPCs. */
export const TRUSTED_BACKEND_NEURAL_METHODS = [
  "create", "load", "reload", "unload", "suspend_instance", "resume_chat", "resume_inherited_chat",
  "restore_snapshot", "update_config", "merge_overlay", "side_chat_turn", "side_chat_seal", "full_merge_assemble", "full_merge_activate_ingestion",
  "sparse_substrate_apply", "fresh_attention", "feedback", "idle_cycle", "chat", "mcp_sample", "admit_app_observation",
  "consolidate_chat_learning", "learn_tool_route_outcome", "learn_capability_pack", "rebind_learning_source", "learn_action_result",
  "train", "ingest", "teach_fact", "generate_modality", "generate_neural_speech", "start_observation", "observe_packet",
  "stop_observation", "cancel_observation", "resolve_observation_control", "evolution.propose", "evolution_propose",
  "evolution.evaluate", "evolution_evaluate", "evolution.promote", "evolution_promote", "evolution.rollback", "evolution_rollback",
  "checkpoint", "snapshot"
] as const;
const METHODS = new Set<string>(TRUSTED_BACKEND_NEURAL_METHODS);
// This cannot collide with an author-selected runtime module's lowercase local ID.
export const BACKEND_CONFIGURATION_NAMESPACE = "Omni.TrustedBackend";
export const BACKEND_CONFIGURATION_KEY = "configuration";
const MAX_CONFIG_BYTES = 8 * 1024 * 1024;
const MAX_ENVELOPE_BYTES = 12 * 1024 * 1024;

export interface PluginBackendServiceOptions {
  plugins: {
    list(): Promise<PluginCatalogEntry[]>;
    package(pluginId: string, contentSha256?: string): Promise<OmniPluginPackage>;
    instance(brainId: string, pluginId: string): Promise<PluginInstanceAccess | null>;
  };
  /** Legacy option retained for callers. Plugin enablement needs no separate approval store. */
  installationRoot: string;
  brainRoot(brainId: string): string | Promise<string>;
  assertConfigurable?(brainId: string): void | Promise<void>;
  checkDisk?(brainId: string, bytes: number): Promise<void>;
  checkTransfer?(brainId: string, bytes: number, signal?: AbortSignal): Promise<void>;
}
interface BackendState { revision: number; selections: PluginBackendSelection[]; conflicted?: boolean; legacyDisabled?: boolean; }
interface Authority { entry: PluginCatalogEntry; access: PluginInstanceAccess | null; package: OmniPluginPackage; }
const revision = (value: unknown): number => {
  if (!Number.isSafeInteger(value) || (value as number) < 0 || (value as number) >= Number.MAX_SAFE_INTEGER)
    throw new Error("Invalid backend configuration revision.");
  return value as number;
};
const hash = (value: unknown): string => {
  if (typeof value !== "string" || !RUNTIME_SHA.test(value)) throw new Error("Invalid immutable backend package checksum.");
  return value;
};
const digest = (value: string): string => createHash("sha256").update(value, "utf8").digest("hex");

/** Read-only compatibility check for old effective Off choices. Never creates,
 * repairs, or updates an approval database; all newly saved settings ignore it. */
function legacyNativeSelection(root: string, brainId: string, pluginId: string, contentSha256: string): "absent" | "enabled" | "disabled" {
  let db: DatabaseSync | undefined;
  try {
    const path = join(root, "native-backend-approvals.sqlite3");
    let file;
    try { file = lstatSync(path); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return "absent"; throw error; }
    const directory = lstatSync(root);
    if (!directory.isDirectory() || directory.isSymbolicLink() || !file.isFile() || file.isSymbolicLink() || file.nlink !== 1 || file.size > 16 * 1024 * 1024)
      return "disabled";
    db = new DatabaseSync(sqliteFilename(path), { readOnly: true, allowExtension: false });
    db.exec("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; PRAGMA busy_timeout=100; PRAGMA cache_size=-256;");
    const normalize = (sql: unknown): string => String(sql).replace(/[\s;]/g, "").toLowerCase();
    const allowed = new Set([
      "CREATE TABLE approvals(brain_id TEXT NOT NULL,plugin_id TEXT NOT NULL,plugin_hash TEXT NOT NULL,PRIMARY KEY(brain_id,plugin_id,plugin_hash))",
      "CREATE TABLE manual_packages(plugin_id TEXT NOT NULL,plugin_hash TEXT NOT NULL,PRIMARY KEY(plugin_id,plugin_hash))",
      "CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)"
    ].map(normalize));
    let tables = 0;
    for (const row of db.prepare("SELECT type,name,sql FROM sqlite_master").iterate()) {
      if (row.type === "index" && row.sql === null && String(row.name).startsWith("sqlite_autoindex_")) continue;
      if (row.type !== "table" || !allowed.has(normalize(row.sql))) return "disabled";
      tables++;
    }
    if (tables < 2 || tables > 3 || db.prepare("SELECT value FROM meta WHERE key='format'").get()?.value !== "omni-device-native-backend-approvals-1" ||
        Number(db.prepare("SELECT COUNT(*) AS n FROM meta").get()?.n) !== 1) return "disabled";
    return db.prepare("SELECT 1 FROM approvals WHERE brain_id=? AND plugin_id=? AND plugin_hash=?").get(brainId, pluginId, contentSha256)
      ? "enabled" : "disabled";
  } catch { return "disabled"; }
  finally { db?.close(); }
}

/**
 * Explicit native Python enablement is separate from isolated UI modules/tools.
 * No module is imported or executed in main. The trusted worker will run it
 * with real process authority only at an admitted neural request boundary.
 */
export class PluginBackendService implements PluginBackendApi {
  private disposed = false;
  private readonly queues = new Map<string, Promise<unknown>>();
  constructor(private readonly options: PluginBackendServiceOptions) {}

  initialize(): Promise<void> {
    if (this.disposed) return Promise.reject(new Error("Backend add-on settings are closed."));
    return Promise.resolve();
  }
  /** Legacy main-only import/editor callback: verify exact installed source, without granting or executing anything. */
  async recordManualPackage(pluginId: string, contentSha256: string): Promise<void> {
    runtimeId(pluginId); hash(contentSha256);
    const entry = (await this.options.plugins.list()).find(item => item.pluginId === pluginId);
    // A new manually added version may remain inactive until the user chooses
    // it. Registry membership, not active-version status, proves installation.
    if (!entry || entry.activeContentSha256 !== contentSha256 && !entry.versions.some(item => item.contentSha256 === contentSha256))
      throw new Error("Manual backend provenance requires an exact installed add-on version.");
    const installed = canonicalPluginPackage(await this.options.plugins.package(pluginId, contentSha256));
    if (installed.sha256 !== contentSha256 || installed.package.manifest.id !== pluginId)
      throw new Error("Manual backend provenance does not match the installed immutable source.");
    await this.initialize();
    // Importing deliberately does not change the module or per-brain enablement.
  }
  private async authority(brainId: string, pluginId: string, contentSha256: string): Promise<Authority> {
    runtimeId(brainId); runtimeId(pluginId); hash(contentSha256);
    const entry = (await this.options.plugins.list()).find(item => item.pluginId === pluginId);
    if (!entry || entry.activeContentSha256 !== contentSha256) throw new Error("Backend add-on version changed; reload the active package settings.");
    const packageValue = canonicalPluginPackage(await this.options.plugins.package(pluginId, contentSha256));
    if (packageValue.sha256 !== contentSha256 || packageValue.package.manifest.id !== pluginId)
      throw new Error("Native backend source does not match the installed immutable package.");
    const access = await this.options.plugins.instance(brainId, pluginId);
    if (access && (access.brainId !== brainId || access.pluginId !== pluginId)) throw new Error("Backend instance access belongs to another owner.");
    return { entry, access, package: packageValue.package };
  }
  private modules(authority: Authority): PluginBackendModuleDefinition[] { return authority.package.manifest.backendModules ?? []; }
  private async openStore(brainId: string, create = false, signal?: AbortSignal): Promise<PluginRuntimeStore | undefined> {
    signal?.throwIfAborted();
    return PluginRuntimeStore.open(await this.options.brainRoot(brainId), brainId, { create, readOnly: !create, signal,
      checkDisk: bytes => this.options.checkDisk?.(brainId, bytes) ?? Promise.resolve() });
  }
  private readState(brainId: string, pluginId: string, store: PluginRuntimeStore | undefined, contentSha256: string, modules: PluginBackendModuleDefinition[], reviewConflict = false): BackendState {
    const conflicted = Boolean(store?.db.prepare("SELECT 1 FROM state_conflicts WHERE plugin_hash=? AND module_id=? AND key=?")
      .get(contentSha256, BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY));
    if (conflicted) {
      if (!reviewConflict) throw new Error("Inherited backend settings conflict. Review and explicitly save new settings before native execution.");
      return { revision: 0, selections: modules.map(module => ({ moduleId: module.id, enabled: false, values: structuredClone(module.defaults) })), conflicted: true };
    }
    const current = store?.value(contentSha256, BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY, MAX_CONFIG_BYTES);
    if (!current || current.revision === 0) return { revision: 0, selections: modules.map(module => ({ moduleId: module.id, enabled: false, values: structuredClone(module.defaults) })) };
    const row = runtimeObject(current.value); runtimeKeys(row, ["format", "version", "selections"]);
    if (row.format !== "omni-trusted-backend-settings" || row.version !== 1 && row.version !== 2) throw new Error("Unsupported saved native backend settings.");
    const selections = normalizeBackendSelections(modules, row.selections);
    if (row.version === 1 && selections.some(selection => selection.enabled) &&
        legacyNativeSelection(this.options.installationRoot, brainId, pluginId, contentSha256) === "disabled")
      return { revision: revision(current.revision), selections: selections.map(selection => ({ ...selection, enabled: false })), legacyDisabled: true };
    return { revision: revision(current.revision), selections };
  }
  private snapshot(brainId: string, pluginId: string, contentSha256: string, authority: Authority, state: BackendState): PluginBackendSnapshot {
    const enabled = authority.entry.enabled &&
      authority.access?.enabled === true && authority.access.contentSha256 === contentSha256;
    const anyEnabled = state.selections.some(item => item.enabled);
    return { brainId, pluginId, contentSha256, revision: state.revision, selections: state.selections,
      nativeCodeApproved: anyEnabled, nativeCodeApprovalRequired: false,
      effective: !state.conflicted && enabled && anyEnabled,
      ...(state.conflicted ? { detail: "Inherited backend settings conflict; no parent was chosen. Saving explicitly replaces the current settings with your choices. Original parent history remains retained." }
        : state.legacyDisabled ? { detail: "Previously inactive native modules remain off. Enable the modules you want and save settings to use them." }
        : !enabled ? { detail: "Enable this exact add-on globally and for this brain to use its backend modules." } : {}) };
  }
  async inspect(brainId: string, pluginId: string, contentSha256: string): Promise<PluginBackendSnapshot> {
    await this.initialize();
    const authority = await this.authority(brainId, pluginId, contentSha256), store = await this.openStore(brainId);
    try { return this.snapshot(brainId, pluginId, contentSha256, authority, this.readState(brainId, pluginId, store, contentSha256, this.modules(authority), true)); }
    finally { store?.close(); }
  }
  private serial<T>(brainId: string, operation: () => Promise<T>): Promise<T> {
    const predecessor = this.queues.get(brainId) ?? Promise.resolve(), result = predecessor.catch(() => undefined).then(operation);
    const tail = result.catch(() => undefined); this.queues.set(brainId, tail);
    void tail.finally(() => { if (this.queues.get(brainId) === tail) this.queues.delete(brainId); });
    return result;
  }
  configure(value: PluginBackendConfigureRequest): Promise<PluginBackendSnapshot> {
    const row = runtimeObject(value); runtimeKeys(row, ["brainId", "pluginId", "contentSha256", "expectedRevision", "selections", "approveNativeCode"]);
    const brainId = runtimeId(row.brainId), pluginId = runtimeId(row.pluginId), contentSha256 = hash(row.contentSha256), expected = revision(row.expectedRevision);
    if (row.approveNativeCode !== undefined && typeof row.approveNativeCode !== "boolean") throw new Error("Legacy native-code approval must be a boolean.");
    // Snapshot caller-owned values before any await/queue; mutation cannot switch exact code/settings.
    const selections = JSON.parse(runtimeJson(row.selections)) as unknown;
    return this.serial(brainId, async () => {
      await this.initialize(); await this.options.assertConfigurable?.(brainId);
      const authority = await this.authority(brainId, pluginId, contentSha256), modules = this.modules(authority);
      if (!modules.length) throw new Error("This package declares no native backend modules.");
      const normalized = normalizeBackendSelections(modules, selections), store = await this.openStore(brainId, true);
      if (!store) throw new Error("Backend configuration custody is unavailable.");
      try {
        const before = this.readState(brainId, pluginId, store, contentSha256, modules, true);
        if (before.revision !== expected) throw new Error("Backend settings changed; reload before saving.");
        await this.requireUnchangedAuthority(brainId, pluginId, contentSha256, authority);
        await this.options.assertConfigurable?.(brainId);
        const saved = { format: "omni-trusted-backend-settings", version: 2, selections: normalized };
        if (Buffer.byteLength(runtimeJson(saved)) > MAX_CONFIG_BYTES) throw new Error("Backend configuration exceeds its retained transfer allowance.");
        let next: number;
        if (before.conflicted) {
          const source = { format: "omni-human-authored-backend-settings", version: 1, brainId, pluginId, contentSha256,
            expectedRevision: expected, selections: normalized }, sourceSha256 = digest(runtimeJson(source));
          // This is a new human-authored configuration, not an invented parent
          // archive selection. The proposed source remains auditable even if
          // its later CAS fails; prior events/parent archives are untouched.
          await store.record("human-authored-backend-settings", { source, sourceSha256, status: "proposed" });
          await store.selectValue(contentSha256, BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY, saved, expected, sourceSha256);
          next = expected + 1;
        } else next = await store.put(contentSha256, BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY, saved, expected);
        return this.snapshot(brainId, pluginId, contentSha256, authority, { revision: next, selections: normalized });
      } finally { store.close(); }
    });
  }
  revoke(brainId: string, pluginId: string, contentSha256: string, expectedRevision: number): Promise<PluginBackendSnapshot> {
    runtimeId(brainId); runtimeId(pluginId); hash(contentSha256); revision(expectedRevision);
    return this.serial(brainId, async () => {
      await this.initialize(); await this.options.assertConfigurable?.(brainId);
      const authority = await this.authority(brainId, pluginId, contentSha256), store = await this.openStore(brainId, true);
      if (!store) throw new Error("Backend configuration custody is unavailable.");
      try {
        const state = this.readState(brainId, pluginId, store, contentSha256, this.modules(authority), true);
        if (state.revision !== expectedRevision) throw new Error("Backend settings changed; reload before disabling.");
        await this.requireUnchangedAuthority(brainId, pluginId, contentSha256, authority); await this.options.assertConfigurable?.(brainId);
        // With conflicting parents, disabling native modules does not choose
        // either parent's values or silently replace them with defaults.
        if (state.conflicted) return this.snapshot(brainId, pluginId, contentSha256, authority, state);
        const selections = state.selections.map(selection => ({ ...selection, enabled: false }));
        const next = await store.put(contentSha256, BACKEND_CONFIGURATION_NAMESPACE, BACKEND_CONFIGURATION_KEY,
          { format: "omni-trusted-backend-settings", version: 2, selections }, expectedRevision);
        return this.snapshot(brainId, pluginId, contentSha256, authority, { ...state, selections, revision: next });
      } finally { store.close(); }
    });
  }
  private async requireUnchangedAuthority(brainId: string, pluginId: string, contentSha256: string, before: Authority): Promise<void> {
    const entry = (await this.options.plugins.list()).find(item => item.pluginId === pluginId), access = await this.options.plugins.instance(brainId, pluginId);
    if (!entry || entry.activeContentSha256 !== contentSha256 || entry.revision !== before.entry.revision || entry.enabled !== before.entry.enabled ||
        access?.revision !== before.access?.revision || access?.enabled !== before.access?.enabled || access?.contentSha256 !== before.access?.contentSha256)
      throw new Error("Backend add-on authority changed; reload this version's settings for the current brain.");
  }
  /** Called by the supervisor only after its actual serial request turn is admitted. */
  async requestParameters(method: string, params: Record<string, unknown>, signal?: AbortSignal): Promise<Record<string, unknown>> {
    if (Object.prototype.hasOwnProperty.call(params, "trustedBackendExtensions")) throw new Error("Native backend source can only be attached by the trusted main host.");
    signal?.throwIfAborted();
    if (!METHODS.has(method) || params.brainId === undefined) return params;
    const brainId = runtimeId(params.brainId); await this.initialize(); signal?.throwIfAborted();
    const entries = (await this.options.plugins.list()).filter(entry => entry.enabled), descriptors: PluginBackendDescriptor[] = [];
    const checked: Array<{ authority: Authority; revision: number; legacyDisabled?: boolean }> = [];
    for (const entry of entries.sort((left, right) => left.pluginId.localeCompare(right.pluginId, "en"))) {
      signal?.throwIfAborted();
      const authority = await this.authority(brainId, entry.pluginId, entry.activeContentSha256);
      if (!authority.entry.enabled || !authority.access?.enabled || authority.access.contentSha256 !== entry.activeContentSha256) continue;
      const modules = this.modules(authority), store = await this.openStore(brainId, false, signal);
      let state: BackendState;
      try { state = this.readState(brainId, entry.pluginId, store, entry.activeContentSha256, modules); } finally { store?.close(); }
      for (const selection of state.selections.filter(item => item.enabled)) {
        const module = modules.find(item => item.id === selection.moduleId)!;
        descriptors.push({ pluginId: entry.pluginId, contentSha256: entry.activeContentSha256, moduleId: module.id,
          sourceSha256: backendModuleSourceSha256(module.source), language: "python", source: module.source, settings: selection.values,
          catalogRevision: authority.entry.revision, instanceRevision: authority.access.revision, configurationRevision: state.revision });
      }
      checked.push({ authority, revision: state.revision, legacyDisabled: state.legacyDisabled });
    }
    if (!descriptors.length) return params;
    const body = { format: "omni-trusted-backend-extensions" as const, version: 1 as const, brainId, descriptors }, canonicalJson = runtimeJson(body);
    if (Buffer.byteLength(canonicalJson) > MAX_ENVELOPE_BYTES) throw new Error("Enabled backend modules exceed the native protocol transfer allowance; disable or reduce modules before continuing.");
    await this.options.checkTransfer?.(brainId, Buffer.byteLength(canonicalJson) * 2, signal);
    // Catalog, brain selection, and portable module configuration
    // are re-read after source/configuration I/O and any resource admission.
    for (const item of checked) {
      const { pluginId, activeContentSha256 } = item.authority.entry;
      await this.requireUnchangedAuthority(brainId, pluginId, activeContentSha256, item.authority);
      const store = await this.openStore(brainId, false, signal);
      try {
        const state = this.readState(brainId, pluginId, store, activeContentSha256, this.modules(item.authority));
        if (state.revision !== item.revision || state.legacyDisabled !== item.legacyDisabled)
          throw new Error("Native backend configuration changed before dispatch.");
      } finally { store?.close(); }
    }
    signal?.throwIfAborted();
    const envelope: PluginBackendEnvelope = { ...body, canonicalJson, sha256: digest(canonicalJson) };
    return { ...params, trustedBackendExtensions: envelope };
  }
  async dispose(): Promise<void> {
    this.disposed = true;
    await Promise.allSettled([...this.queues.values()]);
  }
  close(): Promise<void> { return this.dispose(); }
}
