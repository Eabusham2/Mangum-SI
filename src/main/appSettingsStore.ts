import { createHash, randomUUID } from "node:crypto";
import { lstat, mkdir, open, readFile, rename, rm } from "node:fs/promises";
import { dirname } from "node:path";
import { defaultAppearanceForPlatform } from "../renderer/src/appearance";
import { DEFAULT_APPEARANCE_WORKSPACE } from "../renderer/src/appearanceWorkspace";
import { appSettingsRecord, applyAppSettingsPatch, checkedAppPluginTheme, checkedAppSettingsSeed, checkedAppSettingsSnapshot, checkedAppSettingsUpdate,
  DEFAULT_ACCELERATION_ENABLED, sameAppSettings, type AppSettingsSeed, type AppSettingsSnapshot, type AppSettingsUpdateRequest } from "../shared/appSettings";

interface StoredSettings {
  format: "omni-app-interface-settings"; version: 1; snapshot: AppSettingsSnapshot;
  lastWrite?: { requestId: string; sha256: string; revision: number };
}
export interface AppSettingsStoreOptions {
  platform?: string;
  admit?(bytes: number, purpose: string): Promise<void>;
  onError?(error: Error): void;
}
const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
  ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value;
/** One Main owner serializes all windows and model calls. Revisions remain
 * outside any brain so a neural or stale renderer write cannot win implicitly. */
export class AppSettingsStore {
  private queue: Promise<unknown> = Promise.resolve();
  private readonly listeners = new Set<(snapshot: AppSettingsSnapshot) => void | Promise<void>>();
  private cachedAccelerationEnabled?: boolean;
  constructor(readonly path: string, private readonly options: AppSettingsStoreOptions = {}) {}
  onChanged(listener: (snapshot: AppSettingsSnapshot) => void | Promise<void>): () => void {
    this.listeners.add(listener); return () => { this.listeners.delete(listener); };
  }
  private serialize<T>(operation: () => Promise<T>): Promise<T> {
    const result = this.queue.then(operation, operation); this.queue = result.catch(() => undefined); return result;
  }
  private defaults(): AppSettingsSnapshot {
    return { revision: 0, initialized: false, appearance: defaultAppearanceForPlatform(this.options.platform ?? process.platform),
      workspace: { ...DEFAULT_APPEARANCE_WORKSPACE, profiles: [] } };
  }
  private async read(): Promise<StoredSettings> {
    let info;
    try { info = await lstat(this.path); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      this.cachedAccelerationEnabled ??= DEFAULT_ACCELERATION_ENABLED;
      return { format: "omni-app-interface-settings", version: 1, snapshot: this.defaults() };
    }
    if (!info.isFile() || info.isSymbolicLink()) throw new Error("Interface settings require an owned regular file.");
    await this.options.admit?.(info.size * 8 + 65536, "read interface settings");
    const row = appSettingsRecord(JSON.parse(await readFile(this.path, "utf8")), ["format", "version", "snapshot", "lastWrite"], "Saved interface settings");
    if (row.format !== "omni-app-interface-settings" || row.version !== 1) throw new Error("Unsupported interface settings format.");
    const snapshot = checkedAppSettingsSnapshot(row.snapshot);
    if (!snapshot.initialized) throw new Error("Saved interface settings have no initialization receipt.");
    let lastWrite: StoredSettings["lastWrite"];
    if (row.lastWrite !== undefined) {
      const last = appSettingsRecord(row.lastWrite, ["requestId", "sha256", "revision"], "Saved interface write receipt");
      if (typeof last.requestId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(last.requestId) ||
          typeof last.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(last.sha256) || last.revision !== snapshot.revision)
        throw new Error("Invalid interface write receipt.");
      lastWrite = { requestId: last.requestId, sha256: last.sha256, revision: snapshot.revision };
    }
    this.cachedAccelerationEnabled ??= snapshot.accelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED;
    return { format: "omni-app-interface-settings", version: 1, snapshot, ...(lastWrite ? { lastWrite } : {}) };
  }
  private changed(snapshot: AppSettingsSnapshot): void {
    for (const listener of this.listeners) {
      try { void Promise.resolve(listener(structuredClone(snapshot))).catch(error => this.options.onError?.(error instanceof Error ? error : new Error(String(error)))); }
      catch (error) { this.options.onError?.(error instanceof Error ? error : new Error(String(error))); }
    }
  }
  private async commit(next: StoredSettings, before: AppSettingsSnapshot, assertCurrent?: () => void | Promise<void>): Promise<AppSettingsSnapshot> {
    const contents = JSON.stringify(next), bytes = Buffer.byteLength(contents);
    await this.options.admit?.(bytes * 8 + 65536, "write interface settings");
    await assertCurrent?.();
    await mkdir(dirname(this.path), { recursive: true, mode: 0o700 });
    const directory = await lstat(dirname(this.path));
    if (!directory.isDirectory() || directory.isSymbolicLink()) throw new Error("Interface settings directory is not owned.");
    const temporary = `${this.path}.${randomUUID()}.tmp`;
    try {
      const file = await open(temporary, "wx", 0o600);
      try { await file.writeFile(contents, "utf8"); await file.sync(); } finally { await file.close(); }
      const latest = (await this.read()).snapshot;
      if (latest.revision !== before.revision || latest.initialized !== before.initialized || !sameAppSettings(latest, before))
        throw new Error("Interface settings changed; reload current choices before saving.");
      await assertCurrent?.();
      await rename(temporary, this.path);
    } finally { await rm(temporary, { force: true }).catch(() => undefined); }
    this.cachedAccelerationEnabled = next.snapshot.accelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED;
    this.changed(next.snapshot);
    return structuredClone(next.snapshot);
  }
  get(): Promise<AppSettingsSnapshot> { return this.serialize(async () => structuredClone((await this.read()).snapshot)); }
  /** Runtime reads share the write order, but do not re-admit and read the
   * settings file per turn after Main has loaded its committed preference. */
  accelerationEnabled(): Promise<boolean> {
    return this.serialize(async () => {
      if (this.cachedAccelerationEnabled === undefined) await this.read();
      return this.cachedAccelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED;
    });
  }
  initializeLegacy(seed: AppSettingsSeed, assertCurrent?: () => void | Promise<void>): Promise<AppSettingsSnapshot> {
    return this.serialize(async () => {
      const current = await this.read();
      if (current.snapshot.initialized) {
        // Older interface records had no theme field. Import that one missing
        // preference once, never replace current appearance/workspace or an
        // explicit pointer/null chosen by Main.
        if (current.snapshot.pluginTheme !== undefined || seed.pluginTheme === undefined) return structuredClone(current.snapshot);
        const snapshot = { ...current.snapshot, revision: current.snapshot.revision + 1, pluginTheme: checkedAppPluginTheme(seed.pluginTheme) };
        return this.commit({ format: "omni-app-interface-settings", version: 1, snapshot }, current.snapshot, assertCurrent);
      }
      const checked = checkedAppSettingsSeed(seed);
      // Acceleration has no renderer-local legacy value. Only an explicit,
      // revision-bound settings update can choose a different runtime policy.
      const snapshot: AppSettingsSnapshot = { ...checked, accelerationEnabled: DEFAULT_ACCELERATION_ENABLED, initialized: true, revision: 1 };
      return this.commit({ format: "omni-app-interface-settings", version: 1, snapshot }, current.snapshot, assertCurrent);
    });
  }
  update(value: AppSettingsUpdateRequest, assertCurrent?: () => void | Promise<void>): Promise<AppSettingsSnapshot> {
    const request = checkedAppSettingsUpdate(value);
    const sha256 = createHash("sha256").update(JSON.stringify(canonical(request))).digest("hex");
    return this.serialize(async () => {
      const current = await this.read(); await assertCurrent?.();
      if (current.lastWrite?.requestId === request.requestId) {
        if (current.lastWrite.sha256 !== sha256) throw new Error("An interface request identity was reused with different settings.");
        return structuredClone(current.snapshot);
      }
      if (current.snapshot.revision !== request.expectedRevision) throw new Error("Interface settings changed; reload current choices before saving.");
      const seed = applyAppSettingsPatch(current.snapshot, request.patch);
      if (current.snapshot.initialized && sameAppSettings(current.snapshot, seed)) return structuredClone(current.snapshot);
      const snapshot = { ...seed, initialized: true, revision: current.snapshot.revision + 1 };
      return this.commit({ format: "omni-app-interface-settings", version: 1, snapshot,
        lastWrite: { requestId: request.requestId, sha256, revision: snapshot.revision } }, current.snapshot, assertCurrent);
    });
  }
}
