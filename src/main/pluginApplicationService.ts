import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdir, open, rename, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, isAbsolute, join } from "node:path";
import type { PluginApplicationApi, PluginApplicationConfigureRequest, PluginApplicationInvokeRequest,
  PluginApplicationModuleDefinition, PluginApplicationSelection, PluginApplicationSnapshot } from "../shared/pluginApplication";
import type { PluginCatalogEntry, PluginEvent, OmniPluginPackage } from "../shared/plugins";
import { canonicalPluginPackage } from "./pluginCatalog";
import { normalizeApplicationSelections } from "./pluginApplicationValidation";
import { RUNTIME_SHA, runtimeId, runtimeJson, runtimeKeys, runtimeObject, runtimeHash } from "./pluginRuntimeValidation";

type Cleanup = () => unknown | Promise<unknown>;
interface Events { on(event: string, listener: (...args: any[]) => void): unknown; removeListener(event: string, listener: (...args: any[]) => void): unknown }
interface Row { pluginId: string; contentSha256: string; revision: number; selections: PluginApplicationSelection[] }
interface Active {
  key: string; signature: string; revision: number; pluginId: string; contentSha256: string; moduleId: string;
  controller: AbortController; cleanups: Cleanup[]; pending: Set<Promise<unknown>>; active: boolean;
  invoke?: (action: string, args: Record<string, unknown>) => unknown | Promise<unknown>;
}
interface PatchFrame { owner: Active; value: unknown }
interface PatchSlot { base?: PropertyDescriptor; baseValue: unknown; frames: PatchFrame[] }
export interface PluginApplicationServiceOptions {
  plugins: {
    list(): Promise<PluginCatalogEntry[]>;
    package(pluginId: string, contentSha256: string): Promise<OmniPluginPackage>;
    onEvent(listener: (event: PluginEvent) => void): () => void;
  };
  statePath: string;
  services: Record<string, unknown> | (() => Record<string, unknown>);
  app?: Events;
  windows?: { all(): readonly unknown[]; subscribe(listener: (window: unknown) => void): () => void };
  require?: NodeRequire;
  admit?(bytes: number, purpose: string): Promise<void>;
  checkWrite?(bytes: number): Promise<void>;
  /** Recovery launch: selections remain saved/editable, but no source executes. */
  disabled?: boolean;
}
const checksum = (value: unknown): string => {
  if (typeof value !== "string" || !RUNTIME_SHA.test(value)) throw new Error("Application settings require an exact package checksum.");
  return value;
};
const revision = (value: unknown): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0 || value >= Number.MAX_SAFE_INTEGER)
    throw new Error("Application settings require a valid revision.");
  return value;
};
const stateKey = (pluginId: string, hash: string) => `${pluginId}\0${hash}`;
const moduleKey = (pluginId: string, hash: string, moduleId: string) => `${stateKey(pluginId, hash)}\0${moduleId}`;
const failure = () => new Error("The application module failed. Disable it or check its code; no private error details were returned.");
const absent = (error: unknown) => (error as NodeJS.ErrnoException)?.code === "ENOENT";

/** Explicit trusted application code. This deliberately is NOT a VM sandbox.
 * Enabling a module grants the same OS authority as the application process.
 * Serial lifecycle/invoke boundaries protect identity and reversible helper
 * patches, not arbitrary file writes, processes or malicious trusted code.
 */
export class PluginApplicationService implements PluginApplicationApi {
  private tail: Promise<unknown> = Promise.resolve();
  private initialized = false;
  private closed = false;
  private unsubscribe?: () => void;
  private rows = new Map<string, Row>();
  private diskIdentity = "missing";
  private stateIssue = false;
  private recoveryToken?: string;
  private readonly active = new Map<string, Active>();
  private readonly failures = new Map<string, string>();
  private readonly patches = new WeakMap<object, Map<PropertyKey, PatchSlot>>();
  private readonly requireModule: NodeRequire;
  private readonly safeMode: boolean;

  constructor(private readonly options: PluginApplicationServiceOptions) {
    if (!isAbsolute(options.statePath) || options.statePath.includes("\0")) throw new Error("Application settings need an absolute private path.");
    this.requireModule = options.require ?? createRequire(import.meta.url);
    this.safeMode = options.disabled === true || process.env.OMNI_DISABLE_APPLICATION_ADDONS === "1";
  }
  private queue<T>(work: () => Promise<T>): Promise<T> {
    const result = this.tail.then(work);
    this.tail = result.catch(() => undefined);
    return result;
  }
  private requireOpen(): void { if (this.closed) throw new Error("Application add-ons are closed."); }
  private async directory(create = false): Promise<boolean> {
    const path = dirname(this.options.statePath);
    if (create) await mkdir(path, { recursive: true, mode: 0o700 });
    const info = await lstat(path).catch(error => { if (absent(error)) return undefined; throw error; });
    if (!info) return false;
    if (!info.isDirectory() || info.isSymbolicLink() || process.platform !== "win32" && ((info.mode & 0o077) || info.uid !== process.getuid?.()))
      throw new Error("Application settings require an owned private directory.");
    return true;
  }
  private async identity(): Promise<string> {
    const info = await lstat(this.options.statePath, { bigint: true }).catch(error => { if (absent(error)) return undefined; throw error; });
    if (!info) return "missing";
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n || process.platform !== "win32" &&
        ((info.mode & 0o077n) !== 0n || info.uid !== BigInt(process.getuid!()))) throw new Error("Application settings are not a private regular file.");
    return [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
  }
  private async read(): Promise<void> {
    if (!await this.directory()) { this.rows.clear(); this.diskIdentity = "missing"; return; }
    const identity = await this.identity();
    if (identity === "missing") { this.rows.clear(); this.diskIdentity = identity; return; }
    const handle = await open(this.options.statePath, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try {
      const info = await handle.stat();
      if (!info.isFile() || !Number.isSafeInteger(info.size) || info.size < 0) throw new Error("Invalid application settings file.");
      await this.options.admit?.(info.size * 32 + 65536, "read private application add-on settings");
      const bytes = Buffer.allocUnsafe(info.size); let used = 0;
      while (used < bytes.length) {
        const read = await handle.read(bytes, used, Math.min(65536, bytes.length - used), used);
        if (!read.bytesRead) break;
        used += read.bytesRead;
      }
      if (used !== bytes.length || identity !== await this.identity()) throw new Error("Application settings changed during reading.");
      const root = runtimeObject(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)));
      runtimeKeys(root, ["format", "version", "records"]);
      if (root.format !== "omni-application-settings" || root.version !== 1 || !Array.isArray(root.records)) throw new Error("Invalid application settings format.");
      const rows = new Map<string, Row>();
      for (const item of root.records) {
        const row = runtimeObject(item); runtimeKeys(row, ["pluginId", "contentSha256", "revision", "selections"]);
        const id = runtimeId(row.pluginId), hash = checksum(row.contentSha256), rev = revision(row.revision);
        if (!Array.isArray(row.selections)) throw new Error("Invalid application module selections.");
        const found = new Set<string>();
        const selections = row.selections.map(value => {
          const selected = runtimeObject(value); runtimeKeys(selected, ["moduleId", "enabled", "values"]);
          const moduleId = runtimeId(selected.moduleId);
          if (found.has(moduleId) || typeof selected.enabled !== "boolean") throw new Error("Invalid application module selection.");
          found.add(moduleId);
          return { moduleId, enabled: selected.enabled, values: JSON.parse(runtimeJson(runtimeObject(selected.values))) as Record<string, unknown> };
        });
        const key = stateKey(id, hash);
        if (rows.has(key)) throw new Error("Duplicate application settings.");
        rows.set(key, { pluginId: id, contentSha256: hash, revision: rev, selections });
      }
      this.rows = rows; this.diskIdentity = identity;
    } catch { throw new Error("Application settings could not be read safely. Your saved settings were not replaced."); }
    finally { await handle.close(); }
  }
  private async write(rows: Map<string, Row>): Promise<void> {
    await this.directory(true);
    const text = runtimeJson({ format: "omni-application-settings", version: 1, records: [...rows.values()] });
    await this.options.admit?.(Buffer.byteLength(text) * 4 + 4096, "serialize private application add-on settings");
    await this.options.checkWrite?.(Buffer.byteLength(text));
    if (this.diskIdentity !== await this.identity()) throw new Error("Application settings changed elsewhere. Reload them before saving.");
    const temporary = join(dirname(this.options.statePath), `.application-${randomUUID()}.tmp`);
    try {
      const handle = await open(temporary, "wx", 0o600);
      try { await handle.writeFile(text, "utf8"); await handle.sync(); } finally { await handle.close(); }
      if (this.diskIdentity !== await this.identity()) throw new Error("Application settings changed elsewhere. Reload them before saving.");
      await rename(temporary, this.options.statePath);
      this.rows = rows; this.diskIdentity = await this.identity();
    } finally { await rm(temporary, { force: true }); }
  }
  private async reload(): Promise<boolean> {
    try {
      await this.read(); this.stateIssue = false; this.recoveryToken = undefined; return true;
    } catch {
      this.rows.clear(); this.stateIssue = true;
      this.recoveryToken = await this.identity().then(value => value === "missing" ? undefined : runtimeHash(value)).catch(() => undefined);
      await this.stopAll(); return false;
    }
  }
  private async installed(pluginId: string, hash: string): Promise<{ entry: PluginCatalogEntry; package: OmniPluginPackage }> {
    const entry = (await this.options.plugins.list()).find(item => item.pluginId === pluginId);
    if (!entry || !entry.versions.some(item => item.contentSha256 === hash)) throw new Error("This exact application add-on version is not installed.");
    const value = canonicalPluginPackage(await this.options.plugins.package(pluginId, hash));
    if (value.sha256 !== hash || value.package.manifest.id !== pluginId) throw new Error("Application add-on source changed.");
    return { entry, package: value.package };
  }
  private selections(pluginId: string, hash: string, modules: readonly PluginApplicationModuleDefinition[]): Row {
    const saved = this.rows.get(stateKey(pluginId, hash));
    return saved ? { ...saved, selections: normalizeApplicationSelections(modules, saved.selections) }
      : { pluginId, contentSha256: hash, revision: 0, selections: modules.map(module => ({ moduleId: module.id, enabled: false, values: structuredClone(module.defaults ?? {}) })) };
  }
  private async snapshot(pluginId: string, hash: string): Promise<PluginApplicationSnapshot> {
    const authority = await this.installed(pluginId, hash), modules = authority.package.manifest.applicationModules ?? [];
    const row = this.selections(pluginId, hash, modules);
    const enabled = row.selections.filter(item => item.enabled);
    const effective = !this.safeMode && !this.stateIssue && authority.entry.enabled && authority.entry.activeContentSha256 === hash
      && enabled.length > 0 && enabled.every(item => {
        const running = this.active.get(moduleKey(pluginId, hash, item.moduleId));
        return running?.active && !running.controller.signal.aborted;
      });
    const failed = enabled.some(item => this.failures.has(moduleKey(pluginId, hash, item.moduleId)));
    return { ...structuredClone(row), effective,
      ...(this.recoveryToken ? { recoveryToken: this.recoveryToken } : {}),
      ...(this.stateIssue ? { detail: "Application settings are unreadable; application modules are Off. Restore the private settings file or reset it while keeping a recovery backup." }
        : this.safeMode ? { detail: "Application add-ons are disabled by recovery safe mode. Saved selections are retained and can be switched Off." }
        : failed ? { detail: "An application module failed. Disable and save, then re-enable it to retry." }
        : !authority.entry.enabled || authority.entry.activeContentSha256 !== hash ? { detail: "Application modules are dormant while this exact package version is inactive or globally off." } : {}) };
  }
  initialize(): Promise<void> {
    return this.queue(async () => {
      this.requireOpen(); if (this.initialized) return;
      await this.reload();
      this.unsubscribe = this.options.plugins.onEvent(event => {
        if (event.type !== "catalog" || this.closed) return;
        void this.abortInvalidated().catch(() => undefined);
        void this.queue(async () => { if (!this.closed) { await this.reload(); await this.reconcile(); } })
          .catch(() => { void this.queue(() => this.stopAll()).catch(() => undefined); });
      });
      this.initialized = true;
      await this.reconcile();
    });
  }
  private async abortInvalidated(): Promise<void> {
    if (!this.active.size) return;
    const entries = await this.options.plugins.list();
    for (const item of this.active.values()) if (!entries.some(entry => entry.pluginId === item.pluginId && entry.enabled && entry.activeContentSha256 === item.contentSha256))
      item.controller.abort(new Error("Application add-on access changed."));
  }
  inspect(pluginId: string, contentSha256: string): Promise<PluginApplicationSnapshot> {
    const id = runtimeId(pluginId), hash = checksum(contentSha256);
    return this.queue(async () => { this.requireOpen(); await this.reload(); await this.reconcile(); return this.snapshot(id, hash); });
  }
  configure(request: PluginApplicationConfigureRequest): Promise<PluginApplicationSnapshot> {
    const input = runtimeObject(request); runtimeKeys(input, ["pluginId", "contentSha256", "expectedRevision", "selections"]);
    const id = runtimeId(input.pluginId), hash = checksum(input.contentSha256), expected = revision(input.expectedRevision);
    return this.queue(async () => {
      this.requireOpen(); if (!await this.reload()) throw new Error("Restore or reset the unreadable application settings before saving. No settings were replaced.");
      const authority = await this.installed(id, hash), modules = authority.package.manifest.applicationModules ?? [];
      const before = this.selections(id, hash, modules);
      if (before.revision !== expected) throw new Error("Application settings changed elsewhere. Reload them before saving.");
      const selections = normalizeApplicationSelections(modules, input.selections);
      const next = new Map(this.rows); next.set(stateKey(id, hash), { pluginId: id, contentSha256: hash, revision: expected + 1, selections });
      await this.write(next); await this.reconcile(); return this.snapshot(id, hash);
    });
  }
  revoke(pluginId: string, contentSha256: string, expectedRevision: number): Promise<PluginApplicationSnapshot> {
    const id = runtimeId(pluginId), hash = checksum(contentSha256), expected = revision(expectedRevision);
    return this.abortForRevocation(id, hash, expected).then(() => this.queue(async () => {
      this.requireOpen(); if (!await this.reload()) throw new Error("Restore or reset the unreadable application settings before saving. No settings were replaced.");
      const authority = await this.installed(id, hash), before = this.selections(id, hash, authority.package.manifest.applicationModules ?? []);
      if (before.revision !== expected) throw new Error("Application settings changed elsewhere. Reload them before saving.");
      const next = new Map(this.rows); next.set(stateKey(id, hash), { ...before, revision: expected + 1,
        selections: before.selections.map(item => ({ ...item, enabled: false })) });
      try { await this.write(next); }
      catch (error) {
        // A valid human disable already stopped this exact revision. Failure
        // to persist must not leave its old patches alive or restart it.
        for (const item of [...this.active.values()].reverse()) if (item.pluginId === id && item.contentSha256 === hash && item.controller.signal.aborted)
          await this.stop(item);
        throw error;
      }
      await this.reconcile(); return this.snapshot(id, hash);
    }));
  }
  private async abortForRevocation(pluginId: string, hash: string, expected: number): Promise<void> {
    this.requireOpen();
    const key = stateKey(pluginId, hash), identity = this.diskIdentity;
    if ((this.rows.get(key)?.revision ?? 0) !== expected) throw new Error("Application settings changed elsewhere. Reload them before saving.");
    await this.directory();
    const currentIdentity = await this.identity();
    this.requireOpen();
    if (this.diskIdentity !== identity || currentIdentity !== identity || (this.rows.get(key)?.revision ?? 0) !== expected)
      throw new Error("Application settings changed elsewhere. Reload them before saving.");
    // This runs outside the lifecycle queue so an invoke awaiting its signal
    // can finish. Only the exact still-current package/revision is stopped;
    // the normal queued CAS write remains the durable settings authority.
    for (const item of this.active.values()) if (item.pluginId === pluginId && item.contentSha256 === hash) {
      item.revision = expected;
      this.failures.set(item.key, `${item.signature}:${expected}`);
      item.controller.abort(new Error("Application modules disabled by the user."));
    }
  }
  invoke(request: PluginApplicationInvokeRequest): Promise<unknown> {
    const input = runtimeObject(request); runtimeKeys(input, ["pluginId", "contentSha256", "moduleId", "action", "args"]);
    const id = runtimeId(input.pluginId), hash = checksum(input.contentSha256), moduleId = runtimeId(input.moduleId), action = runtimeId(input.action);
    const args = JSON.parse(runtimeJson(runtimeObject(input.args ?? {}))) as Record<string, unknown>;
    return this.queue(async () => {
      this.requireOpen(); if (!await this.reload()) throw new Error("Application settings are unavailable; application actions are Off.");
      await this.reconcile();
      const authority = await this.installed(id, hash), current = this.active.get(moduleKey(id, hash, moduleId));
      if (!authority.entry.enabled || authority.entry.activeContentSha256 !== hash || !current?.active || current.controller.signal.aborted || !current.invoke)
        throw new Error("This application module is not currently enabled or has no action handler.");
      try {
        const value = await current.invoke(action, args);
        const encoded = runtimeJson(value === undefined ? null : value);
        await this.options.admit?.(Buffer.byteLength(encoded) * 4 + 4096, "return application module action data");
        await this.abortInvalidated();
        if (current.controller.signal.aborted) throw failure();
        return JSON.parse(encoded) as unknown;
      } catch { throw failure(); }
    });
  }
  private async reconcile(): Promise<void> {
    if (this.closed || this.stateIssue || this.safeMode) { await this.stopAll(); return; }
    if (![...this.rows.values()].some(row => row.selections.some(selection => selection.enabled))) {
      await this.stopAll(); return;
    }
    const desired = new Map<string, { definition: PluginApplicationModuleDefinition; values: Record<string, unknown>; revision: number; pluginId: string; hash: string; signature: string }>();
    for (const entry of await this.options.plugins.list()) {
      if (!entry.enabled) continue;
      const authority = await this.installed(entry.pluginId, entry.activeContentSha256), modules = authority.package.manifest.applicationModules ?? [];
      const row = this.selections(entry.pluginId, entry.activeContentSha256, modules);
      for (const selected of row.selections) if (selected.enabled) {
        const definition = modules.find(module => module.id === selected.moduleId)!;
        desired.set(moduleKey(entry.pluginId, entry.activeContentSha256, selected.moduleId), { definition, values: selected.values,
          revision: row.revision, pluginId: entry.pluginId, hash: entry.activeContentSha256,
          signature: runtimeHash(runtimeJson({ source: definition.source, values: selected.values })) });
      }
    }
    for (const item of [...this.active.values()].reverse()) {
      const next = desired.get(item.key);
      if (!next || next.signature !== item.signature || item.controller.signal.aborted) await this.stop(item);
    }
    for (const [key, item] of desired) {
      if (this.active.has(key) || this.failures.get(key) === `${item.signature}:${item.revision}`) continue;
      const running: Active = { key, signature: item.signature, revision: item.revision, pluginId: item.pluginId,
        contentSha256: item.hash, moduleId: item.definition.id, controller: new AbortController(), cleanups: [], pending: new Set(), active: true };
      this.active.set(key, running);
      try {
        await this.options.admit?.(Buffer.byteLength(item.definition.source) * 4 + 65536, "activate trusted application module");
        const authority = await this.installed(item.pluginId, item.hash);
        if (this.closed || running.controller.signal.aborted || !authority.entry.enabled || authority.entry.activeContentSha256 !== item.hash) throw failure();
        const context = this.context(running, item.values);
        const module = { exports: {} as Record<string, unknown> };
        // Full native application authority is intentional and explicitly enabled.
        new Function("ctx", "require", "module", "exports", `"use strict";\n${item.definition.source}\n`)(context, this.requireModule, module, module.exports);
        const exported = module.exports;
        if (typeof exported.activate !== "function") throw failure();
        const result = await (exported.activate as (ctx: unknown) => unknown)(context);
        if (typeof result === "function") running.cleanups.push(result as Cleanup);
        else if (result !== undefined && result !== null) {
          const lifecycle = runtimeObject(result);
          if (lifecycle.dispose !== undefined && typeof lifecycle.dispose !== "function" || lifecycle.invoke !== undefined && typeof lifecycle.invoke !== "function") throw failure();
          if (typeof lifecycle.dispose === "function") running.cleanups.push(() => (lifecycle.dispose as () => unknown).call(result));
          if (typeof lifecycle.invoke === "function") running.invoke = (action, args) => (lifecycle.invoke as Function).call(result, action, args, context);
        }
        if (!running.invoke && typeof exported.invoke === "function") running.invoke = (action, args) => (exported.invoke as Function)(context, action, args);
        await this.abortInvalidated();
        if (running.controller.signal.aborted) throw failure();
        this.failures.delete(key);
      } catch {
        this.failures.set(key, `${item.signature}:${item.revision}`);
        await this.stop(running);
      }
    }
  }
  private context(owner: Active, values: Record<string, unknown>): Record<string, unknown> {
    const thisOptions = this.options;
    const assertActive = () => { if (!owner.active || owner.controller.signal.aborted) throw new Error("Application module is not active."); };
    const register = (cleanup: Cleanup) => {
      if (typeof cleanup !== "function" || !owner.active) throw new Error("Application module is not active.");
      owner.cleanups.push(cleanup); return cleanup;
    };
    const dispatch = (handler: (...args: any[]) => unknown, args: unknown[]) => {
      if (!owner.active || owner.controller.signal.aborted) return;
      const task = Promise.resolve().then(() => { assertActive(); return handler(...args); }); owner.pending.add(task);
      void task.catch(() => {
        this.failures.set(owner.key, `${owner.signature}:${owner.revision}`);
        owner.controller.abort(new Error("Application event callback failed."));
        void this.queue(() => this.stop(owner)).catch(() => undefined);
      }).finally(() => owner.pending.delete(task));
    };
    const on = (first: string | Events, second: string | ((...args: any[]) => unknown), third?: (...args: any[]) => unknown) => {
      assertActive();
      const emitter = typeof first === "string" ? this.options.app : first;
      const event = typeof first === "string" ? first : second;
      const handler = typeof first === "string" ? second : third;
      if (!emitter || typeof event !== "string" || typeof handler !== "function") throw new Error("Application event binding is unavailable.");
      const listener = (...args: unknown[]) => dispatch(handler, args);
      emitter.on(event, listener); return register(() => { emitter.removeListener(event, listener); });
    };
    return {
      pluginId: owner.pluginId, contentSha256: owner.contentSha256, moduleId: owner.moduleId,
      settings: structuredClone(values), signal: owner.controller.signal, require: this.requireModule,
      app: this.options.app, get services() { return typeof thisOptions.services === "function" ? thisOptions.services() : thisOptions.services; },
      windows: this.options.windows,
      patch: (target: object, name: PropertyKey, value: unknown) => register(this.patch(owner, target, name, value)),
      wrap: (target: Record<PropertyKey, unknown>, name: PropertyKey, factory: (original: Function) => unknown) => {
        assertActive();
        if (typeof target?.[name] !== "function" || typeof factory !== "function") throw new Error("Application wrapper requires an existing callable.");
        const slot = this.patchSlot(target, name), frame: PatchFrame = { owner, value: undefined };
        const actual = target[name], previous = slot.frames.at(-1)?.value ?? slot.baseValue;
        const outside = actual === previous ? undefined : actual;
        const delegate = function(this: unknown, ...args: unknown[]) {
          let original = outside ?? slot.baseValue;
          if (outside === undefined) {
            let index = slot.frames.indexOf(frame);
            if (index < 0) index = slot.frames.length;
            for (let at = index - 1; at >= 0; at -= 1) {
              const lower = slot.frames[at]!;
              if (lower.owner.active && !lower.owner.controller.signal.aborted) { original = lower.value; break; }
            }
          }
          if (typeof original !== "function") throw new Error("Application wrapper's current lower target is not callable.");
          return Reflect.apply(original, this, args);
        };
        let replacement: unknown;
        try { replacement = factory(delegate); }
        catch (error) { if (!slot.frames.length) this.patches.get(target)?.delete(name); throw error; }
        if (typeof replacement !== "function") throw new Error("Application wrapper must return a callable.");
        frame.value = replacement;
        return register(this.patch(owner, target, name, replacement, frame));
      },
      on, onCleanup: register,
      onWindow: (handler: (window: unknown) => unknown) => {
        assertActive();
        if (!this.options.windows || typeof handler !== "function") throw new Error("Application window binding is unavailable.");
        const seen = new Set<unknown>(), deliver = (window: unknown) => { if (!seen.has(window)) { seen.add(window); dispatch(handler, [window]); } };
        const stop = this.options.windows.subscribe(deliver); register(stop);
        this.options.windows.all().forEach(deliver); return stop;
      }
    };
  }
  private patchSlot(target: object, name: PropertyKey): PatchSlot {
    if ((!target || !["object", "function"].includes(typeof target)) || !["string", "symbol"].includes(typeof name)) throw new Error("Invalid application patch target.");
    let map = this.patches.get(target); if (!map) { map = new Map(); this.patches.set(target, map); }
    let slot = map.get(name); if (!slot) { slot = { base: Object.getOwnPropertyDescriptor(target, name), baseValue: Reflect.get(target, name), frames: [] }; map.set(name, slot); }
    return slot;
  }
  private patch(owner: Active, target: object, name: PropertyKey, value: unknown, retainedFrame?: PatchFrame): Cleanup {
    if (!owner.active || owner.controller.signal.aborted) throw new Error("Application module is not active.");
    const slot = this.patchSlot(target, name), map = this.patches.get(target)!;
    const frame = retainedFrame ?? { owner, value };
    try {
      Object.defineProperty(target, name, { configurable: slot.base?.configurable ?? true, enumerable: slot.base?.enumerable ?? true,
        writable: true, value });
    } catch (error) { if (!slot.frames.length) map.delete(name); throw error; }
    slot.frames.push(frame);
    let done = false;
    return () => {
      if (done) return;
      const index = slot!.frames.indexOf(frame), wasTop = index === slot!.frames.length - 1;
      if (index < 0) return;
      if (wasTop && Object.getOwnPropertyDescriptor(target, name)?.value === frame.value) {
        const latest = slot!.frames[index - 1];
        if (latest) Object.defineProperty(target, name, { configurable: slot!.base?.configurable ?? true,
          enumerable: slot!.base?.enumerable ?? true, writable: true, value: latest.value });
        else if (slot!.base) Object.defineProperty(target, name, slot!.base);
        else delete (target as Record<PropertyKey, unknown>)[name];
      }
      slot!.frames.splice(index, 1); done = true;
      if (!slot!.frames.length) map!.delete(name);
    };
  }
  private async stop(item: Active): Promise<void> {
    if (this.active.get(item.key) !== item) return;
    item.active = false; item.controller.abort(new Error("Application module stopped."));
    await Promise.allSettled([...item.pending]);
    const failed: Cleanup[] = [];
    while (item.cleanups.length) { const cleanup = item.cleanups.pop()!; try { await cleanup(); } catch { failed.push(cleanup); } }
    if (failed.length) {
      item.cleanups = failed.reverse(); this.failures.set(item.key, `${item.signature}:${item.revision}`);
      throw new Error("Application module cleanup is incomplete. Its retained cleanup must finish before restarting it.");
    }
    this.active.delete(item.key);
  }
  private async stopAll(): Promise<void> { for (const item of [...this.active.values()].reverse()) await this.stop(item); }
  reset(request: { expectedRecoveryToken: string }): Promise<{ backupPath: string }> {
    const input = runtimeObject(request); runtimeKeys(input, ["expectedRecoveryToken"]);
    const token = checksum(input.expectedRecoveryToken);
    return this.queue(async () => {
      this.requireOpen(); await this.reload();
      if (!this.stateIssue || this.recoveryToken !== token) throw new Error("Recovery settings changed. Reload before resetting them.");
      await this.directory(); await this.stopAll();
      const identity = await this.identity();
      if (runtimeHash(identity) !== token || identity === "missing") throw new Error("Recovery settings changed. Reload before resetting them.");
      const backupPath = join(dirname(this.options.statePath), `.application-recovery-${randomUUID()}.json`);
      await rename(this.options.statePath, backupPath);
      this.diskIdentity = "missing";
      await this.write(new Map());
      this.stateIssue = false; this.recoveryToken = undefined; this.failures.clear();
      return { backupPath };
    });
  }
  close(): Promise<void> {
    if (!this.closed) { this.closed = true; this.unsubscribe?.(); this.unsubscribe = undefined;
      for (const item of this.active.values()) item.controller.abort(new Error("Application is closing.")); }
    return this.queue(() => this.stopAll());
  }
}
