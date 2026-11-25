import { createHash } from "node:crypto";
import type { PluginService } from "./pluginService";
import type { PluginBackendApi } from "../shared/pluginBackend";
import type { PluginApplicationApi } from "../shared/pluginApplication";
import type { PluginRuntimeApi, PluginRuntimeSession } from "../shared/pluginRuntime";
import type { PluginCatalogEntry, PluginInstanceAccess, PluginInstanceAccessRequest, OmniPluginPackage } from "../shared/plugins";
import { pluginToolId } from "../shared/plugins";
import type { ToolPermissionRecord } from "../shared/types";
import { canonicalPluginPackage } from "./pluginCatalog";
import { normalizeBackendSelections } from "./pluginBackendValidation";
import { normalizeApplicationSelections } from "./pluginApplicationValidation";
import { RUNTIME_SHA, runtimeId, runtimeJson, runtimeKeys, runtimeObject } from "./pluginRuntimeValidation";

const id = { type: "string", minLength: 1 }, checksum = { type: "string", pattern: "^[a-f0-9]{64}$" };
const revision = { type: "integer", minimum: 1 }, settingsRevision = { type: "integer", minimum: 0 };
const object = (properties: Record<string, unknown>, required = Object.keys(properties)) => ({ type: "object", additionalProperties: false, properties, required });
const identity = { pluginId: id, contentSha256: checksum };
const selection = object({ moduleId: id, enabled: { type: "boolean" }, values: { type: "object" } });
const selections = { type: "array", items: selection };
const operation = (id: string, label: string, mutates: boolean, inputSchema: ReturnType<typeof object>) => ({ id, label, mutates, requiresHumanReview: mutates, inputSchema });

/** Creation retains studio.tools' existing exact-source human review. */
export const pluginSettingsOperations = [
  operation("list", "Installed plugins and access", false, object({})),
  operation("package", "Read exact installed plugin source", false, object(identity)),
  operation("enable", "Enable or disable a plugin globally", true, object({ ...identity, enabled: { type: "boolean" }, expectedRevision: revision })),
  operation("activate", "Select an installed version (starts disabled)", true, object({ ...identity, expectedRevision: revision })),
  operation("edit", "Save an edited plugin version without activating it", true, object({ pluginId: id, baseContentSha256: checksum, expectedRevision: revision, package: { type: "object" } })),
  operation("instance", "Read this brain's plugin access and permissions", false, object(identity)),
  operation("instance.configure", "Set this brain's exact plugin access and tool choices", true, object({ ...identity,
    expectedCatalogRevision: revision, expectedInstanceRevision: { anyOf: [revision, { type: "null" }] }, expectedPolicyRevision: revision,
    enabled: { type: "boolean" }, capabilities: { type: "array", items: object({ toolId: id, actions: { type: "array", items: id }, enabled: { type: "boolean" } }) },
    toolPermissions: { type: "array", items: object({ toolId: id, level: { enum: ["off", "ask", "auto", "full"] } }) } })),
  operation("runtime.list", "Read this brain's feature-module sessions", false, object({ afterRowid: { type: "integer", minimum: 0 }, maxBytes: { type: "integer", minimum: 1 } }, [])),
  operation("runtime.start", "Start an exact enabled feature module", true, object({ ...identity, moduleId: id,
    expectedCatalogRevision: revision, expectedInstanceRevision: revision })),
  operation("runtime.stop", "Stop this brain's exact feature session", true, object({ sessionId: id })),
  operation("backend", "Read this brain's native module settings", false, object(identity)),
  operation("backend.configure", "Configure this brain's native AI modules", true, object({ ...identity, expectedRevision: settingsRevision, selections })),
  operation("backend.revoke", "Disable this brain's native AI modules", true, object({ ...identity, expectedRevision: settingsRevision })),
  operation("application", "Read global trusted application-module settings", false, object(identity)),
  operation("application.configure", "Configure exact trusted application modules globally", true, object({ ...identity, expectedRevision: settingsRevision, selections })),
  operation("application.revoke", "Disable exact trusted application modules globally", true, object({ ...identity, expectedRevision: settingsRevision }))
] as const;

export interface PluginSettingsBridgeOptions {
  plugins: Pick<PluginService, "list" | "package" | "instance" | "setEnabled" | "activate" | "edit" | "setInstanceAccess">;
  runtime: Pick<PluginRuntimeApi, "activate" | "list" | "stop">;
  backend: PluginBackendApi;
  application: PluginApplicationApi;
  permissions(brainId: string): Promise<ToolPermissionRecord[]>;
}
type Selection = { entry: PluginCatalogEntry; package: OmniPluginPackage; contentSha256: string };
const readRevision = (value: unknown, zero = false): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < (zero ? 0 : 1)) throw new Error("Choose an exact current settings revision.");
  return value;
};
const hash = (value: unknown): string => {
  if (typeof value !== "string" || !RUNTIME_SHA.test(value)) throw new Error("Choose an exact installed package checksum.");
  return value;
};
const stableRequestId = (requestId: string, operation: string) => `plugin-settings-${createHash("sha256").update(`${requestId}\0${operation}`).digest("hex")}`;
const clone = <T>(value: T): T => JSON.parse(runtimeJson(value)) as T;

/** Settings-only adapter. Its caller owns the independent human-review gate;
 * this bridge never accepts model-authored approvals or returns credentials.
 * Every brain-scoped operation uses the host actor ID, not an argument.
 */
export class PluginSettingsBridge {
  constructor(private readonly options: PluginSettingsBridgeOptions) {}
  private async current(signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<void> {
    signal.throwIfAborted(); await requireCurrent(); signal.throwIfAborted();
  }
  private arguments(operation: string, value: unknown): Record<string, unknown> {
    const descriptor = pluginSettingsOperations.find(item => item.id === operation);
    if (!descriptor) throw new Error("Unknown plugin settings operation. Create new source through studio.tools.create.");
    const args = clone(runtimeObject(value));
    runtimeKeys(args, Object.keys(descriptor.inputSchema.properties));
    for (const key of descriptor.inputSchema.required) if (!Object.hasOwn(args, key)) throw new Error(`Plugin settings require ${key}.`);
    if (args.pluginId !== undefined) runtimeId(args.pluginId);
    if (args.contentSha256 !== undefined) hash(args.contentSha256);
    if (args.baseContentSha256 !== undefined) hash(args.baseContentSha256);
    for (const key of ["moduleId", "sessionId"]) if (args[key] !== undefined) runtimeId(args[key]);
    for (const key of ["expectedCatalogRevision", "expectedPolicyRevision"]) if (args[key] !== undefined) readRevision(args[key]);
    if (args.expectedInstanceRevision !== undefined && args.expectedInstanceRevision !== null) readRevision(args.expectedInstanceRevision);
    if (args.expectedRevision !== undefined) readRevision(args.expectedRevision, operation.startsWith("backend.") || operation.startsWith("application."));
    if (args.enabled !== undefined && typeof args.enabled !== "boolean") throw new Error("Choose an explicit enabled or disabled value.");
    for (const key of ["afterRowid", "maxBytes"]) if (args[key] !== undefined) readRevision(args[key], key === "afterRowid");
    return args;
  }
  private async selected(args: Record<string, unknown>, signal: AbortSignal, current: () => Promise<void>, allowInactive = false): Promise<Selection> {
    const pluginId = runtimeId(args.pluginId), selectedHash = hash(args.contentSha256 ?? args.baseContentSha256);
    await this.current(signal, current);
    const entry = (await this.options.plugins.list()).find(item => item.pluginId === pluginId);
    await this.current(signal, current);
    if (!entry || !entry.versions.some(version => version.contentSha256 === selectedHash)) throw new Error("The exact plugin version is not installed.");
    if (!allowInactive && entry.activeContentSha256 !== selectedHash) throw new Error("Plugin source changed. Inspect its current version before changing settings.");
    const value = canonicalPluginPackage(await this.options.plugins.package(pluginId, selectedHash));
    await this.current(signal, current);
    if (value.sha256 !== selectedHash || value.package.manifest.id !== pluginId) throw new Error("Installed plugin source failed its immutable identity check.");
    return { entry, package: value.package, contentSha256: selectedHash };
  }
  private async access(brainId: string, pluginId: string, signal: AbortSignal, current: () => Promise<void>): Promise<PluginInstanceAccess | null> {
    await this.current(signal, current); const value = await this.options.plugins.instance(brainId, pluginId); await this.current(signal, current); return value;
  }
  private async policies(brainId: string, value: OmniPluginPackage, signal: AbortSignal, current: () => Promise<void>) {
    await this.current(signal, current); const rows = await this.options.permissions(brainId); await this.current(signal, current);
    const revisions = rows.map(row => row.revision).filter((value): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 1);
    const policyRevision = revisions.length ? Math.max(...revisions) : null;
    return { policyRevision, toolPermissions: value.manifest.tools.map(tool => {
      const toolId = pluginToolId(value.manifest.id, tool.id), row = rows.find(record => record.toolId === toolId);
      return { toolId, level: row?.level ?? "off", revision: row?.revision ?? null, registered: row !== undefined };
    }) };
  }
  private instanceChoices(args: Record<string, unknown>, value: OmniPluginPackage) {
    const declared = new Map(value.manifest.capabilities.map(row => [row.toolId, row.actions]));
    if (!Array.isArray(args.capabilities) || args.capabilities.length !== declared.size || !Array.isArray(args.toolPermissions)
        || args.toolPermissions.length !== value.manifest.tools.length) throw new Error("Choose every declared capability and plugin tool explicitly.");
    const found = new Set<string>();
    const capabilities = args.capabilities.map(value => {
      const row = runtimeObject(value); runtimeKeys(row, ["toolId", "actions", "enabled"]);
      const id = runtimeId(row.toolId), actions = declared.get(id);
      if (!actions || found.has(id) || typeof row.enabled !== "boolean" || !Array.isArray(row.actions)
          || runtimeJson([...row.actions].sort()) !== runtimeJson([...actions].sort())) throw new Error("Plugin capability selection differs from its exact manifest.");
      found.add(id); return { toolId: id, actions: [...actions], enabled: row.enabled };
    });
    const tools = new Set(value.manifest.tools.map(tool => pluginToolId(value.manifest.id, tool.id))); found.clear();
    const toolPermissions = args.toolPermissions.map(value => {
      const row = runtimeObject(value); runtimeKeys(row, ["toolId", "level"]);
      const id = runtimeId(row.toolId);
      if (!tools.has(id) || found.has(id) || !["off", "ask", "auto", "full"].includes(String(row.level))) throw new Error("Only declared plugin tool permissions can be changed here.");
      found.add(id); return { toolId: id, level: row.level as ToolPermissionRecord["level"] };
    });
    return { capabilities, toolPermissions };
  }
  private async session(brainId: string, sessionId: string, signal: AbortSignal, current: () => Promise<void>): Promise<PluginRuntimeSession> {
    let afterRowid: number | undefined;
    for (;;) {
      await this.current(signal, current);
      const page = await this.options.runtime.list(brainId, { ...(afterRowid === undefined ? {} : { afterRowid }), maxBytes: 1024 * 1024 });
      await this.current(signal, current);
      const found = page.sessions.find(session => session.sessionId === sessionId && session.brainId === brainId);
      if (found) return found;
      if (page.nextRowid === undefined) throw new Error("That feature-module session does not belong to this brain.");
      if (!Number.isSafeInteger(page.nextRowid) || page.nextRowid <= (afterRowid ?? 0)) throw new Error("Feature session listing did not advance.");
      afterRowid = page.nextRowid;
    }
  }
  private review(brainId: string, operation: string, args: Record<string, unknown>, selected: Selection, details: Record<string, unknown> = {}) {
    return { kind: "omni-settings-review", namespace: "plugins", operation, brainId,
      scope: ["enable", "activate", "edit"].includes(operation) || operation.startsWith("application") ? "installation" : "current-brain",
      plugin: { pluginId: selected.entry.pluginId, contentSha256: selected.contentSha256, package: selected.package,
        currentCatalog: { revision: selected.entry.revision, enabled: selected.entry.enabled, activeContentSha256: selected.entry.activeContentSha256 },
        requested: args, ...details } };
  }
  async prepare(brainId: string, operation: string, value: unknown, signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<unknown> {
    runtimeId(brainId); const args = this.arguments(operation, value); await this.current(signal, requireCurrent);
    if (operation === "list") {
      const plugins = await this.options.plugins.list(); await this.current(signal, requireCurrent);
      const access = [];
      for (const entry of plugins) access.push({ pluginId: entry.pluginId, access: await this.access(brainId, entry.pluginId, signal, requireCurrent) });
      return { plugins, access, sourceCreation: { toolId: "studio.tools", action: "create", exactSourceHumanReview: true } };
    }
    if (operation === "runtime.list") {
      const result = await this.options.runtime.list(brainId, args as { afterRowid?: number; maxBytes?: number }); await this.current(signal, requireCurrent); return result;
    }
    if (operation === "runtime.stop") return { kind: "omni-settings-review", namespace: "plugins", operation, brainId,
      session: await this.session(brainId, runtimeId(args.sessionId), signal, requireCurrent), requested: args };
    const selected = await this.selected(args, signal, requireCurrent, ["package", "activate", "edit"].includes(operation) || operation.startsWith("application"));
    if (["enable", "activate", "edit"].includes(operation) && selected.entry.revision !== args.expectedRevision)
      throw new Error("Plugin catalog changed. Inspect and review its current revision.");
    if (operation === "package") return selected.package;
    if (operation === "instance" || operation === "instance.configure" || operation === "runtime.start") {
      const access = await this.access(brainId, selected.entry.pluginId, signal, requireCurrent);
      const policies = await this.policies(brainId, selected.package, signal, requireCurrent);
      if (operation === "instance") return { access, ...policies, catalogRevision: selected.entry.revision };
      if (selected.entry.revision !== args.expectedCatalogRevision || (access?.revision ?? null) !== args.expectedInstanceRevision)
        throw new Error("Plugin catalog or instance access changed before review.");
      if (operation === "runtime.start") {
        if (!selected.entry.enabled || !access?.enabled || access.contentSha256 !== selected.contentSha256)
          throw new Error("Enable this exact package globally and for this brain first; starting a module never grants access.");
        if (!selected.package.manifest.runtimeModules?.some(module => module.id === args.moduleId)) throw new Error("Choose a declared isolated feature module.");
        return this.review(brainId, operation, args, selected, { currentInstance: access });
      }
      if (policies.policyRevision === null || policies.policyRevision !== args.expectedPolicyRevision) throw new Error("Host tool permissions changed or are unmeasured; inspect the current policy first.");
      this.instanceChoices(args, selected.package);
      return this.review(brainId, operation, args, selected, { currentInstance: access, currentPolicy: policies });
    }
    if (operation.startsWith("backend")) {
      const state = await this.options.backend.inspect(brainId, selected.entry.pluginId, selected.contentSha256); await this.current(signal, requireCurrent);
      if (operation === "backend") return state;
      if (state.revision !== args.expectedRevision) throw new Error("Native backend settings changed. Inspect the current revision.");
      if (operation === "backend.configure") normalizeBackendSelections(selected.package.manifest.backendModules ?? [], args.selections);
      return this.review(brainId, operation, args, selected, { currentSettings: { revision: state.revision, selections: state.selections } });
    }
    if (operation.startsWith("application")) {
      const state = await this.options.application.inspect(selected.entry.pluginId, selected.contentSha256); await this.current(signal, requireCurrent);
      if (operation === "application") return state;
      if (state.revision !== args.expectedRevision) throw new Error("Application module settings changed. Inspect the current revision.");
      if (operation === "application.configure") normalizeApplicationSelections(selected.package.manifest.applicationModules ?? [], args.selections);
      return this.review(brainId, operation, args, selected, { currentSettings: { revision: state.revision, selections: state.selections } });
    }
    if (operation === "edit") {
      const proposed = canonicalPluginPackage({ ...runtimeObject(args.package), parentSha256: selected.contentSha256 });
      if (proposed.package.manifest.id !== selected.entry.pluginId || proposed.package.manifest.version === selected.package.manifest.version)
        throw new Error("An edit must retain the plugin ID and declare a new semantic version.");
      return this.review(brainId, operation, args, selected, { proposedPackage: proposed.package, proposedContentSha256: proposed.sha256, activationStartsCode: false });
    }
    if (operation === "enable" && args.enabled === true) {
      const details: Record<string, unknown> = { restoresExistingSelections: true };
      if (selected.package.manifest.backendModules?.length) {
        const state = await this.options.backend.inspect(brainId, selected.entry.pluginId, selected.contentSha256);
        await this.current(signal, requireCurrent);
        details.currentBrainBackendSettings = { revision: state.revision, selections: state.selections };
        details.otherInstanceSelectionsRetained = true;
      }
      if (selected.package.manifest.applicationModules?.length) {
        const state = await this.options.application.inspect(selected.entry.pluginId, selected.contentSha256);
        await this.current(signal, requireCurrent);
        details.globalApplicationSettings = { revision: state.revision, selections: state.selections };
      }
      return this.review(brainId, operation, args, selected, details);
    }
    return this.review(brainId, operation, args, selected);
  }
  async execute(brainId: string, operation: string, value: unknown, requestId: string, signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<unknown> {
    runtimeId(brainId); runtimeId(requestId);
    const args = this.arguments(operation, value), prepared = await this.prepare(brainId, operation, args, signal, requireCurrent);
    const descriptor = pluginSettingsOperations.find(item => item.id === operation)!;
    if (!descriptor.mutates) return prepared;
    await this.current(signal, requireCurrent);
    const pluginId = args.pluginId as string, contentSha256 = args.contentSha256 as string;
    let result: unknown;
    if (operation === "enable") result = await this.options.plugins.setEnabled(pluginId, args.enabled as boolean, contentSha256, args.expectedRevision as number, true);
    else if (operation === "activate") result = await this.options.plugins.activate(pluginId, contentSha256, args.expectedRevision as number);
    else if (operation === "edit") {
      const review = prepared as { plugin: { proposedPackage: OmniPluginPackage } };
      result = await this.options.plugins.edit(pluginId, args.baseContentSha256 as string, review.plugin.proposedPackage);
    } else if (operation === "instance.configure") {
      const review = prepared as { plugin: { package: OmniPluginPackage } }, choices = this.instanceChoices(args, review.plugin.package);
      const request: PluginInstanceAccessRequest = { brainId, pluginId, contentSha256, enabled: args.enabled as boolean,
        ...choices, requestId: stableRequestId(requestId, operation) };
      result = await this.options.plugins.setInstanceAccess(request, { catalogRevision: args.expectedCatalogRevision as number,
        instanceRevision: args.expectedInstanceRevision as number | null, policyRevision: args.expectedPolicyRevision as number });
    } else if (operation === "runtime.start") result = await this.options.runtime.activate({ brainId, pluginId, contentSha256, moduleId: args.moduleId as string,
      expectedCatalogRevision: args.expectedCatalogRevision as number, expectedInstanceRevision: args.expectedInstanceRevision as number,
      requestId: stableRequestId(requestId, operation) });
    else if (operation === "runtime.stop") result = await this.options.runtime.stop(brainId, args.sessionId as string);
    else if (operation === "backend.configure") result = await this.options.backend.configure({ brainId, pluginId, contentSha256,
      expectedRevision: args.expectedRevision as number, selections: args.selections as never });
    else if (operation === "backend.revoke") result = await this.options.backend.revoke(brainId, pluginId, contentSha256, args.expectedRevision as number);
    else if (operation === "application.configure") result = await this.options.application.configure({ pluginId, contentSha256,
      expectedRevision: args.expectedRevision as number, selections: args.selections as never });
    else if (operation === "application.revoke") result = await this.options.application.revoke(pluginId, contentSha256, args.expectedRevision as number);
    else throw new Error("Unknown plugin settings mutation.");
    // The selected service has committed and returned its actual receipt.
    // Disabling the calling module can retire this very origin: do not turn
    // that acknowledged effect into a failed/no-effect retry afterward.
    return result;
  }
}
