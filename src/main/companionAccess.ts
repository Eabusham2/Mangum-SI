import { randomUUID } from "node:crypto";
import { pluginToolId, type PluginCatalogEntry } from "../shared/plugins";
import type { MobileGatewayDevice, ToolPermissionLevel } from "../shared/types";
import type { BrainService } from "./brainService";
import type { PluginService } from "./pluginService";

const levels = ["off", "ask", "auto", "full"] as const;
const id = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$/u;
const sha256 = /^[a-f0-9]{64}$/u;
const shortText = (value: string) => value.replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu, " ").trim().slice(0, 140);
const permissionLevel = (value: unknown): value is ToolPermissionLevel => levels.some(level => level === value);

export interface CompanionAccessHost {
  brain: Pick<BrainService, "toolPermissionPresentation" | "setToolPermission">;
  plugins: Pick<PluginService, "list" | "package" | "instance" | "activate" | "setEnabled" | "setInstanceAccess">;
  /** Main's trusted local Studio window. A pairing token is never an approval. */
  approve(review: { device: Pick<MobileGatewayDevice, "id" | "name">; detail: string }, signal: AbortSignal): Promise<boolean>;
  assertWritable?(): void;
}

export class CompanionAccessError extends Error {
  constructor(readonly status: 400 | 404 | 409, message: string) { super(message); }
}

const invalid = () => new CompanionAccessError(400, "Send only the exact reviewed access selection.");
const stale = () => new CompanionAccessError(409, "Studio access changed. Refresh and review the current settings.");
const positiveRevision = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 1;
const object = (value: unknown, keys: string[]) => {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length !== keys.length ||
      keys.some(key => !Object.hasOwn(value, key))) throw invalid();
  return value as Record<string, unknown>;
};
const publicPlugin = (entry: PluginCatalogEntry) => ({ pluginId: entry.pluginId, label: shortText(entry.name),
  version: entry.activeVersion, contentSha256: entry.activeContentSha256, enabled: entry.enabled, revision: entry.revision });

/** Narrow paired access surface. Package source, receipts, credentials,
 * approval tokens, runtime invocations and desktop IPC are never exposed. */
export class CompanionAccess {
  private reviewing = false;
  private readonly declines = new Map<string, number>();

  constructor(private readonly host: CompanionAccessHost) {}

  async inspect(brainId: string) {
    const [policy, plugins] = await Promise.all([
      this.host.brain.toolPermissionPresentation(brainId), this.host.plugins.list()
    ]);
    return { schemaVersion: 1, brainId, policyRevision: policy.revision,
      permissions: policy.records.map(row => ({ toolId: row.toolId, label: shortText(row.label), level: row.level })),
      plugins: plugins.map(publicPlugin) };
  }

  private async entry(pluginId: string) {
    const entry = (await this.host.plugins.list()).find(candidate => candidate.pluginId === pluginId);
    if (!entry) throw new CompanionAccessError(404, "That plugin is not installed on Studio.");
    return entry;
  }

  private async pluginDetails(brainId: string, entry: PluginCatalogEntry) {
    const [source, access, policy] = await Promise.all([
      this.host.plugins.package(entry.pluginId, entry.activeContentSha256), this.host.plugins.instance(brainId, entry.pluginId),
      this.host.brain.toolPermissionPresentation(brainId)
    ]);
    const matches = access?.contentSha256 === entry.activeContentSha256;
    const canEnableGlobally = !source.manifest.applicationModules?.length && !source.manifest.backendModules?.length;
    return { schemaVersion: 1, brainId, plugin: publicPlugin(entry), policyRevision: policy.revision,
      instanceRevision: access?.revision ?? null, instanceEnabled: Boolean(matches && access.enabled),
      canEnableGlobally, versions: entry.versions.map(({ version, contentSha256 }) => ({ version, contentSha256 })),
      capabilities: source.manifest.capabilities.map(row => ({ toolId: row.toolId, actions: row.actions,
        enabled: Boolean(matches && access.capabilities.some(choice => choice.toolId === row.toolId && choice.enabled)) })),
      tools: source.manifest.tools.map(tool => {
        const toolId = pluginToolId(entry.pluginId, tool.id);
        return { toolId, label: shortText(tool.title), level: matches ? policy.records.find(row => row.toolId === toolId)?.level ?? "off" : "off" };
      }) };
  }

  async inspectPlugin(brainId: string, pluginId: string) {
    return this.pluginDetails(brainId, await this.entry(pluginId));
  }

  async change(brain: { id: string; name: string }, device: Pick<MobileGatewayDevice, "id" | "name">,
    value: Record<string, unknown>, assertPairing: () => void, signal: AbortSignal) {
    const brainId = brain.id;
    const assertCurrent = () => { signal.throwIfAborted(); assertPairing(); this.host.assertWritable?.(); };
    assertCurrent();
    if (this.reviewing) throw new CompanionAccessError(409, "Studio already has a companion access review open.");
    const now = Date.now();
    for (const [key, expiry] of this.declines) if (expiry <= now) this.declines.delete(key);
    if (this.declines.has(device.id)) throw new CompanionAccessError(409, "Wait a moment before requesting another Studio review.");
    this.reviewing = true;
    try {
      const staged = await this.prepareChange(brainId, value, assertCurrent);
      const detail = `Device: ${shortText(device.name)} (${device.id})\n${staged.scope === "installation" ? "Scope: entire Studio installation" : `Brain: ${shortText(brain.name)} (${brainId})`}\n\n${staged.detail}`;
      if (detail.length > 2400) throw new CompanionAccessError(409, "This selection is too large for remote review. Use Studio’s plugin controls.");
      assertCurrent();
      const reviewSignal = AbortSignal.any([signal, AbortSignal.timeout(45_000)]);
      const approved = await this.host.approve({ device, detail }, reviewSignal);
      assertCurrent();
      if (approved !== true || reviewSignal.aborted) {
        this.declines.set(device.id, Date.now() + 4_000);
        return { schemaVersion: 1, brainId, state: "declined" as const };
      }
      // Recheck the complete authority at the existing Main service's commit gate.
      await staged.apply();
      return { schemaVersion: 1, brainId, state: "applied" as const };
    } finally { this.reviewing = false; }
  }

  private async prepareChange(brainId: string, value: Record<string, unknown>, assertCurrent: () => void): Promise<{
    scope: "brain" | "installation"; detail: string; apply: () => Promise<void>;
  }> {
    if (value.kind === "permission") {
      const { toolId, level, policyRevision } = object(value, ["kind", "toolId", "level", "policyRevision"]);
      if (typeof toolId !== "string" || !id.test(toolId) || !permissionLevel(level) || !positiveRevision(policyRevision)) throw invalid();
      const policy = await this.host.brain.toolPermissionPresentation(brainId);
      const existing = policy.records.find(row => row.toolId === toolId);
      if (!existing || policy.revision !== policyRevision || existing.level === level) throw stale();
      return { scope: "brain", detail: `Tool permission: ${shortText(existing.label)} (${toolId})\n${existing.level.toUpperCase()} → ${level.toUpperCase()}`,
        apply: async () => {
          const saved = await this.host.brain.setToolPermission(brainId, toolId, level, randomUUID(), policyRevision, assertCurrent);
          if (saved.find(row => row.toolId === toolId)?.level !== level) throw stale();
        } };
    }

    if (value.kind !== "plugin-enabled" && value.kind !== "plugin-version" && value.kind !== "plugin-instance") throw invalid();
    const expected = ["kind", "pluginId", "contentSha256", "catalogRevision"];
    if (value.kind === "plugin-enabled") expected.push("enabled");
    if (value.kind === "plugin-instance") expected.push("enabled", "instanceRevision", "policyRevision", "capabilities", "tools");
    const { pluginId, contentSha256, catalogRevision, enabled } = object(value, expected);
    if (typeof pluginId !== "string" || !id.test(pluginId) || typeof contentSha256 !== "string" || !sha256.test(contentSha256) ||
        !positiveRevision(catalogRevision) || value.kind !== "plugin-version" && typeof enabled !== "boolean") throw invalid();
    const entry = await this.entry(pluginId);
    if (entry.revision !== catalogRevision) throw stale();
    const pluginLabel = `${shortText(entry.name)} (${pluginId})`;
    if (value.kind === "plugin-version") {
      const selected = entry.versions.find(row => row.contentSha256 === contentSha256);
      if (!selected || entry.activeContentSha256 === contentSha256) throw stale();
      return { scope: "installation", detail: `Select ${pluginLabel} ${selected.version} (was ${entry.activeVersion}).\n${contentSha256}\nThe version will start disabled.`,
        apply: async () => {
          const saved = await this.host.plugins.activate(pluginId, contentSha256, catalogRevision, assertCurrent);
          if (saved.activeContentSha256 !== contentSha256 || saved.enabled) throw stale();
        } };
    }
    if (typeof enabled !== "boolean" || entry.activeContentSha256 !== contentSha256) throw stale();
    const reviewedPackage = `${pluginLabel} ${entry.activeVersion}\n${contentSha256}`;
    if (value.kind === "plugin-enabled") {
      if (entry.enabled === enabled) throw stale();
      if (enabled && !(await this.pluginDetails(brainId, entry)).canEnableGlobally)
        throw new CompanionAccessError(409, "Enable plugins with native backend or Studio application modules in Studio’s local plugin controls.");
      return { scope: "installation", detail: `${enabled ? "Enable" : "Disable"} installed plugin: ${reviewedPackage}\n${enabled ? "Previously approved per-brain grants for this version may become active." : "Disables this version for all brains."}`,
        apply: async () => {
          const saved = await this.host.plugins.setEnabled(pluginId, enabled, contentSha256, catalogRevision, true, assertCurrent);
          if (saved.enabled !== enabled || saved.activeContentSha256 !== contentSha256) throw stale();
        } };
    }

    const { capabilities, tools, instanceRevision, policyRevision } = value;
    if (!Array.isArray(capabilities) || !Array.isArray(tools) || !(instanceRevision === null || positiveRevision(instanceRevision)) ||
        !positiveRevision(policyRevision)) throw invalid();
    const current = await this.pluginDetails(brainId, entry);
    if (current.instanceRevision !== instanceRevision || current.policyRevision !== policyRevision || enabled && !entry.enabled) throw stale();
    if (enabled && !current.canEnableGlobally)
      throw new CompanionAccessError(409, "Grant access to plugins with native backend or Studio application modules in Studio’s local plugin controls.");
    const selectedCapabilities = new Map<string, boolean>();
    for (const selection of capabilities) {
      const { toolId, enabled: allowed } = object(selection, ["toolId", "enabled"]);
      if (typeof toolId !== "string" || typeof allowed !== "boolean" || selectedCapabilities.has(toolId)) throw invalid();
      selectedCapabilities.set(toolId, allowed);
    }
    const selectedTools = new Map<string, ToolPermissionLevel>();
    for (const selection of tools) {
      const { toolId, level } = object(selection, ["toolId", "level"]);
      if (typeof toolId !== "string" || !permissionLevel(level) || selectedTools.has(toolId)) throw invalid();
      selectedTools.set(toolId, level);
    }
    if (selectedCapabilities.size !== current.capabilities.length || current.capabilities.some(row => !selectedCapabilities.has(row.toolId)) ||
        selectedTools.size !== current.tools.length || current.tools.some(row => !selectedTools.has(row.toolId))) throw invalid();
    const nextCapabilities = current.capabilities.map(row => ({ toolId: row.toolId, actions: row.actions,
      enabled: enabled && selectedCapabilities.get(row.toolId)! }));
    const nextTools = current.tools.map(row => ({ toolId: row.toolId, level: enabled ? selectedTools.get(row.toolId)! : "off" as const }));
    const detail = [`${enabled ? "Allow" : "Disable"} plugin for this brain: ${reviewedPackage}`,
      ...nextCapabilities.map(row => `${row.enabled ? "Allow" : "Disable"} ${row.toolId}: ${row.actions.map(shortText).join(", ")}`),
      ...nextTools.map(row => `${row.toolId}: ${row.level.toUpperCase()}`)].join("\n");
    return { scope: "brain", detail, apply: async () => {
      const saved = await this.host.plugins.setInstanceAccess({ brainId, pluginId, contentSha256, enabled,
        capabilities: nextCapabilities, toolPermissions: nextTools, requestId: randomUUID() },
      { catalogRevision, instanceRevision, policyRevision }, assertCurrent);
      if (saved.enabled !== enabled || saved.contentSha256 !== contentSha256 || saved.brainId !== brainId) throw stale();
    } };
  }
}
