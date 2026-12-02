import { randomUUID } from "node:crypto";
import { APP_APPEARANCE_LAYOUTS, APP_APPEARANCE_MODES, APP_APPEARANCE_PALETTES, DEFAULT_ACCELERATION_ENABLED,
  DEFAULT_BUSY_COMPOSER_ACTION, WORKSPACE_ARRANGEMENTS, type AppSettingsSnapshot } from "../shared/appSettings";
import { newPluginAuthoringPackage, pluginToolId, type PluginCatalogEntry } from "../shared/plugins";
import type { MobileGatewayDevice, ToolPermissionLevel } from "../shared/types";
import type { BrainService } from "./brainService";
import type { BrainSettingsBridge } from "./brainSettingsBridge";
import type { AppSettingsStore } from "./appSettingsStore";
import type { UserQuestionService } from "./userQuestions";
import type { McpClientService } from "./mcpClient";
import { isCompanionMcpLabel } from "./mcpRegistry";
import { reviewedAgentFamilySettings, type MobileAgentFamilyChange, type MobileAgentFamilySource } from "./mobileBrainSettings";
import { validateExternalAdviceConfiguration, type ExternalAdviceService } from "./externalAdviceService";
import { MODEL_PROVIDERS, modelProvider } from "../shared/modelProviders";
import { canonicalPluginPackage } from "./pluginCatalog";
import type { PluginService } from "./pluginService";

const levels = ["off", "ask", "auto", "full"] as const;
const id = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$/u;
const sha256 = /^[a-f0-9]{64}$/u;
const shortText = (value: string) => value.replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu, " ").trim().slice(0, 140);
const permissionLevel = (value: unknown): value is ToolPermissionLevel => levels.some(level => level === value);
const MAX_DIALOG_DETAIL = 2400;
const MAX_DRAFT_INPUT_BYTES = 16 * 1024;
const fixedKeyProviders = MODEL_PROVIDERS.filter(row => row.endpointMode === "fixed" && row.key === "required");
const pairedModelId = (model: string) => model.length <= 200 && !/^[a-z]:\//iu.test(model) &&
  /^[a-z0-9][a-z0-9._@:-]*(?:\/[a-z0-9][a-z0-9._@:-]*)?$/iu.test(model);
const modelChannels = ["assistant", "reviewer"] as const;
const modelPackageId = /^model-[a-f0-9]{20}$/u;
const draftTemplate = (pluginId?: string) => {
  const value = newPluginAuthoringPackage();
  if (pluginId) Object.assign(value.manifest, { id: pluginId, version: "" });
  return JSON.stringify(value, null, 2);
};

export interface CompanionAccessHost {
  brain: Pick<BrainService, "toolPermissionPresentation" | "setToolPermission">;
  plugins: Pick<PluginService, "list" | "package" | "instance" | "activate" | "setEnabled" | "setInstanceAccess" | "installReviewedDraft">;
  modelCredentials?: Pick<ExternalAdviceService, "credentialStatus" | "saveCredential" | "removeCredential">;
  modelConnections?: Pick<ExternalAdviceService, "globalSettings" | "configureGlobal">;
  googleWorkspace?: Pick<McpClientService, "inspectCompanionGoogleWorkspace" | "beginCompanionGoogleWorkspace">;
  mcpConnectionNames?: Pick<McpClientService, "inspectCompanionConnectionNames" | "renameCompanionConnection" |
    "inspectCompanionSavedConnection" | "reconnectCompanionSavedConnection">;
  interfaceSettings?: Pick<AppSettingsStore, "get" | "update">;
  questionSettings?: Pick<UserQuestionService, "inspectCompanionPreferences" | "setPreferences">;
  agentFamily?: Pick<BrainSettingsBridge, "inspectCompanionAgentFamily" | "applyCompanionAgentFamily">;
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
const oneOf = <T extends string>(value: unknown, values: readonly T[]): value is T => values.some(choice => choice === value);
const studioInterface = (saved: AppSettingsSnapshot) => ({ revision: saved.revision,
  mode: saved.appearance.mode, palette: saved.appearance.palette, layout: saved.appearance.layout,
  arrangement: saved.workspace.arrangement, notificationsEnabled: saved.workspace.notificationsEnabled,
  busyComposerAction: saved.workspace.busyComposerAction ?? DEFAULT_BUSY_COMPOSER_ACTION });
const studioInterfaceFields = { mode: "Color mode", palette: "Palette", layout: "Visual style", arrangement: "Workspace layout",
  notificationsEnabled: "In-app notifications", busyComposerAction: "Composer button during replies" } as const;
const object = (value: unknown, keys: string[]) => {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length !== keys.length ||
      keys.some(key => !Object.hasOwn(value, key))) throw invalid();
  return value as Record<string, unknown>;
};
const publicPlugin = (entry: PluginCatalogEntry) => ({ pluginId: entry.pluginId, label: shortText(entry.name),
  version: entry.activeVersion, contentSha256: entry.activeContentSha256, enabled: entry.enabled, revision: entry.revision });
const draftNotReviewable = () => new CompanionAccessError(409, "This source cannot be reviewed in full by the companion flow. Use Studio’s plugin maker.");
const draftInvalid = () => new CompanionAccessError(400, "Paste the complete JSON for a valid Omni plugin package. Check format, identity, and version.");
type StagedChange = { scope: "brain" | "installation"; detail: string; apply: () => Promise<void> };
type AccessPairing = { signal: AbortSignal; assertCurrent(): void };

/** Show the exact parsed package, with hidden formatting characters escaped. */
const reviewableJson = (value: unknown) => JSON.stringify(value, null, 1).replace(/[\u007f-\u009f\p{Cf}\p{Zl}\p{Zp}]/gu, character =>
  character.split("").map(unit => `\\u${unit.charCodeAt(0).toString(16).padStart(4, "0")}`).join(""));

/** Narrow paired access surface. Installed package source, receipts, stored credentials,
 * approval tokens, runtime invocations and desktop IPC are never exposed. */
export class CompanionAccess {
  private reviewing = false;
  private readonly declines = new Map<string, number>();

  constructor(private readonly host: CompanionAccessHost) {}

  async inspect(brainId: string, selected?: MobileAgentFamilySource) {
    const [policy, plugins, keys, connections, interfaceSettings, questionTimeout] = await Promise.all([
      this.host.brain.toolPermissionPresentation(brainId), this.host.plugins.list(),
      this.host.modelCredentials?.credentialStatus(true).catch(() => undefined),
      this.host.modelConnections?.globalSettings().catch(() => undefined),
      this.host.interfaceSettings?.get().catch(() => undefined),
      this.host.questionSettings?.inspectCompanionPreferences(brainId).catch(() => undefined)
    ]);
    const agentFamily = selected?.id === brainId ? this.host.agentFamily?.inspectCompanionAgentFamily(selected) : undefined;
    const googleWorkspaceSignIn = this.host.googleWorkspace?.inspectCompanionGoogleWorkspace(brainId);
    const mcpConnectionNames = this.host.mcpConnectionNames?.inspectCompanionConnectionNames(brainId);
    return { schemaVersion: 1, brainId, policyRevision: policy.revision, pluginDraftTemplate: draftTemplate(),
      permissions: policy.records.map(row => ({ toolId: row.toolId, label: shortText(row.label), level: row.level })),
      plugins: plugins.map(publicPlugin),
      ...(agentFamily ? { agentFamily: { ...agentFamily, canConfigure: true } } : {}),
      ...(googleWorkspaceSignIn ? { googleWorkspaceSignIn } : {}),
      ...(mcpConnectionNames?.servers.length ? { mcpConnectionNames } : {}),
      ...(questionTimeout && positiveRevision(questionTimeout.timeoutSeconds) &&
        questionTimeout.timeoutSeconds <= 8_640_000_000_000 && id.test(questionTimeout.revision) ? { questionTimeout } : {}),
      ...(interfaceSettings?.initialized ? { studioInterface: studioInterface(interfaceSettings),
        acceleration: { revision: interfaceSettings.revision, enabled: interfaceSettings.accelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED } } : {}),
      ...(keys ? { modelCredentials: fixedKeyProviders.flatMap(provider => {
        const key = keys.find(row => row.provider === provider.id && row.endpoint === undefined);
        return key ? [{ provider: provider.id, label: provider.label, configured: key.configured, revision: key.revision,
          canRemove: key.configured }] : [];
      }) } : {}),
      ...(connections ? { modelConnections: { revision: connections.revision,
        providers: MODEL_PROVIDERS.map(({ id: provider, label, endpointMode }) =>
          ({ provider, label, endpointMode: endpointMode === "public-https" ? endpointMode : "fixed" })),
        channels: modelChannels.map(channel => {
          const saved = connections[channel], definition = modelProvider(saved.provider);
          // Only public API addresses and portable model identifiers leave the host.
          return { channel, provider: saved.provider, label: definition.label,
            endpoint: definition.endpointMode === "public-https" ? saved.endpoint ?? null : null,
            model: definition.kind === "api" || pairedModelId(saved.model) ? saved.model : "",
            enabled: saved.enabled, maxOutputTokens: saved.maxOutputTokens };
        }) } } : {}) };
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
      ...(modelPackageId.test(entry.pluginId) ? {} : { pluginDraftTemplate: draftTemplate(entry.pluginId) }),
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

  async change(brain: MobileAgentFamilySource & { name: string }, device: Pick<MobileGatewayDevice, "id" | "name">,
    value: Record<string, unknown>, assertPairing: () => void, signal: AbortSignal, trustedCredentialTransport = false,
    pairing?: AccessPairing) {
    const brainId = brain.id;
    const assertCurrent = () => { signal.throwIfAborted(); assertPairing(); this.host.assertWritable?.(); };
    assertCurrent();
    if (this.reviewing) throw new CompanionAccessError(409, "Studio already has a companion access review open.");
    const now = Date.now();
    for (const [key, expiry] of this.declines) if (expiry <= now) this.declines.delete(key);
    if (this.declines.has(device.id)) throw new CompanionAccessError(409, "Wait a moment before requesting another Studio review.");
    this.reviewing = true;
    try {
      const staged = value.kind === "agent-family-policy" ? this.prepareAgentFamily(brain, value, assertCurrent, signal)
        : value.kind === "google-workspace-sign-in" ? this.prepareGoogleWorkspace(brain, value, assertCurrent, pairing)
        : value.kind === "model-credential" || value.kind === "model-credential-remove"
        ? await this.prepareModelCredential(value, assertCurrent, trustedCredentialTransport)
        : await this.prepareChange(brainId, value, assertCurrent, signal);
      const detail = `Device: ${shortText(device.name)} (${device.id})\n${staged.scope === "installation" ? "Scope: entire Studio installation" : `Brain: ${shortText(brain.name)} (${brainId})`}\n\n${staged.detail}`;
      if (detail.length > MAX_DIALOG_DETAIL) {
        if (value.kind === "plugin-draft") throw draftNotReviewable();
        if (value.kind === "model-connection") throw new CompanionAccessError(409, "This model connection is too large for remote review. Edit it in Studio.");
        throw new CompanionAccessError(409, "This selection is too large for remote review. Use Studio’s plugin controls.");
      }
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

  private prepareGoogleWorkspace(brain: MobileAgentFamilySource & { name: string }, value: Record<string, unknown>,
    assertRequest: () => void, pairing?: AccessPairing): StagedChange {
    const { revision, confirmed } = object(value, ["kind", "revision", "confirmed"]);
    if (typeof revision !== "string" || !sha256.test(revision) || confirmed !== true) throw invalid();
    const service = this.host.googleWorkspace;
    if (!service || !pairing) throw new CompanionAccessError(404, "Google Workspace sign-in is unavailable on this Studio host.");
    if (service.inspectCompanionGoogleWorkspace(brain.id)?.revision !== revision) throw stale();
    return { scope: "installation", detail: `Open the Google Workspace sign-in in Studio’s browser.\n` +
      `Requested for: ${shortText(brain.name)} (${brain.id})\n` +
      "Signing in can replace the shared account for Gmail, Drive, Docs, Sheets, Slides and Calendar on this Studio installation. " +
      "Nothing is enabled and no tool permissions change. Finish or cancel in Studio; no sign-in details are sent to the companion.",
      apply: async () => {
        assertRequest();
        if (service.inspectCompanionGoogleWorkspace(brain.id)?.revision !== revision) throw stale();
        await service.beginCompanionGoogleWorkspace(brain.id, revision, { signal: pairing.signal, assertRequest,
          assertPairing: () => { pairing.assertCurrent(); this.host.assertWritable?.(); } });
      } };
  }

  private prepareAgentFamily(brain: MobileAgentFamilySource, value: Record<string, unknown>, assertCurrent: () => void,
    signal: AbortSignal): StagedChange {
    const service = this.host.agentFamily;
    if (!service) throw new CompanionAccessError(404, "Agent-family settings are unavailable on this Studio host.");
    const fields = ["kind", "action", "confirmed", "policyRevision", "configSha256"];
    const { action, confirmed, policyRevision, configSha256, maximum, enabled, branchOverrideEnabled } = object(value,
      value.action === "configure" ? [...fields, "enabled", "maximum", "branchOverrideEnabled"]
        : value.action === "lower-limit" ? [...fields, "maximum"] : fields);
    if (confirmed !== true || typeof policyRevision !== "string" || !sha256.test(policyRevision) ||
        typeof configSha256 !== "string" || !sha256.test(configSha256)) throw invalid();
    let change: MobileAgentFamilyChange;
    if (action === "disable") change = { action, configSha256, policyRevision };
    else if (action === "lower-limit" && positiveRevision(maximum))
      change = { action, configSha256, policyRevision, maximum };
    else if (action === "configure" && positiveRevision(maximum) && typeof enabled === "boolean" && typeof branchOverrideEnabled === "boolean")
      change = { action, configSha256, policyRevision, maximum, enabled, branchOverrideEnabled };
    else throw invalid();
    const current = service.inspectCompanionAgentFamily(brain);
    if (!current || !reviewedAgentFamilySettings(current, change))
      throw new CompanionAccessError(409, "Select the main brain and refresh its saved agent policy before requesting a change.");
    const status = (enabled: boolean) => enabled ? "On" : "Off";
    const detail = change.action === "configure" ? [
      `Agent forking: ${status(current.enabled)} → ${status(change.enabled)}`,
      `Maximum concurrent agents: ${current.maximum} → ${change.maximum}`,
      `Best Work branch override: ${status(current.branchOverrideEnabled)} → ${status(change.branchOverrideEnabled)}`,
      "This may pause excess child work. Saving does not submit a task, bypass resource checks, or change tool permissions."
    ].join("\n") : (change.action === "disable" ? "Agent forking: On → Off" : `Maximum concurrent agents: ${current.maximum} → ${change.maximum}`) +
      "\nThis may pause excess child work. It does not load a brain, resume agents, or change branch overrides or tool permissions.";
    return { scope: "brain", detail, apply: () => service.applyCompanionAgentFamily(brain.id, change,
      { revision: randomUUID(), signal, assertCurrent: async () => assertCurrent() }) };
  }

  private async prepareModelCredential(value: Record<string, unknown>, assertCurrent: () => void,
    trustedTransport: boolean): Promise<StagedChange> {
    if (!trustedTransport) throw new CompanionAccessError(409, "Model keys require a pinned HTTPS or same-device Studio connection.");
    const service = this.host.modelCredentials;
    if (!service) throw new CompanionAccessError(404, "Model credential controls are unavailable on this Studio host.");
    const removing = value.kind === "model-credential-remove";
    const { provider, revision, credential } = object(value, removing ? ["kind", "provider", "revision"]
      : ["kind", "provider", "revision", "credential"]);
    const definition = fixedKeyProviders.find(row => row.id === provider);
    if (!definition || typeof revision !== "number" || !Number.isSafeInteger(revision) || revision < (removing ? 1 : 0) ||
        !removing && (typeof credential !== "string" || !credential.trim() || credential.length > 8192 || /[\r\n\0]/.test(credential))) throw invalid();
    const current = (await service.credentialStatus(true)).find(row => row.provider === definition.id && row.endpoint === undefined);
    if (!current || current.revision !== revision || removing && !current.configured) throw stale();
    if (removing) return { scope: "installation", detail: `Remove the stored API key for ${definition.label}.\n` +
      `Fixed endpoint: ${definition.defaultEndpoint}.\nConnections using this key may stop working until you add another key. This will not revoke the key at the provider.`,
      apply: async () => { await service.removeCredential(definition.id, undefined, { revision, assertCurrent }); } };
    if (typeof credential !== "string") throw invalid();
    return { scope: "installation", detail: `${current.configured ? "Replace" : "Save"} the API key for ${definition.label}.\n` +
      `Fixed endpoint: ${definition.defaultEndpoint}.\nThe key is write-only and is not shown here. This does not enable any model or send a provider request.`,
      apply: async () => {
        await service.saveCredential({ provider: definition.id, credential }, { revision, assertCurrent });
      } };
  }

  private async prepareDraft(value: Record<string, unknown>, assertCurrent: () => void): Promise<StagedChange> {
    const { source, target } = object(value, ["kind", "source", "target"]);
    if (typeof source !== "string" || !source.trim()) throw draftInvalid();
    if (Buffer.byteLength(source) > MAX_DRAFT_INPUT_BYTES) throw draftNotReviewable();
    let selected: { pluginId: string; contentSha256: string; catalogRevision: number } | null = null;
    if (target !== null) {
      const { pluginId, contentSha256, catalogRevision } = object(target, ["pluginId", "contentSha256", "catalogRevision"]);
      if (typeof pluginId !== "string" || !id.test(pluginId) || typeof contentSha256 !== "string" || !sha256.test(contentSha256) ||
          !positiveRevision(catalogRevision)) throw invalid();
      selected = { pluginId, contentSha256, catalogRevision };
    }
    let raw: { parentSha256?: unknown; manifest?: { backendModules?: unknown; applicationModules?: unknown; trainingModules?: unknown } } | null;
    try { raw = JSON.parse(source); }
    catch { throw draftInvalid(); }
    // Complete, readable manual JSON only. Trusted host code and binary WASM are local-only.
    if (!raw || typeof raw !== "object" || Object.hasOwn(raw, "parentSha256")) throw draftInvalid();
    if ([raw.manifest?.backendModules, raw.manifest?.applicationModules, raw.manifest?.trainingModules]
      .some(modules => Array.isArray(modules) && modules.length)) throw draftNotReviewable();
    let prepared: ReturnType<typeof canonicalPluginPackage>;
    try { prepared = canonicalPluginPackage(selected ? { ...raw, parentSha256: selected.contentSha256 } : raw); }
    catch { throw draftInvalid(); }
    const { id: pluginId, version } = prepared.package.manifest;
    if (modelPackageId.test(pluginId)) throw draftNotReviewable();
    if (selected && selected.pluginId !== pluginId) throw draftInvalid();
    const entry = (await this.host.plugins.list()).find(row => row.pluginId === pluginId);
    if (selected ? entry?.activeContentSha256 !== selected.contentSha256 || entry.revision !== selected.catalogRevision ||
        entry.versions.some(row => row.version === version) : entry) throw stale();
    const detail = `${selected ? `Save a new inactive version of ${pluginId} (current: ${entry!.activeVersion}).` : `Install new plugin ${pluginId} (starts disabled).`}\n` +
      `Version: ${version}\nSHA-256: ${prepared.sha256}\nSaving does not activate code or grant permissions.\n\n` +
      `Complete package source:\n${reviewableJson(prepared.package)}`;
    return { scope: "installation", detail, apply: async () => {
      const saved = await this.host.plugins.installReviewedDraft(prepared.package, { contentSha256: prepared.sha256, base: selected, assertCurrent });
      if (!saved.installed || saved.contentSha256 !== prepared.sha256) throw stale();
    } };
  }

  private async prepareChange(brainId: string, value: Record<string, unknown>, assertCurrent: () => void, signal: AbortSignal): Promise<StagedChange> {
    if (value.kind === "plugin-draft") return this.prepareDraft(value, assertCurrent);
    if (value.kind === "studio-interface") {
      const store = this.host.interfaceSettings;
      if (!store) throw new CompanionAccessError(404, "Studio appearance and workspace settings are unavailable.");
      const fields = Object.keys(studioInterfaceFields) as Array<keyof typeof studioInterfaceFields>;
      const { revision, mode, palette, layout, arrangement, notificationsEnabled, busyComposerAction } =
        object(value, ["kind", "revision", ...fields]);
      if (!positiveRevision(revision) || !oneOf(mode, APP_APPEARANCE_MODES) || !oneOf(palette, APP_APPEARANCE_PALETTES) ||
          !oneOf(layout, APP_APPEARANCE_LAYOUTS) || !oneOf(arrangement, WORKSPACE_ARRANGEMENTS) ||
          typeof notificationsEnabled !== "boolean" || !oneOf(busyComposerAction, ["steer", "queue"] as const)) throw invalid();
      const saved = await store.get(), before = studioInterface(saved);
      const after = { mode, palette, layout, arrangement, notificationsEnabled, busyComposerAction };
      const changed = fields.filter(key => before[key] !== after[key]);
      if (!saved.initialized || saved.revision !== revision || !changed.length) throw stale();
      const display = (setting: string | boolean) => typeof setting === "boolean" ? (setting ? "On" : "Off")
        : setting.charAt(0).toUpperCase() + setting.slice(1);
      return { scope: "installation", detail: "Update saved Studio appearance and workspace preferences:\n" +
        changed.map(key => studioInterfaceFields[key] + ": " + display(before[key]) + " → " + display(after[key])).join("\n") +
        "\nThese settings affect the Studio interface, not the companion or tool permissions.",
        apply: async () => {
          const result = studioInterface(await store.update({ requestId: randomUUID(), expectedRevision: revision, patch: {
            appearance: { mode, palette, layout }, workspace: { arrangement, notificationsEnabled,
              ...(before.busyComposerAction === busyComposerAction ? {} : { busyComposerAction }) }
          } }, assertCurrent));
          if (fields.some(key => result[key] !== after[key])) throw stale();
        } };
    }
    if (value.kind === "question-timeout") {
      const service = this.host.questionSettings;
      if (!service) throw new CompanionAccessError(404, "Question timeout controls are unavailable.");
      const { revision, timeoutEnabled, timeoutSeconds } = object(value, ["kind", "revision", "timeoutEnabled", "timeoutSeconds"]);
      if (typeof revision !== "string" || !id.test(revision) || typeof timeoutEnabled !== "boolean" ||
          !positiveRevision(timeoutSeconds) || Date.now() + timeoutSeconds * 1_000 > 8_640_000_000_000_000) throw invalid();
      const before = await service.inspectCompanionPreferences(brainId);
      if (before.revision !== revision || (before.timeoutEnabled === timeoutEnabled && before.timeoutSeconds === timeoutSeconds)) throw stale();
      const onOff = (value: boolean) => value ? "On" : "Off";
      return { scope: "brain", detail: "Update the timeout policy for ordinary questions:\n" +
        "Timeout: " + onOff(before.timeoutEnabled) + " → " + onOff(timeoutEnabled) + "\n" +
        "Wait: " + before.timeoutSeconds + " seconds → " + timeoutSeconds + " seconds\n" +
        "Eligible pending questions may use the new policy. Explicit confirmations still require a response in Studio.",
        apply: async () => {
          const saved = await service.setPreferences({ brainId, timeoutEnabled, timeoutSeconds },
            { expected: before, expectedRevision: revision, assertCurrent: async () => assertCurrent() });
          if (saved.timeoutEnabled !== timeoutEnabled || saved.timeoutSeconds !== timeoutSeconds) throw stale();
        } };
    }
    if (value.kind === "mcp-connection-rename") {
      const service = this.host.mcpConnectionNames;
      if (!service) throw new CompanionAccessError(404, "MCP display names are unavailable on this Studio host.");
      const { serverId, revision, label } = object(value, ["kind", "serverId", "revision", "label"]);
      if (typeof serverId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/u.test(serverId) ||
          typeof revision !== "number" || !Number.isSafeInteger(revision) || revision < 0 || !isCompanionMcpLabel(label)) throw invalid();
      const snapshot = service.inspectCompanionConnectionNames(brainId);
      const target = snapshot.servers.find(server => server.id === serverId);
      if (snapshot.revision !== revision || !target || target.label === label)
        throw new CompanionAccessError(409, "MCP display names changed. Refresh and review the current connection.");
      return { scope: target.scope === "all" ? "installation" : "brain",
        detail: "Rename this configured MCP connection (display only):\n" +
          reviewableJson({ id: target.id, currentName: target.label, newName: label }) +
          "\nDoes not reconnect, change credentials, or grant tool access.",
        apply: () => service.renameCompanionConnection(brainId, serverId, label, revision, assertCurrent) };
    }
    if (value.kind === "mcp-connection-reconnect") {
      const service = this.host.mcpConnectionNames;
      if (!service) throw new CompanionAccessError(404, "MCP reconnections are unavailable on this Studio host.");
      const { serverId, revision } = object(value, ["kind", "serverId", "revision"]);
      if (typeof serverId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/u.test(serverId) ||
          typeof revision !== "number" || !Number.isSafeInteger(revision) || revision < 0) throw invalid();
      const snapshot = service.inspectCompanionConnectionNames(brainId);
      const target = snapshot.servers.find(server => server.id === serverId && server.canRequestReconnect);
      const unavailable = () => new CompanionAccessError(409, "Reconnect this app in Studio if its connection changed or requires sign-in.");
      if (!target || snapshot.revision !== revision) throw unavailable();
      const review = await service.inspectCompanionSavedConnection(brainId, serverId).catch(() => undefined);
      if (!review || review.label !== target.label || service.inspectCompanionConnectionNames(brainId).revision !== revision) throw unavailable();
      return { scope: "brain", detail: "Reconnect this existing MCP app for the selected brain:\n" +
        reviewableJson({ id: serverId, name: target.label, endpoint: review.endpoint }) +
        "\nThis only opens the existing connection. It does not sign in, discover or run tools, restore subscriptions, or grant access.",
        apply: async () => {
          // The saved connection receipt already binds the full registry
          // revision, credential identity, and runtime at every dispatch gate.
          const reconnectSignal = AbortSignal.any([signal, AbortSignal.timeout(12_000)]);
          if (!await service.reconnectCompanionSavedConnection(brainId, serverId, review.revision,
            { signal: reconnectSignal, assertCurrent: async () => assertCurrent() })) throw unavailable();
        } };
    }
    if (value.kind === "acceleration") {
      const settings = this.host.interfaceSettings;
      if (!settings) throw new CompanionAccessError(404, "The Studio Acceleration setting is unavailable.");
      const { revision, enabled } = object(value, ["kind", "revision", "enabled"]);
      if (!positiveRevision(revision) || typeof enabled !== "boolean") throw invalid();
      const snapshot = await settings.get();
      const current = snapshot.accelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED;
      if (!snapshot.initialized || snapshot.revision !== revision || enabled === current) throw stale();
      return { scope: "installation", detail: "Acceleration: " + (current ? "On" : "Off") + " → " + (enabled ? "On" : "Off") +
        "\nApplies to eligible work on this Studio host. Does not change any brain or tool permission.",
        apply: async () => {
          const saved = await settings.update({ requestId: randomUUID(), expectedRevision: revision, patch: { accelerationEnabled: enabled } },
            assertCurrent);
          if (saved.accelerationEnabled !== enabled) throw stale();
        } };
    }
    if (value.kind === "model-connection") {
      const service = this.host.modelConnections;
      if (!service) throw new CompanionAccessError(404, "Model connection settings are unavailable on this Studio host.");
      const { channel, provider, endpoint, revision, model, enabled, maxOutputTokens } =
        object(value, ["kind", "channel", "provider", "endpoint", "revision", "model", "enabled", "maxOutputTokens"]);
      const selected = MODEL_PROVIDERS.find(row => row.id === provider);
      if (!selected || !positiveRevision(revision) || channel !== "assistant" && channel !== "reviewer" ||
          (selected.endpointMode === "public-https" ? typeof endpoint !== "string" || !endpoint : endpoint !== null) ||
          typeof model !== "string" || typeof enabled !== "boolean" || typeof maxOutputTokens !== "number") throw invalid();
      const snapshot = await service.globalSettings();
      if (snapshot.revision !== revision) throw stale();
      const current = snapshot[channel], previous = modelProvider(current.provider);
      const sameProvider = selected.id === current.provider;
      if (enabled && !sameProvider || selected.kind !== "api" && model && !pairedModelId(model)) throw invalid();
      if (enabled && selected.kind === "local" && (!current.endpoint || !current.localResidentBytes))
        throw new CompanionAccessError(409, "Set the local server address and RCC reservation in Studio before enabling this connection.");
      // Paired clients can edit ordinary settings, not local authority. Keep
      // the original private inputs only when the reviewed provider matches.
      const hostSettings = sameProvider && selected.kind !== "api" ? {
        ...(current.endpoint !== undefined ? { endpoint: current.endpoint } : {}),
        ...(current.cliExecutable !== undefined ? { cliExecutable: current.cliExecutable } : {}),
        ...(current.localResidentBytes !== undefined ? { localResidentBytes: current.localResidentBytes } : {})
      } : {};
      const selectedModel = !model && sameProvider && selected.kind === "local" && !pairedModelId(current.model)
        ? current.model : model;
      const configuration = (() => {
        try {
          return validateExternalAdviceConfiguration({ provider: selected.id, model: selectedModel, enabled, maxOutputTokens,
            context: current.context, ...hostSettings, ...(typeof endpoint === "string" ? { endpoint } : {}) });
        } catch { throw invalid(); }
      })();
      if (enabled && (configuration.provider !== current.provider || configuration.endpoint !== current.endpoint)) throw invalid();
      return { scope: "installation",
        detail: `${channel === "assistant" ? "Assistant" : "Reviewer"} model connection · ${previous.label} → ${selected.label}\n` +
          reviewableJson({ provider: selected.id, endpoint: configuration.endpoint ?? modelProvider(selected.id).defaultEndpoint,
            cliExecutable: configuration.cliExecutable, localResidentBytes: configuration.localResidentBytes,
            model: configuration.model, enabled, maxOutputTokens, unchangedContext: current.context }) +
          "\nNo provider request is sent and no brain permission is granted.",
        apply: async () => {
          if ((await service.globalSettings()).revision !== revision) throw stale();
          try { await service.configureGlobal({ channel, configuration, expectedRevision: revision }, async () => assertCurrent()); }
          catch (error) {
            if ((await service.globalSettings()).revision !== revision) throw stale();
            throw error;
          }
        } };
    }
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
