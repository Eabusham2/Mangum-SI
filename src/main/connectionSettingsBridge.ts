import type { MapsService } from "./mapsService";
import type { MapBasemapService } from "./mapBasemapService";
import type { CalendarService } from "./calendarService";
import type { McpClientService, McpSettingsExpected } from "./mcpClient";
import type { RemoteHostProfiles } from "./remoteHostProfiles";
import type { ModelCatalogService } from "./modelCatalogService";
import type { AdobeDocumentService } from "./adobeDocumentService";
import type { CreativeCloudService } from "./creativeCloudService";
import type { MapConnectionSave } from "../shared/maps";
import type { MapBasemapSave } from "../shared/mapBasemaps";
import type { CalendarConnectionSave } from "../shared/calendar";
import { normalizeModelCatalogScope, type ModelCatalogScope } from "../shared/modelCatalog";
import type { AdobeDocumentConnectionSave } from "../shared/adobeDocuments";
import type { CreativeCloudClientSave } from "../shared/creativeCloud";
import type { McpRegistryUpdateRequest, McpServerRegistrationRequest } from "../shared/types";
import { compileRuntimeActionInput } from "./pluginRuntimeValidation";
import { MODEL_PROVIDERS } from "../shared/modelProviders";
import { requireStageableMcpPreset } from "../shared/mcpPresets";

export interface ConnectionSettingsBridgeOptions {
  maps?: Pick<MapsService, "list" | "save" | "remove">;
  basemaps?: Pick<MapBasemapService, "list" | "save" | "remove">;
  calendars?: Pick<CalendarService, "list" | "save" | "disconnect" | "remove">;
  mcp?: Pick<McpClientService, "settingsSnapshot" | "configure" | "rename" | "add" | "remove"> &
    Partial<Pick<McpClientService, "catalog" | "stagePreset" | "refreshFromSettings">>;
  remoteHosts?: Pick<RemoteHostProfiles, "list" | "save" | "remove">;
  modelCatalog?: Pick<ModelCatalogService, "page" | "save" | "remove" | "import" | "export">;
  adobeDocuments?: Pick<AdobeDocumentService, "listConnections" | "saveConnection" | "removeConnection">;
  creativeCloud?: Pick<CreativeCloudService, "listClients" | "saveClient" | "disconnect" | "removeClient">;
}
export interface ConnectionSettingsOperation {
  id: string; label: string; description: string; scope: "brain" | "installation";
  mutates: boolean; requiresHumanReview: boolean; inputSchema: Record<string, unknown>;
}
const object = (properties: Record<string, unknown>, required: readonly string[] = []) => ({ type: "object", properties, required, additionalProperties: false });
const text = { type: "string", minLength: 1 }, boolean = { type: "boolean" }, revision = { type: "integer", minimum: 0 };
const idRevision = { id: text, expectedRevision: revision };
const hash = { type: "string", pattern: "^[a-f0-9]{64}$" };
const scope = object({ owner: { enum: ["teacher", "advice", "connections"] }, provider: { enum: MODEL_PROVIDERS.map(provider => provider.id) },
  endpoint: text, channel: { enum: ["assistant", "reviewer"] } }, ["owner", "provider"]);
const mapFields = { ...idRevision, label: text, endpoint: text, attribution: text, attributionUrl: text, enabled: boolean,
  retainedResultsAccepted: { const: true }, minimumIntervalMs: revision, cacheTtlMs: revision, timeoutMs: { type: "integer", minimum: 1 } };
const basemapFields = { ...idRevision, label: text, enabled: boolean,
  source: { oneOf: [object({ kind: { const: "raster-xyz" }, template: text, tileSize: { type: "integer" }, minimumZoom: revision, maximumZoom: revision }, ["kind", "template", "tileSize", "minimumZoom", "maximumZoom"]),
    object({ kind: { const: "mapbox-static-image" }, username: text, styleId: text }, ["kind", "username", "styleId"])] },
  authentication: { oneOf: [object({ kind: { enum: ["none", "bearer"] } }, ["kind"]), object({ kind: { const: "query" }, parameter: text }, ["kind", "parameter"])] },
  attribution: text, attributionUrl: text, rights: object({ retentionLearningAndRedistributionAuthorized: { const: true }, authorizationReference: text, licenseUrl: text }, ["retentionLearningAndRedistributionAuthorized", "authorizationReference", "licenseUrl"]),
  minimumIntervalMs: revision, cacheTtlMs: revision, timeoutMs: { type: "integer", minimum: 1 } };
const calendarFields = { ...idRevision, provider: { enum: ["google", "outlook", "caldav"] }, label: text, enabled: boolean, readOnly: boolean,
  clientId: text, endpoint: text, username: text };
const pdfFields = { ...idRevision, label: text, provider: { const: "adobe-pdf-services" }, region: { enum: ["us", "eu"] }, enabled: boolean,
  cloudProcessingAccepted: { const: true }, retainedResultsAccepted: { const: true }, requestTimeoutMs: { type: "integer", minimum: 1 } };
const cloudFields = { ...idRevision, label: text, clientId: text, redirectUri: text, authentication: { enum: ["native-pkce", "web-app"] }, enabled: boolean,
  offlineAccess: boolean, eligibleClientConfirmed: { const: true }, retainedResultsAccepted: { const: true } };
function op(id: string, label: string, properties: Record<string, unknown> = {}, required: readonly string[] = [], description = "", mutates = false): ConnectionSettingsOperation {
  return { id, label, description, scope: "installation",
    mutates, requiresHumanReview: mutates, inputSchema: object(properties, required) };
}

/** Declared capabilities only. No operation connects, configures or grants access until executed. */
export const connectionSettingsOperations: readonly ConnectionSettingsOperation[] = [
  op("maps.list", "Read map connection settings"),
  op("maps.save", "Save map connection settings", mapFields, ["id", "expectedRevision", "label", "endpoint", "attribution", "attributionUrl", "enabled", "retainedResultsAccepted"], "Omitted credentials are retained. Changing a credentialed endpoint requires the trusted settings form.", true),
  op("maps.remove", "Remove a map connection", idRevision, ["id", "expectedRevision"], "Removes this connection and its saved credential; tool grants are not changed.", true),
  op("basemaps.list", "Read basemap settings"),
  op("basemaps.save", "Save basemap settings", basemapFields, Object.keys(basemapFields), "Omitted credentials are retained. Credentialed source/authentication changes require the trusted settings form.", true),
  op("basemaps.remove", "Remove a basemap", idRevision, ["id", "expectedRevision"], "Removes the profile and its saved credential.", true),
  op("calendars.list", "Read calendar connection settings", {}, [], "Google, Outlook and Apple/iCloud CalDAV settings. OAuth sign-in and password/client-secret entry remain in trusted forms."),
  op("calendars.save", "Save calendar connection settings", calendarFields, ["id", "expectedRevision", "provider", "label", "enabled", "readOnly"], "Existing account identity is preserved; changing identity or supplying credentials requires trusted setup. Changing read-only/enabled may require signing in again under the existing service policy.", true),
  op("calendars.disconnect", "Disconnect a calendar", idRevision, ["id", "expectedRevision"], "Revokes the saved account link through the existing calendar service.", true),
  op("calendars.remove", "Remove a calendar connection", idRevision, ["id", "expectedRevision"], "Removes the connection and associated stored authorization.", true),
  op("mcp.registry", "Read MCP connection settings", {}, [], "Current brain and installation switches, stable source fingerprints and declared endpoints; no raw keys or environment values."),
  op("mcp.catalog", "Browse premade MCP connections", { query: { type: "string", maxLength: 160 } }, [],
    "Lists Omni's reviewed MCP presets, including setup requirements and deduplicated registry listings. The search stays local. Use mcp.add-preset for an entry with canStage."),
  { ...op("mcp.add-preset", "Add a premade MCP connection", { expectedSettingsSha256: hash, presetId: text },
    ["expectedSettingsSha256", "presetId"],
    "After human approval, adds the selected remote preset to this brain. No network connection, sign-in, tool permission change, or local process. The user can sign in or refresh from Connected apps.", true),
    scope: "brain" },
  op("mcp.configure", "Change MCP access settings", { expectedSettingsSha256: hash, target: { enum: ["global", "server", "instance", "server-instance"] }, serverId: text,
    enabled: boolean, defaultEnabled: boolean, accessOverride: { enum: ["inherit", "on", "off"] } }, ["expectedSettingsSha256", "target"], "Global/server settings can affect other brains. Instance operations always target the requesting brain. Existing tool permissions are retained.", true),
  op("mcp.rename", "Rename an MCP server", { expectedSettingsSha256: hash, serverId: text, label: text }, ["expectedSettingsSha256", "serverId", "label"], "Changes only the displayed label, retaining the declared source, credentials, permissions and live session.", true),
  { ...op("mcp.refresh", "Refresh a configured MCP server's tools", { expectedSettingsSha256: hash, serverId: text }, ["expectedSettingsSha256", "serverId"],
    "Contacts only the exact reviewed connection for this brain. Does not sign in, run a discovered tool, or change grants. Prepare new tools after the current reply.", true), scope: "brain" },
  op("mcp.add", "Add and connect an MCP server", { expectedSettingsSha256: hash, id: text, label: text, transport: { enum: ["http", "stdio"] }, url: text, command: text,
    args: { type: "array", items: { type: "string" } }, scope: { enum: ["instance", "all"] }, defaultEnabled: boolean }, ["expectedSettingsSha256", "id", "label", "transport", "scope", "defaultEnabled"],
    "Exact human review is mandatory: this starts the configured stdio process or contacts the HTTP server after approval. No credential/environment operands; authenticated setup remains in trusted forms.", true),
  op("mcp.remove", "Remove an MCP server", { expectedSettingsSha256: hash, serverId: text }, ["expectedSettingsSha256", "serverId"], "Stops and removes the configured server and stored authorization; a global server affects all its instances.", true),
  op("remote-hosts.list", "Read server hosting profiles", {}, [], "Credentials are never returned. New endpoints and credential changes require the trusted hosting form."),
  op("remote-hosts.save", "Rename a server hosting profile", { ...idRevision, name: text }, ["id", "expectedRevision", "name"], "Preserves the existing endpoint and credential; active hosted-window guards still apply.", true),
  op("remote-hosts.remove", "Remove a server hosting profile", idRevision, ["id", "expectedRevision"], "Removes the selected profile and its stored credential after exact approval.", true),
  op("model-catalog.page", "Read saved provider model choices", { scope, query: object({ after: text, filter: { type: "string" }, limit: { type: "integer", minimum: 1 }, expectedRevision: revision }) }, ["scope"]),
  op("model-catalog.save", "Save a provider model choice", { scope, expectedRevision: revision, id: text, label: { type: "string" }, previousId: text }, ["scope", "expectedRevision", "id"], "Stores an identifier only, not a provider call or generation-compatibility claim.", true),
  op("model-catalog.remove", "Remove a provider model choice", { scope, expectedRevision: revision, id: text }, ["scope", "expectedRevision", "id"], "App connection and teacher choices are installation-owned; legacy advice choices are scoped to this brain.", true),
  op("model-catalog.import", "Import saved provider model choices", { scope, expectedRevision: revision, contents: text, mode: { enum: ["merge", "replace"] } }, ["scope", "expectedRevision", "contents", "mode"], "Imports typed model identifiers, not credentials or a model.", true),
  op("model-catalog.export", "Export saved provider model choices", { scope, expectedRevision: revision }, ["scope", "expectedRevision"], "Returns the existing credential-free catalog export; no file is written."),
  op("adobe.pdf.list", "Read Adobe PDF backend connections", {}, [], "Backend registration/credential setup remains in trusted configuration. No provider request is made."),
  op("adobe.pdf.save", "Save Adobe PDF connection settings", pdfFields, ["id", "expectedRevision", "label", "provider", "region", "enabled", "cloudProcessingAccepted", "retainedResultsAccepted"], "Edits an existing backend connection while keeping credentials and processing region. New registrations/credentials/regions require trusted backend setup. Startup-managed configuration can reapply its declared defaults.", true),
  op("adobe.pdf.remove", "Remove an Adobe PDF connection", idRevision, ["id", "expectedRevision"], "Removes the current saved connection; a startup-managed configuration can recreate its declared registration.", true),
  op("adobe.creative-cloud.list", "Read Creative Cloud client settings", {}, [], "Account names/email and credentials are omitted. Browser sign-in and developer credentials remain in trusted setup."),
  op("adobe.creative-cloud.save", "Save Creative Cloud client settings", cloudFields, Object.keys(cloudFields), "Edits an existing backend client's nonsecret settings while preserving identity and secret. Changing offline-access scopes requires disconnecting first and trusted sign-in afterward. New developer registration remains trusted setup.", true),
  op("adobe.creative-cloud.disconnect", "Disconnect a Creative Cloud account", idRevision, ["id", "expectedRevision"], "Disconnects the saved account through the existing service; browser sign-in remains a separate trusted step.", true),
  op("adobe.creative-cloud.remove", "Remove a Creative Cloud client", idRevision, ["id", "expectedRevision"], "Removes this saved client; startup-managed configuration may restore its declaration.", true)
];
const validators = new Map<string, ReturnType<typeof compileRuntimeActionInput>>();
const descriptor = new Map(connectionSettingsOperations.map(operation => [operation.id, operation]));
const clone = <T>(value: T): T => structuredClone(value);
const asObject = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Connection settings operands must be an object.");
  return value as Record<string, unknown>;
};
const same = (left: unknown, right: unknown): boolean => JSON.stringify(left) === JSON.stringify(right);
const sourceForm = () => new Error("Changing this connection's credential identity requires its trusted settings form; no credential was changed or forwarded.");
const missing = (name: string): never => { throw new Error(`${name} settings are unavailable on this installation.`); };
function boundScope(brainId: string, value: unknown): ModelCatalogScope {
  const row = asObject(value);
  if (Object.keys(row).some(key => !["owner", "provider", "endpoint", "channel"].includes(key))) throw new Error("Model catalog owner cannot be selected by caller brain ID.");
  return normalizeModelCatalogScope({ ...row, ...(row.owner === "advice" ? { brainId } : {}) } as unknown as ModelCatalogScope);
}
function publicCloud<T extends { account: { state: string } }>(value: T): Omit<T, "account"> & { account: { state: string } } {
  return { ...value, account: { state: value.account.state } };
}
function safeMcpAddition(args: Record<string, unknown>, brainId: string): McpServerRegistrationRequest {
  const { expectedSettingsSha256: _expected, ...value } = args;
  if (value.transport === "http") {
    if (value.command !== undefined || value.args !== undefined || typeof value.url !== "string") throw new Error("HTTP MCP setup accepts a URL, not a local command.");
    const url = new URL(value.url);
    if (url.username || url.password || url.search || url.hash) throw new Error("Credential-bearing MCP URLs require trusted setup.");
  } else if (value.url !== undefined || typeof value.command !== "string") throw new Error("Stdio MCP setup requires its exact local command, not a URL.");
  const credential = /(?:\b(?:api[-_]?key|password|passwd|client[-_]?secret|access[-_]?token|refresh[-_]?token|authorization|bearer)\b|\bsk-[A-Za-z0-9_-]{12,}|\bgsk_[A-Za-z0-9_-]{12,}|\bAIza[A-Za-z0-9_-]{16,})/i;
  if ([value.command, ...(Array.isArray(value.args) ? value.args : [])].some(item => typeof item === "string" &&
      (credential.test(item) || /(?:^|\s|--)token(?:=|\s|$)/i.test(item))))
    throw new Error("MCP command credentials must be entered in trusted setup, not tool arguments.");
  return { ...value, brainId } as unknown as McpServerRegistrationRequest;
}

export class ConnectionSettingsBridge {
  constructor(private readonly options: ConnectionSettingsBridgeOptions) {}
  operations(): readonly ConnectionSettingsOperation[] {
    return connectionSettingsOperations.filter(operation => this.available(operation.id));
  }
  private available(operation: string): boolean {
    if (operation === "mcp.catalog") return !!this.options.mcp?.catalog;
    if (operation === "mcp.add-preset") return !!this.options.mcp?.stagePreset;
    if (operation === "mcp.refresh") return !!this.options.mcp?.refreshFromSettings;
    if (operation.startsWith("adobe.pdf.")) return !!this.options.adobeDocuments;
    if (operation.startsWith("adobe.creative-cloud.")) return !!this.options.creativeCloud;
    const key = operation.split(".")[0]!;
    return !!({ maps: this.options.maps, basemaps: this.options.basemaps, calendars: this.options.calendars, mcp: this.options.mcp,
      "remote-hosts": this.options.remoteHosts, "model-catalog": this.options.modelCatalog } as Record<string, unknown>)[key];
  }
  private checked(operation: string, args: Record<string, unknown>): Record<string, unknown> {
    const definition = descriptor.get(operation);
    if (!definition || !this.available(operation)) missing("Selected connection");
    let validate = validators.get(operation);
    if (!validate) { validate = compileRuntimeActionInput(definition!.inputSchema); validators.set(operation, validate); }
    if (!validate(args)) throw new Error("Connection settings operands contain unsupported, credential-bearing or invalid fields. Inspect catalog for the exact nonsecret fields.");
    if (operation === "mcp.configure") {
      const server = args.target === "server" || args.target === "server-instance";
      if (server !== (args.serverId !== undefined)) throw new Error("Select a server only for a server-scoped MCP setting.");
      if (args.target === "global" || args.target === "instance") {
        if (typeof args.enabled !== "boolean" || args.defaultEnabled !== undefined || args.accessOverride !== undefined)
          throw new Error("A master MCP switch requires only an explicit enabled choice.");
      } else if (args.target === "server-instance") {
        if (args.accessOverride === undefined || args.enabled !== undefined || args.defaultEnabled !== undefined)
          throw new Error("Use an explicit current-brain access override for this server.");
      } else if (args.accessOverride !== undefined || args.enabled === undefined && args.defaultEnabled === undefined)
        throw new Error("Choose this server's global enabled/default setting.");
    }
    return clone(args);
  }
  private async guard(signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<void> {
    signal.throwIfAborted(); await requireCurrent(); signal.throwIfAborted();
  }
  private async current(brainId: string, operation: string, args: Record<string, unknown>): Promise<unknown> {
    const { options } = this;
    if (operation.startsWith("maps.")) return options.maps!.list();
    if (operation.startsWith("basemaps.")) return options.basemaps!.list();
    if (operation.startsWith("calendars.")) return options.calendars!.list();
    if (operation === "mcp.catalog") {
      const catalog = await options.mcp!.catalog!();
      const query = String(args.query ?? "").trim().toLowerCase().split(/\s+/).filter(Boolean);
      return { entries: catalog.entries.filter(entry => {
        const searchable = `${entry.id} ${entry.label} ${entry.category} ${entry.scope}`.toLowerCase();
        return query.every(term => searchable.includes(term));
      }), setupLocation: "Tools & permissions → Connected apps" };
    }
    if (operation.startsWith("mcp.")) return options.mcp!.settingsSnapshot(brainId);
    if (operation.startsWith("remote-hosts.")) return options.remoteHosts!.list();
    if (operation.startsWith("model-catalog.")) return options.modelCatalog!.page(boundScope(brainId, args.scope));
    if (operation.startsWith("adobe.pdf.")) return options.adobeDocuments!.listConnections();
    if (operation.startsWith("adobe.creative-cloud.")) return (await options.creativeCloud!.listClients()).map(publicCloud);
    return missing("Selected connection");
  }
  private validateIdentity(operation: string, args: Record<string, unknown>, before: unknown): void {
    if (operation.startsWith("mcp.") && operation !== "mcp.registry" && operation !== "mcp.catalog") {
      const value = asObject(before);
      if (args.expectedSettingsSha256 !== value.expectedSettingsSha256) throw new Error("MCP settings changed; inspect current settings before review.");
      if (operation === "mcp.add") { safeMcpAddition(args, "review"); return; }
      if (operation === "mcp.add-preset") { requireStageableMcpPreset(args.presetId); return; }
      if (args.serverId && !(value.servers as Array<{ id: string }>).some(server => server.id === args.serverId)) throw new Error("Choose a visible MCP server from this brain's settings snapshot.");
      return;
    }
    if (operation.startsWith("model-catalog.")) {
      if (args.expectedRevision !== undefined && asObject(before).revision !== args.expectedRevision)
        throw new Error("Model catalog settings changed; inspect the current revision again.");
      return;
    }
    if (operation.endsWith(".remove") || operation.endsWith(".disconnect")) {
      const prior = Array.isArray(before) ? before.find(item => asObject(item).id === args.id) as Record<string, unknown> | undefined : undefined;
      if (!prior || prior.revision !== args.expectedRevision) throw new Error("Connection settings changed; inspect their current revision before removing or disconnecting.");
      return;
    }
    if (!operation.endsWith(".save")) return;
    const prior = Array.isArray(before) ? before.find(item => asObject(item).id === args.id) as Record<string, unknown> | undefined : undefined;
    if ((prior?.revision ?? 0) !== args.expectedRevision) throw new Error("Connection settings changed; inspect their current revision again.");
    if (operation === "remote-hosts.save" && !prior) throw sourceForm();
    if (operation.startsWith("adobe.") && !prior) throw new Error("Configure the Adobe developer client in trusted backend setup first; no new backend registration was created.");
    if (!prior) {
      if (operation === "calendars.save" && args.provider === "caldav") throw new Error("A new Apple/iCloud CalDAV account needs its app-specific password in trusted setup.");
      return;
    }
    if (operation === "maps.save" && prior.credentialConfigured && args.endpoint !== prior.endpoint) throw sourceForm();
    if (operation === "basemaps.save" && prior.credentialConfigured && (!same(args.source, prior.source) || !same(args.authentication, prior.authentication))) throw sourceForm();
    if (operation === "calendars.save" && ["provider", "clientId", "endpoint", "username"].some(key => args[key] !== undefined && args[key] !== prior[key])) throw sourceForm();
    if (operation === "adobe.pdf.save" && args.region !== prior.region) throw sourceForm();
    if (operation === "adobe.creative-cloud.save" && ["clientId", "redirectUri", "authentication"].some(key => args[key] !== prior[key])) throw sourceForm();
    if (operation === "adobe.creative-cloud.save" && args.offlineAccess !== prior.offlineAccess && asObject(prior.account).state !== "disconnected")
      throw new Error("Disconnect the Creative Cloud account before changing offline-access scopes; sign in again through its trusted form afterward.");
  }
  async prepare(brainId: string, operation: string, operands: Record<string, unknown>, signal: AbortSignal,
    requireCurrent: () => Promise<void>): Promise<unknown> {
    const args = this.checked(operation, operands); await this.guard(signal, requireCurrent);
    const before = await this.current(brainId, operation, args); this.validateIdentity(operation, args, before);
    await this.guard(signal, requireCurrent);
    return { source: "current-connection-settings", operation, before, credentialEntry: "trusted-settings-forms-only",
      ...(operation === "mcp.add-preset" ? { preset: requireStageableMcpPreset(args.presetId), scope: "current-brain", connectsAfterApproval: false } : {}),
      ...(operation === "mcp.add" ? { sourceToStart: safeMcpAddition(args, brainId), startsProcessOrConnectsAfterApproval: true } : {}) };
  }
  async execute(brainId: string, operation: string, operands: Record<string, unknown>, _requestId: string,
    signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<unknown> {
    const args = this.checked(operation, operands); await this.guard(signal, requireCurrent);
    const before = await this.current(brainId, operation, args); this.validateIdentity(operation, args, before);
    await this.guard(signal, requireCurrent);
    if (operation.endsWith(".list") || operation === "mcp.registry" || operation === "mcp.catalog") return before;
    if (operation === "maps.save") return this.options.maps!.save(args as unknown as MapConnectionSave);
    if (operation === "basemaps.save") return this.options.basemaps!.save(args as unknown as MapBasemapSave);
    if (operation === "calendars.save") {
      const prior = (before as Array<Record<string, unknown>>).find(value => value.id === args.id);
      return this.options.calendars!.save({ ...args, ...Object.fromEntries(["clientId", "endpoint", "username"].flatMap(key =>
        args[key] === undefined && prior?.[key] !== undefined ? [[key, prior[key]]] : [])) } as unknown as CalendarConnectionSave);
    }
    if (operation === "calendars.disconnect") return this.options.calendars!.disconnect(String(args.id), Number(args.expectedRevision));
    if (operation === "remote-hosts.save") {
      const prior = (before as Array<{ id: string; endpoint: string }>).find(value => value.id === args.id)!;
      return this.options.remoteHosts!.save({ id: String(args.id), expectedRevision: Number(args.expectedRevision), name: String(args.name), endpoint: prior.endpoint });
    }
    if (operation === "adobe.pdf.save") return this.options.adobeDocuments!.saveConnection(args as unknown as AdobeDocumentConnectionSave);
    if (operation === "adobe.creative-cloud.save") return publicCloud(await this.options.creativeCloud!.saveClient(args as unknown as CreativeCloudClientSave));
    if (operation === "adobe.creative-cloud.disconnect") return this.options.creativeCloud!.disconnect(String(args.id), Number(args.expectedRevision));
    if (operation.startsWith("mcp.")) {
      const expected: McpSettingsExpected = { brainId, settingsSha256: String(args.expectedSettingsSha256),
        assertCurrent: () => this.guard(signal, requireCurrent) };
      if (operation === "mcp.add-preset") {
        const result = await this.options.mcp!.stagePreset!(brainId, String(args.presetId), expected);
        return { ...result, setupLocation: "Tools & permissions → Connected apps", next: "Sign in if the provider requires it, then Refresh to discover tools." };
      }
      if (operation === "mcp.add") {
        const added = await this.options.mcp!.add(safeMcpAddition(args, brainId), expected);
        return { serverId: added.registryId, connected: added.connected, credentialConfigured: added.credentialConfigured,
          settings: await this.options.mcp!.settingsSnapshot(brainId), trustedSignInRequired: !added.connected && !!added.authentication };
      }
      if (operation === "mcp.refresh") {
        const refreshed = await this.options.mcp!.refreshFromSettings!(brainId, String(args.serverId), expected);
        return { serverId: refreshed.registryId, connected: refreshed.connected, toolCount: refreshed.tools.length,
          schemaLearning: refreshed.schemaLearning, rawCredentialsReturned: false,
          trustedSignInRequired: !refreshed.connected && !!refreshed.authentication };
      }
      if (operation === "mcp.remove") return { removed: await this.options.mcp!.remove(brainId, String(args.serverId), expected), serverId: args.serverId };
      if (operation === "mcp.rename") return this.options.mcp!.rename(brainId, String(args.serverId), String(args.label), expected);
      if (operation === "mcp.configure") {
        const target = args.target, request: McpRegistryUpdateRequest = {
          ...(target === "instance" || target === "server-instance" ? { brainId } : {}),
          ...(args.serverId === undefined ? {} : { registryId: String(args.serverId) }),
          ...(args.enabled === undefined ? {} : { enabled: args.enabled as boolean }),
          ...(args.defaultEnabled === undefined ? {} : { defaultEnabled: args.defaultEnabled as boolean }),
          ...(args.accessOverride === undefined ? {} : { accessOverride: args.accessOverride as McpRegistryUpdateRequest["accessOverride"] })
        };
        if ((target === "server" || target === "server-instance") !== (args.serverId !== undefined)) throw new Error("Select a server only for a server-scoped MCP setting.");
        await this.options.mcp!.configure(request, expected); return this.options.mcp!.settingsSnapshot(brainId);
      }
    }
    if (operation.startsWith("model-catalog.")) {
      const selected = boundScope(brainId, args.scope), expectedRevision = Number(args.expectedRevision);
      if (operation === "model-catalog.page") return this.options.modelCatalog!.page(selected, args.query as never);
      if (operation === "model-catalog.save") return this.options.modelCatalog!.save({ scope: selected, expectedRevision, id: String(args.id),
        ...(args.label === undefined ? {} : { label: String(args.label) }), ...(args.previousId === undefined ? {} : { previousId: String(args.previousId) }) });
      if (operation === "model-catalog.remove") return this.options.modelCatalog!.remove({ scope: selected, expectedRevision, id: String(args.id) });
      if (operation === "model-catalog.import") return this.options.modelCatalog!.import({ scope: selected, expectedRevision, contents: String(args.contents), mode: args.mode as "merge" | "replace" });
      if (operation === "model-catalog.export") return this.options.modelCatalog!.export({ scope: selected, expectedRevision });
    }
    const remove = operation === "maps.remove" ? this.options.maps?.remove.bind(this.options.maps) : operation === "basemaps.remove" ? this.options.basemaps?.remove.bind(this.options.basemaps)
      : operation === "calendars.remove" ? this.options.calendars?.remove.bind(this.options.calendars) : operation === "remote-hosts.remove" ? this.options.remoteHosts?.remove.bind(this.options.remoteHosts)
        : operation === "adobe.pdf.remove" ? this.options.adobeDocuments?.removeConnection.bind(this.options.adobeDocuments)
          : operation === "adobe.creative-cloud.remove" ? this.options.creativeCloud?.removeClient.bind(this.options.creativeCloud) : undefined;
    if (!remove) return missing("Selected connection");
    await remove(String(args.id), Number(args.expectedRevision)); return { removed: true, id: args.id };
  }
}
