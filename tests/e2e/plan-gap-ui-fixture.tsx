/** Synthetic component UI only. This file never reads an instance or starts a worker. */
import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { ToolsWorkspace } from "../../src/renderer/src/App";
import { TrainingEventLog } from "../../src/renderer/src/TrainingEventLog";
import { BrainMapSubstrateGraph } from "../../src/renderer/src/BrainMapSubstrateGraph";
import { BuildProgressStatus } from "../../src/renderer/src/BuildProgressStatus";
import { PluginModuleAuthoring } from "../../src/renderer/src/PluginModuleAuthoring";
import { newPluginAuthoringPackage } from "../../src/renderer/src/pluginModuleDraft";
import { DEFAULT_CONFIG, type BrainDocument, type JournalLedgerPage, type McpRegistrySummary, type McpServerRegistrationRequest, type McpServerSummary, type ToolPermissionRecord } from "../../src/shared/types";
import type { McpCapabilityEvent } from "../../src/shared/mcpCapabilities";
import "../../src/renderer/src/styles.css";
import "./plan-gap-ui-fixture.css";

const OWNER = "synthetic-plan-gap-owner", at = "2026-10-20T12:00:00.000Z";
const receipts: Array<Record<string, unknown>> = [];
const boundaries = { synthetic: true, ipc: false, realAccounts: 0, neuralCalls: 0, workers: 0, hostActions: 0, externalEffects: 0 };
const receive = (kind: string, details: Record<string, unknown> = {}) => { receipts.push({ kind, ...details, synthetic: true }); };
const listeners = new Set<(event: McpCapabilityEvent) => void>();
const brain = { schemaVersion: 1, id: OWNER, name: "Synthetic UI owner", createdAt: at, updatedAt: at,
  config: { ...DEFAULT_CONFIG, name: "Synthetic UI owner" }, toolPermissions: [] } as unknown as BrainDocument;
let permissions: ToolPermissionRecord[] = ["system.files", "system.shell", "system.elevation", "adobe.document", "adobe.creative-cloud", "web.fetch"]
  .map(toolId => ({ toolId, label: toolId, level: toolId === "system.elevation" ? "off" : "ask", revision: 1, updatedAt: at }));
const sample = (id: string, label: string): McpServerSummary => ({ brainId: OWNER, id, registryId: id, label,
  transport: "http", endpoint: "https://synthetic.invalid/mcp", connected: true, tools: [{ id: `mcp.${id}.inspect`, remoteName: "inspect_fixture", title: "Inspect synthetic item",
    actions: ["call"], inputSchema: {}, description: "Inert fixture metadata; no provider action." }], credentialConfigured: false,
  scope: "all", globallyEnabled: true, defaultEnabled: true, accessOverride: "inherit", effectiveEnabled: true,
  capabilities: { tools: {}, resources: {} }, authentication: { state: "none" }, schemaLearning: "pending" });
let registry: McpRegistrySummary = { enabled: true, instanceEnabled: true, servers: [sample("fixture-service", "Synthetic service")] };
let heldRegistryOwner = "", releaseRegistry: (() => void) | undefined;
let changeFixtureOwner: (id: string) => void = () => {};
const registryForOwner = (id: string): McpRegistrySummary => ({ ...structuredClone(registry), servers: registry.servers.map(server => ({ ...structuredClone(server), brainId: id,
  ...(id === OWNER ? {} : { label: "Replacement synthetic service" }) })) });
const adobeReady = new URLSearchParams(location.search).get("adobeReady") !== "0";
let cloud = [{ id: "synthetic-backend-adobe", revision: 1, label: "Creative Cloud", account: { state: "disconnected" as "disconnected" | "linked", name: undefined as string | undefined } }];
const publishCapability = () => {
  const service = registry.servers.find(server => server.id === "fixture-service");
  if (service && !service.tools.some(tool => tool.remoteName === "new_fixture_feature")) service.tools.push({ id: "mcp.fixture-service.new", remoteName: "new_fixture_feature", title: "New synthetic feature", actions: ["call"], inputSchema: {} });
  listeners.forEach(listener => listener({ brainId: OWNER, serverId: "fixture-service", kind: "tools-list-changed", revision: 2, observedAt: at }));
  receive("capability-event");
};
const cloudApi = {
  availability: async () => { receive("adobe-availability"); return { configured: adobeReady, pdfConfigured: adobeReady, accounts: adobeReady ? structuredClone(cloud) : [] }; },
  link: async (id: string) => { receive("cc-link", { id }); const client = cloud.find(value => value.id === id)!;
    if (!adobeReady) throw Error("Synthetic backend unavailable."); client.account = { state: "linked", name: "Synthetic account" }; return structuredClone(client); },
  cancelLink: async (id: string) => { receive("cc-cancel", { id }); },
  disconnect: async (id: string) => { receive("cc-disconnect", { id }); cloud.find(value => value.id === id)!.account = { state: "disconnected", name: undefined };
    return { localDisconnected: true as const, providerRevocation: "not-needed" as const, message: "Synthetic account disconnected; no provider contacted." }; },
};

// Every provided operation is an in-memory fixture callback; no preload exists.
Object.assign(window, { omni: {
  brain: { list: async () => [{ id: OWNER, name: brain.name }, { id: "synthetic-other-owner", name: "Other synthetic instance" }], get: async () => structuredClone(brain) },
  tool: { listPermissions: async () => structuredClone(permissions), descriptions: async () => ({ brainId: OWNER, tools: [] }),
    preferences: async () => ({ approvalTimeoutSeconds: 30 }), setPreferences: async (value: unknown) => value,
    setPermission: async (_brainId: string, toolId: string, level: ToolPermissionRecord["level"]) => { receive("permission-change", { toolId, level });
      permissions = permissions.map(value => value.toolId === toolId ? { ...value, level, revision: (value.revision ?? 1) + 1 } : value); return structuredClone(permissions); },
    execute: async () => { throw new Error("Synthetic fixture forbids tool execution."); } },
  plugins: { list: async () => [], onEvent: () => () => {}, installPackage: async () => { throw new Error("No package is installed by this fixture."); } },
  mcp: { registry: async (brainId: string) => { receive("mcp-status", { brainId });
      if (heldRegistryOwner === brainId) await new Promise<void>(resolve => { releaseRegistry = resolve; });
      return registryForOwner(brainId); },
    onCapabilityEvent: (listener: (event: McpCapabilityEvent) => void) => { listeners.add(listener); return () => listeners.delete(listener); },
    add: async (request: McpServerRegistrationRequest) => { receive("mcp-add", { id: request.id, transport: request.transport, scope: request.scope,
      disabledBrainIds: request.disabledBrainIds ?? [], credentialPresent: Boolean(request.bearerToken), argumentCount: request.args?.length ?? 0, environmentKeys: Object.keys(request.environment ?? {}) });
      const added = { ...sample(request.id, request.label), brainId: request.brainId, transport: request.transport, endpoint: request.url ?? request.command ?? "",
        scope: request.scope ?? "all", effectiveEnabled: !request.disabledBrainIds?.includes(OWNER) && registry.enabled && registry.instanceEnabled };
      registry.servers = [...registry.servers, added]; return structuredClone(added); },
    configure: async (value: { brainId?: string; registryId?: string; enabled?: boolean; accessOverride?: "inherit" | "on" | "off" }) => {
      receive("mcp-configure", value); if (!value.brainId && !value.registryId) registry.enabled = Boolean(value.enabled);
      else if (!value.registryId) registry.instanceEnabled = Boolean(value.enabled);
      registry.servers = registry.servers.map(server => { const next = { ...server };
        if (value.registryId === next.registryId) { if (value.accessOverride) next.accessOverride = value.accessOverride; if (value.enabled !== undefined) next.globallyEnabled = value.enabled; }
        next.effectiveEnabled = registry.enabled && registry.instanceEnabled && next.globallyEnabled && next.accessOverride !== "off"; return next; });
    },
    remove: async (_brainId: string, id: string) => { receive("mcp-remove", { id }); registry.servers = registry.servers.filter(value => value.id !== id); return true; },
    refresh: async (_brainId: string, id: string) => { receive("mcp-refresh", { id }); return structuredClone(registry.servers.find(value => value.id === id)!); },
    authStatus: async (_brainId: string, id: string) => registry.servers.find(value => value.id === id)?.authentication ?? { state: "none" },
    authorize: async (_brainId: string, id: string) => { receive("mcp-authorize", { id }); return { state: "authorizing" }; },
    cancelAuthorization: async () => true, disconnectAuthorization: async () => undefined,
    updateCredentials: async (_brainId: string, id: string) => structuredClone(registry.servers.find(value => value.id === id)!) },
  adobeDocuments: { creativeCloud: cloudApi }
} });

const journalPage = async (_brainId: string, cursor?: string): Promise<JournalLedgerPage> => {
  receive("journal-page", { cursor: cursor ?? "latest" });
  const start = cursor ? 1 : 81;
  return { brainId: OWNER, totalEntries: 160, ...(cursor ? {} : { nextCursor: "synthetic-older-page" }),
    entries: Array.from({ length: 5 }, (_, offset) => { const sequence = start + offset;
      return { sequence, payloadSha256: "a".repeat(64), rowSha256: "b".repeat(64), entry: { id: `synthetic-event-${sequence}`, createdAt: new Date(Date.parse(at) + sequence * 1000).toISOString(), kind: "learning" as const,
        summary: `Synthetic saved event ${sequence}`, detail: "Inert historical fixture. No learning occurred." } }; }) };
};
const graphNodes = ["Ideas", "Language", "Senses", "Actions", "Memory", "Imagination"].map((label, index) => ({ id: `synthetic-node-${index}`, label,
  region: "Synthetic fixture", activation: 0, activationObserved: false, importance: 0, members: [`synthetic-node-${index}`] }));
const graphEdges = [[0, 1], [0, 2], [1, 3], [3, 4], [4, 0], [2, 5], [5, 4]].map(([source, target], index) => ({ id: `synthetic-contact-${index}`,
  sourceId: `synthetic-node-${source}`, targetId: `synthetic-node-${target}`, effectiveWeight: index % 2 ? -1 as const : 1 as const, connectionStrength: 2,
  signedStrength: index % 2 ? -2 : 2, stability: 0.5, pathways: 1 }));
let readDraft = () => "";
Object.assign(window, { __planGapUI: { boundaries, receipts, publishCapability, permissions: () => structuredClone(permissions), draft: () => readDraft(),
  holdRegistryForOwner: (id: string) => { heldRegistryOwner = id; }, switchOwner: (id: string) => changeFixtureOwner(id),
  releaseRegistry: () => { heldRegistryOwner = ""; releaseRegistry?.(); releaseRegistry = undefined; } } });

function Fixture() {
  const [view, setView] = useState("connections"), [theme, setTheme] = useState("dark"), [documentValue, setDocumentValue] = useState(brain);
  changeFixtureOwner = id => setDocumentValue({ ...brain, id, name: "Replacement synthetic owner" });
  const [notice, setNotice] = useState("");
  const [sample, setSample] = useState(0.723456), [selected, setSelected] = useState("");
  const [draft, setDraft] = useState(() => JSON.stringify(newPluginAuthoringPackage(), null, 2)); readDraft = () => draft;
  return <main className="plan-gap-fixture">
    <header><h1>Omni · synthetic UI-only checks</h1><p>Isolated production components with inert callbacks. No saved brain, worker, account or external action.</p>
      <label>Fixture appearance<select aria-label="Fixture appearance" value={theme} onChange={event => { setTheme(event.currentTarget.value); document.documentElement.dataset.colorScheme = event.currentTarget.value; }}><option value="dark">Dark</option><option value="light">Light</option></select></label>
      <nav aria-label="Fixture sections">{["connections", "learning", "map", "maker"].map(value => <button type="button" className="button" key={value} aria-pressed={view === value} onClick={() => setView(value)}>{value}</button>)}</nav>
    </header>
    {notice ? <p className="fixture-notice" role="status">{notice}</p> : null}
    {view === "connections" ? <><button className="button" onClick={publishCapability}>Publish synthetic capability update</button>
      <ToolsWorkspace brain={documentValue} onBrainChange={setDocumentValue} onToast={setNotice} /></> : null}
    {view === "learning" ? <section className="surface fixture-learning" aria-label="Synthetic learning presentation">
      <h2>Fractional progress · synthetic sample</h2><div className="fixture-progress"><BuildProgressStatus progress={{ sequence: 1, phase: "packing", progress: sample,
        label: "Synthetic measured progress", elapsedMs: 42000, etaMs: 18000 }} /></div>
      <button type="button" className="button" onClick={() => setSample(0.724567)}>Next synthetic progress sample</button>
      <TrainingEventLog brainId={OWNER} api={{ journalPage }} />
    </section> : null}
    {view === "map" ? <section className="surface fixture-map"><h2>Brain Map · synthetic records, no measured firing</h2>
      <BrainMapSubstrateGraph nodes={graphNodes} edges={graphEdges} selectedId={selected} onSelect={node => setSelected(node.id)} clustered />
    </section> : null}
    {view === "maker" ? <section className="surface fixture-maker"><h2>Plugin maker · inert editable draft</h2>
      <PluginModuleAuthoring value={draft} onChange={value => { receive("draft-edit"); setDraft(value); }} />
    </section> : null}
  </main>;
}
document.documentElement.dataset.colorScheme = "dark";
document.documentElement.dataset.layout = "standard";
createRoot(document.getElementById("root")!).render(<Fixture />);
