import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { ExternalAdviceModelPicker } from "../../src/renderer/src/ExternalAdviceModelPicker";
import { modelCatalogScopeIdentity, normalizeModelCatalogScope, type ModelCatalogApi, type ModelCatalogEntry, type ModelCatalogScope } from "../../src/shared/modelCatalog";
import "../../src/renderer/src/styles.css";

// Explicitly synthetic UI callbacks. Real persistence/CAS is tested separately.
const states = new Map<string, { revision: number; entries: ModelCatalogEntry[] }>();
let hold = false, release: (() => void) | undefined;
const effects: string[] = [];
function state(scope: ModelCatalogScope) {
  const key = modelCatalogScopeIdentity(scope); let value = states.get(key);
  if (!value) { const normalized = normalizeModelCatalogScope(scope), id = normalized.owner === "advice" ? `${normalized.brainId}-${new URL(normalized.endpoint ?? "http://localhost").port || normalized.provider}` : normalized.provider;
    const at = new Date().toISOString(); value = { revision: 1, entries: [{ id: `synthetic-${id}`, origin: "user", savedByUser: true, revision: 1, createdAt: at, updatedAt: at, observations: [], observationsTruncated: false }] }; states.set(key, value); }
  return value;
}
function checked(scope: ModelCatalogScope, expected: number) { const value = state(scope); if (value.revision !== expected) throw new Error("Synthetic CAS conflict; reload"); return value; }
const catalog: ModelCatalogApi = {
  async page(scope) {
    const value = structuredClone(state(scope)), result = { format: "omni-model-catalog" as const, version: 1 as const, scope: normalizeModelCatalogScope(scope), revision: value.revision,
      entries: value.entries, total: value.entries.length, source: "device-saved-catalog" as const, currentAvailabilityVerified: false as const, generationCompatibilityVerified: false as const };
    if (hold) { hold = false; await new Promise<void>(resolve => { release = resolve; }); }
    return result;
  },
  async save(input) {
    const value = checked(input.scope, input.expectedRevision), old = value.entries.find(row => row.id === input.previousId), at = new Date().toISOString();
    value.entries = value.entries.filter(row => row.id !== (input.previousId ?? input.id)); value.entries.push({ id: input.id, ...(input.label ? { label: input.label } : {}),
      origin: "user", savedByUser: true, revision: (old?.revision ?? 0) + 1, createdAt: at, updatedAt: at, observations: [], observationsTruncated: false });
    value.revision++; effects.push(`save:${input.id}`); return { scope: normalizeModelCatalogScope(input.scope), revision: value.revision, changed: 1, source: "device-saved-catalog", currentAvailabilityVerified: false };
  },
  async remove(input) { const value = checked(input.scope, input.expectedRevision); value.entries = value.entries.filter(row => row.id !== input.id); value.revision++; effects.push(`remove:${input.id}`);
    return { scope: normalizeModelCatalogScope(input.scope), revision: value.revision, changed: 1, source: "device-saved-catalog", currentAvailabilityVerified: false }; },
  async export(input) { const value = checked(input.scope, input.expectedRevision); effects.push("export"); return { scope: normalizeModelCatalogScope(input.scope), revision: value.revision, models: value.entries.length, credentialsIncluded: false,
    contents: JSON.stringify({ format: "omni-model-catalog-export", version: 1, provider: input.scope.provider, endpoint: input.scope.endpoint,
      exportedAt: new Date().toISOString(), currentAvailabilityVerified: false, generationCompatibilityVerified: false,
      entries: value.entries.map(({ id, label, observations, observationsTruncated }) => ({ id, label, observations, observationsTruncated })) }) }; },
  async import(input) { const value = checked(input.scope, input.expectedRevision), parsed = JSON.parse(input.contents) as { entries: ModelCatalogEntry[] };
    if (input.mode === "replace") value.entries = [];
    const at = new Date().toISOString(); for (const entry of parsed.entries) { value.entries = value.entries.filter(row => row.id !== entry.id); value.entries.push({ ...entry, origin: "imported", savedByUser: true, revision: 1, createdAt: at, updatedAt: at }); }
    value.revision++; effects.push(`import:${input.mode}`); return { scope: normalizeModelCatalogScope(input.scope), revision: value.revision, changed: parsed.entries.length, source: "device-saved-catalog", currentAvailabilityVerified: false }; }
};
function Fixture() {
  const [brainId, setBrain] = useState("owner-a"), [port, setPort] = useState(8080), [cloud, setCloud] = useState(false), [model, setModel] = useState(""), [changes, setChanges] = useState(0);
  const [compact, setCompact] = useState(false), [held, setHeld] = useState(false);
  const config = { enabled: false, provider: cloud ? "openrouter" as const : "openai-compatible-local" as const,
    ...(cloud ? {} : { endpoint: `http://127.0.0.1:${port}/custom/v1` }), model: "", maxOutputTokens: 20, context: { includeTask: false, includeActivity: false, maxCharacters: 0 } };
  return <main style={{ maxWidth: compact ? 350 : 850, padding: 18, margin: "auto", height: "100vh", overflow: "auto", boxSizing: "border-box" }}>
    <h1>Saved catalog · synthetic no-engine UI</h1><p>No brain, model, provider, key, OS access, or real app data is attached.</p>
    <div className="integration-actions"><button onClick={() => setBrain(brainId === "owner-a" ? "owner-b" : "owner-a")}>Switch owner</button>
      <button onClick={() => setPort(port === 8080 ? 8081 : 8080)}>Switch endpoint</button><button onClick={() => setCloud(!cloud)}>Switch provider</button>
      <button onClick={() => { hold = true; setHeld(true); }}>Hold next catalog read</button><button disabled={!held} onClick={() => { release?.(); setHeld(false); }}>Release old catalog read</button>
      <button onClick={() => { setCompact(!compact); document.documentElement.dataset.colorScheme = compact ? "light" : "dark"; }}>Toggle compact dark</button></div>
    <output data-testid="owner">{brainId}:{port}:{config.provider}</output><output data-testid="model">{model}</output><output data-testid="changes">{changes}</output>
    <ExternalAdviceModelPicker brainId={brainId} channel="assistant" settingsRevision={1} credentialRevision={0}
      configuration={config} catalogConfiguration={config} model={model} canDiscover={cloud} catalogApi={catalog}
      api={{ discoverModels: async () => { throw new Error("Synthetic provider discovery unavailable; saved catalog remains usable"); }, cancelModelDiscovery: async (_owner, input) => ({ brainId, ...input, cancelled: true }) }}
      onChange={value => { setModel(value); setChanges(count => count + 1); }} />
    <pre data-testid="effects">{effects.join("\n")}</pre>
  </main>;
}
document.documentElement.dataset.colorScheme = "light";
createRoot(document.getElementById("root")!).render(<Fixture />);
