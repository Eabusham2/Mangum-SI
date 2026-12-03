import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ExternalAdvicePanel, adviceAgentSettingsSaved } from "../src/renderer/src/ExternalAdvicePanel";
import { GroqOnlineControls } from "../src/renderer/src/RemoteHostingControls";
import {
  modelCatalogId,
  normalizeModelCatalogScope,
  type ModelCatalogApi,
  type ModelCatalogPage,
  type ModelCatalogScope
} from "../src/shared/modelCatalog";
import {
  ApiTeacherModelPicker,
  ApiTeacherExcludedModels,
  modelDiscoveryExclusions,
  modelChoicePage,
  modelDiscoveryIds,
  modelDiscoveryRequestIsCurrent
} from "../src/renderer/src/ApiTeacherModelPicker";
import type { ApiTeacherModelDiscoveryResult, OmniApi } from "../src/shared/types";
import { ExternalAdviceModelPicker, adviceDiscoveryIds } from "../src/renderer/src/ExternalAdviceModelPicker";
import type {
  ExternalAdviceChannelConfiguration,
  ExternalAdviceModelDiscoveryResult,
  ExternalAdviceSettings
} from "../src/shared/externalAdvice";
import { CliModelConnectionControls } from "../src/renderer/src/CliModelConnectionControls";
import { SavedModelCatalog, savedCatalogRequestIsCurrent, savedModelPageForScope, savedModelProvenance } from "../src/renderer/src/SavedModelCatalog";

describe("provider-specific connection and discovery controls", () => {
  it("shows explicit Ollama alongside OpenRouter and keeps local model inventory keyless without invoking API while rendering", () => {
    const advice = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} onClose={() => undefined} />);
    expect(advice).toContain('value="ollama"'); expect(advice).toContain("Ollama (local server)"); expect(advice).toContain('value="openrouter"');
    const api = new Proxy({}, { get: () => { throw new Error("SSR invoked a provider"); } }) as OmniApi["teacher"];
    // Configured means a valid selected connection, not the presence of a key.
    const picker = renderToStaticMarkup(<ApiTeacherModelPicker provider="ollama" model="local:latest" configured credentialEpoch={0} api={api} onChange={() => { throw new Error("manual choice changed"); }} />);
    expect(picker).toContain('value="local:latest"'); expect(picker).toContain("Refresh model list"); expect(picker).toContain("no key or automatic model pull");
    expect(picker).not.toContain("Add your provider key");
  });

  it("shows Groq online in the existing advice UI without implying brain hosting or adding memory", () => {
    const advice = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} initialProvider="groq" onClose={() => undefined} />);
    expect(advice).toContain('value="groq" selected=""');
    expect(advice).toContain("Groq (online LPU)");
    expect(advice).toContain("does not host or replace this brain");
    const embedded = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} initialProvider="groq" embedded onClose={() => undefined} />);
    expect(embedded).toContain("external-advice-panel--embedded");
    expect(embedded).not.toContain("does not host or replace this brain");
    const online = renderToStaticMarkup(<GroqOnlineControls />);
    expect(online).toContain("Groq online · optional assistant"); expect(online).not.toContain("<details open");
    expect(online).toContain("Model connections"); expect(online).not.toContain("Create or select a brain first");
    expect(online).toContain("does not run this brain or add RAM/VRAM");
    expect(online).not.toContain("external-advice-panel__body");
    expect(normalizeModelCatalogScope({ owner: "advice", brainId: "one", channel: "assistant", provider: "groq" }).provider).toBe("groq");
    expect(() => normalizeModelCatalogScope({ owner: "teacher", provider: "groq" })).toThrow(/not the teacher/);
    expect(() => modelCatalogId("gsk_fixture_secret_123456")).toThrow(/credential/);
  });

  it("binds a Groq model list to the fixed hosted endpoint and exact channel revisions", () => {
    const configuration: ExternalAdviceChannelConfiguration = { enabled: false, provider: "groq", model: "", maxOutputTokens: 50,
      context: { includeTask: false, includeActivity: false, maxCharacters: 0 } };
    const expected = { brainId: "one", channel: "assistant" as const, requestId: "catalog", settingsRevision: 2, credentialRevision: 3, configuration };
    const result: ExternalAdviceModelDiscoveryResult = { format: "omni-api-teacher-model-discovery", version: 1,
      brainId: "one", channel: "assistant", requestId: "catalog", settingsRevision: 2, credentialRevision: 3,
      provider: "groq", sourceEndpoint: "https://api.groq.com/openai/v1/models", discoveredAt: "2026-11-07T00:00:00Z",
      pageCount: 1, complete: true, generationCompatibilityVerified: false, models: [{ provider: "groq", id: "explicit-model" }] };
    expect(adviceDiscoveryIds(result, expected)).toEqual(["explicit-model"]);
    expect(() => adviceDiscoveryIds({ ...result, sourceEndpoint: "https://elsewhere.invalid/models" }, expected)).toThrow(/another provider endpoint/);
  });

  it("keeps every excluded cloud ID/reason inspectable with bounded visible rows instead of silent truncation", () => {
    const rows = Array.from({ length: 205 }, (_, index) => ({ id: `model-${index}:cloud`, reason: "Separate cloud consent is required." }));
    const result = { excludedModels: rows, excludedModelCount: 205 } as ApiTeacherModelDiscoveryResult;
    expect(modelDiscoveryExclusions(result)).toHaveLength(205);
    expect(() => modelDiscoveryExclusions({ ...result, excludedModelCount: 1 })).toThrow(/inconsistent/);
    const html = renderToStaticMarkup(<ApiTeacherExcludedModels rows={rows} />);
    expect(html).toContain("205 models require separate cloud consent"); expect(html.match(/<li>/g)).toHaveLength(100);
    expect(html).toContain("More excluded models"); expect(html).toContain("model-0:cloud");
  });

  it("advice model catalog refuses wrong owner/channel/revision/key/endpoint and renders explicit-click-only controls", () => {
    const configuration: ExternalAdviceChannelConfiguration = { enabled: false, provider: "ollama", model: "local:latest", endpoint: "http://127.0.0.1:19999/v1",
      maxOutputTokens: 50, context: { includeTask: false, includeActivity: false, maxCharacters: 0 } };
    const expected = { brainId: "one", channel: "assistant" as const, requestId: "catalog", settingsRevision: 2, credentialRevision: 0, configuration };
    const result: ExternalAdviceModelDiscoveryResult = { format: "omni-api-teacher-model-discovery", version: 1, brainId: "one", channel: "assistant",
      requestId: "catalog", settingsRevision: 2, credentialRevision: 0, provider: "ollama", endpoint: configuration.endpoint,
      sourceEndpoint: "http://127.0.0.1:19999/api/tags", discoveredAt: "2026-10-15T00:00:00.000Z", pageCount: 1,
      complete: true, generationCompatibilityVerified: false, models: [{ provider: "ollama", id: "local:latest" }] };
    expect(adviceDiscoveryIds(result, expected)).toEqual(["local:latest"]);
    for (const changed of [{ brainId: "other" }, { channel: "reviewer" }, { settingsRevision: 3 }, { credentialRevision: 1 },
      { endpoint: "http://127.0.0.1:11434/v1" }, { sourceEndpoint: "https://untrusted.invalid/api/tags" }, { provider: "openrouter" }]) {
      expect(() => adviceDiscoveryIds({ ...result, ...changed } as ExternalAdviceModelDiscoveryResult, expected)).toThrow();
    }
    const api = new Proxy({}, { get: () => { throw new Error("Rendering auto-dispatched metadata"); } });
    const html = renderToStaticMarkup(<ExternalAdviceModelPicker {...expected} model="local:latest" canDiscover={true} api={api as never} onChange={() => { throw new Error("Model changed"); }} />);
    expect(html).toContain("Refresh advice model list"); expect(html).not.toContain("Stop model discovery");
  });
});

describe("existing model connection panel", () => {
  it("offers real provider presets using the retained styles without starting any connection", () => {
    const html = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} onClose={() => {}} />);
    for (const label of ["OpenRouter", "OpenUncensored", "OpenCode", "Z.ai (GLM)", "MLX LM", "LM Studio", "oMLX", "TensorFold", "PrismML", "BitNet", "Custom HTTPS", "Claude CLI", "Codex CLI"]) expect(html).toContain(label);
    expect(html).toContain('class="external-advice-panel"');
    expect(html).not.toContain("Signed in");
  });
  it("shows CLI-owned sign-in and executable controls instead of an API-key form", () => {
    const html = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} initialProvider="codex-cli" onClose={() => {}} />);
    expect(html).toContain("Sign in with ChatGPT / Codex"); expect(html).toContain("CLI executable");
    expect(html).not.toContain("Your provider key"); expect(html).toContain("No API key or account token is copied");
  });
  it("does not run status or login merely by rendering the auth controls", () => {
    const api = { status: vi.fn(), login: vi.fn(), cancel: vi.fn(), onProgress: vi.fn(() => vi.fn()) };
    renderToStaticMarkup(<CliModelConnectionControls provider="claude-cli" api={api} />);
    expect(api.status).not.toHaveBeenCalled(); expect(api.login).not.toHaveBeenCalled();
  });
  it("keeps OpenCode in the same helper settings without borrowing another CLI's sign-in", () => {
    const html = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} initialProvider="opencode-cli" onClose={() => {}} />);
    expect(html).toContain('placeholder="opencode"');
    expect(html).toContain("CLI executable"); expect(html).toContain("Host response budget hint");
    expect(html).not.toContain("Your provider key");
    expect(html).not.toContain("Sign in with Claude"); expect(html).not.toContain("Sign in with ChatGPT / Codex");
  });
  it("keeps task execution and activation inside the brain, not the app-wide connection form", () => {
    const global = renderToStaticMarkup(<ExternalAdvicePanel hidden={false} onClose={() => {}} />);
    expect(global).toContain("Shared across the app"); expect(global).toContain("Provider");
    for (const text of ["Run as agent", "Ask the separate assistant", "Assistant history", "Enable assistant for this brain"]) expect(global).not.toContain(text);
    const brain = renderToStaticMarkup(<ExternalAdvicePanel brainId="one" hidden={false} onClose={() => {}} />);
    expect(brain).toContain("Enable assistant for this brain"); expect(brain).toContain("Run as agent");
    expect(brain).toContain("Model connections");
    for (const text of ["CLI executable", "API key", "Make this connection available", "Your provider key", "Provider<select"]) expect(brain).not.toContain(text);
    expect(global).not.toContain("Parent context for this agent");
    expect(brain).toMatch(/value="none" selected="">Do not share/);
    expect(brain).toContain('value="rolling"'); expect(brain).toContain('value="truncate-middle"');
  });
  it("requires exactly saved enabled settings and device authority before wrapping a helper into an agent", () => {
    const config: ExternalAdviceChannelConfiguration = { enabled: true, provider: "lm-studio", model: "Qwen", maxOutputTokens: 64,
      endpoint: "http://127.0.0.1:1234/v1", context: { includeTask: true, includeActivity: true, maxCharacters: 1000 } };
    const settings = { assistant: config, reviewer: config, deviceAuthority: { assistant: true, reviewer: false } } as unknown as ExternalAdviceSettings;
    expect(adviceAgentSettingsSaved(settings, "assistant", config)).toBe(true);
    expect(adviceAgentSettingsSaved(settings, "reviewer", config)).toBe(false);
    expect(adviceAgentSettingsSaved(settings, "assistant", { ...config, endpoint: "http://127.0.0.1:9999/v1" })).toBe(false);
    expect(adviceAgentSettingsSaved(settings, "assistant", { ...config, enabled: false })).toBe(false);
  });
});

const result: ApiTeacherModelDiscoveryResult = { format: "omni-api-teacher-model-discovery", version: 1, provider: "openai", requestId: "request-a", sourceEndpoint: "https://api.openai.com/v1/models", discoveredAt: "2026-10-13T00:00:00Z", pageCount: 1, complete: true, generationCompatibilityVerified: false, models: [{ provider: "openai", id: "synthetic-b" }, { provider: "openai", id: "synthetic-a" }, { provider: "openai", id: "synthetic-a" }] };
describe("provider model picker keeps manual choice and exact request ownership", () => {
  it("keeps local absolute model paths while hosted model IDs retain their previous validation", () => {
    const path = "/Users/example/Models/Qwen Local";
    const local = { ...result, provider: "mlx-lm" as const, models: [{ provider: "mlx-lm" as const, id: path }] };
    expect(modelDiscoveryIds(local, "mlx-lm", "request-a")).toEqual([path]);
    expect(() => modelDiscoveryIds({ ...result, models: [{ provider: "openai", id: path }] }, "openai", "request-a")).toThrow();
  });
  it("lists only complete exact-owner models and never treats listing as compatibility verification", () => {
    expect(modelDiscoveryIds(result, "openai", "request-a")).toEqual(["synthetic-a", "synthetic-b"]);
    for (const changed of [{ ...result, provider: "gemini" }, { ...result, requestId: "other" }, { ...result, complete: false }, { ...result, generationCompatibilityVerified: true }]) expect(() => modelDiscoveryIds(changed as ApiTeacherModelDiscoveryResult, "openai", "request-a")).toThrow();
  });
  it("rejects cross-provider or invalid model entries rather than silently substituting a different choice", () => {
    for (const model of [{ provider: "gemini", id: "synthetic-a" }, { provider: "openai", id: "<script>" }]) expect(() => modelDiscoveryIds({ ...result, models: [model] } as ApiTeacherModelDiscoveryResult, "openai", "request-a")).toThrow();
  });
  it("renders the exact manual value while unconfigured without requesting, creating, saving or exposing any key", () => {
    const api = new Proxy({}, { get: () => { throw new Error("Unexpected API operation"); } }) as OmniApi["teacher"];
    const html = renderToStaticMarkup(<ApiTeacherModelPicker provider="openai" model="my-manual-model" configured={false} credentialEpoch={0} api={api} onChange={() => { throw new Error("Model changed without user action"); }} />);
    expect(html).toContain('value="my-manual-model"'); expect(html).toContain("Add your provider key"); expect(html).not.toContain("Refresh model list"); expect(html).not.toContain("password");
  });
  it("windows the explicit chooser without a total-model ceiling and searches the full returned catalog", () => {
    const ids = Array.from({ length: 205 }, (_, index) => `synthetic-${String(index).padStart(3, "0")}`);
    expect(modelChoicePage(ids, "", 0)).toMatchObject({ total: 205, start: 0 }); expect(modelChoicePage(ids, "", 0).ids).toHaveLength(100);
    expect(modelChoicePage(ids, "", 2).ids).toEqual(ids.slice(200));
    expect(modelChoicePage(ids, "SYNTHETIC-204", 99)).toEqual({ ids: ["synthetic-204"], total: 1, start: 0 });
  });
  it("retires a late Stop reply once a later request owns the same mounted picker", () => {
    const owner = {}, nextOwner = {};
    expect(modelDiscoveryRequestIsCurrent(owner, owner, "request-a", "request-a")).toBe(true);
    // A settled first discovery can be refreshed while its Stop transport is
    // still finishing. Its late status/error/finally must not change request-b.
    expect(modelDiscoveryRequestIsCurrent(owner, owner, "request-b", "request-a")).toBe(false);
    expect(modelDiscoveryRequestIsCurrent(owner, owner, undefined, "request-a")).toBe(false);
    expect(modelDiscoveryRequestIsCurrent(nextOwner, owner, "request-a", "request-a")).toBe(false);
    expect(modelDiscoveryRequestIsCurrent(null, owner, "request-a", "request-a")).toBe(false);
  });
});

const scope: ModelCatalogScope = { owner: "advice", brainId: "owner-a", channel: "assistant", provider: "openai-compatible-local", endpoint: "http://127.0.0.1:8080/custom/v1" };
const page = (): ModelCatalogPage => ({ format: "omni-model-catalog", version: 1, scope, revision: 1, total: 1,
  entries: [{ id: "local-fixture", origin: "user", savedByUser: true, revision: 1, createdAt: "2026-10-20T00:00:00Z", updatedAt: "2026-10-20T00:00:00Z", observations: [], observationsTruncated: false }],
  source: "device-saved-catalog", currentAvailabilityVerified: false, generationCompatibilityVerified: false });
describe("saved model choices are scoped, explicit and not fake provider discovery", () => {
  it("offers the generic draft endpoint catalog without a dummy saved model or provider call", () => {
    const api = { page: vi.fn(), save: vi.fn(), remove: vi.fn(), import: vi.fn(), export: vi.fn() } as ModelCatalogApi;
    const change = vi.fn();
    const html = renderToStaticMarkup(<ExternalAdviceModelPicker brainId="owner-a" channel="assistant" settingsRevision={1} credentialRevision={0}
      configuration={{ enabled: false, provider: "openai", model: "", maxOutputTokens: 20, context: { includeTask: false, includeActivity: false, maxCharacters: 0 } }}
      catalogConfiguration={{ enabled: false, provider: "openai-compatible-local", endpoint: scope.endpoint, model: "", maxOutputTokens: 20, context: { includeTask: false, includeActivity: false, maxCharacters: 0 } }}
      model="" canDiscover={false} catalogApi={api} onChange={change} />);
    expect(html).toContain("Saved model catalog"); expect(html).toContain("Save the provider/endpoint settings");
    expect(html).toContain("Refresh advice model list"); expect(html).toContain("disabled"); expect(api.page).not.toHaveBeenCalled(); expect(change).not.toHaveBeenCalled();
  });
  it("rejects another brain/channel/endpoint page or availability claim", () => {
    expect(savedModelPageForScope(page(), scope)).toMatchObject({ total: 1 });
    for (const value of [{ ...page(), scope: { ...scope, brainId: "owner-b" } }, { ...page(), scope: { ...scope, channel: "reviewer" } },
      { ...page(), scope: { ...scope, endpoint: "http://127.0.0.1:8081/custom/v1" } }, { ...page(), currentAvailabilityVerified: true }]) {
      expect(() => savedModelPageForScope(value as ModelCatalogPage, scope)).toThrow();
    }
  });
  it("retires late read, edit, file and export callbacks across owner changes", () => {
    const owner = {}, next = {};
    expect(savedCatalogRequestIsCurrent(owner, owner, 1, 1)).toBe(true);
    expect(savedCatalogRequestIsCurrent(next, owner, 1, 1)).toBe(false);
    expect(savedCatalogRequestIsCurrent(owner, owner, 2, 1)).toBe(false);
    expect(savedCatalogRequestIsCurrent(null, owner, 1, 1)).toBe(false);
  });
  it("separates user/imported/provider history and makes no operation on static render", () => {
    expect(savedModelProvenance(page().entries[0]!)).toBe("User-saved model ID · availability not checked");
    expect(savedModelProvenance({ ...page().entries[0]!, observations: [{ kind: "imported-observation", discoveredAt: "2026-10-20T00:00:00Z", recordedAt: "2026-10-20T00:00:00Z", sourceEndpoint: "https://api.openai.com/v1/models", requestId: "imported", generationCompatibilityVerified: false }] })).toContain("not independently verified");
    const api = new Proxy({}, { get: () => { throw new Error("No operation during static rendering"); } }) as ModelCatalogApi;
    expect(renderToStaticMarkup(<SavedModelCatalog scope={scope} model="unchanged" api={api} onChange={() => { throw new Error("Auto-selection"); }} />)).toContain("not a current availability");
  });
});
