import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ExternalAdviceModelPicker } from "../src/renderer/src/ExternalAdviceModelPicker";
import { SavedModelCatalog, savedCatalogRequestIsCurrent, savedModelPageForScope, savedModelProvenance } from "../src/renderer/src/SavedModelCatalog";
import type { ModelCatalogApi, ModelCatalogPage, ModelCatalogScope } from "../src/shared/modelCatalog";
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
