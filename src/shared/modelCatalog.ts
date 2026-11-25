import type { ExternalAdviceChannel, ExternalAdviceProvider } from "./externalAdvice";
import { isModelProvider, modelProvider, modelProviderEndpoint, modelProviderModelId, providerEndpointConfigurable } from "./modelProviders";

export const MODEL_CATALOG_FORMAT = "omni-model-catalog";
export const MODEL_CATALOG_IMPORT_FORMAT = "omni-model-catalog-export";
export const MODEL_CATALOG_PAGE_SIZE = 100;
export const MODEL_CATALOG_TRANSFER_BYTES = 16 * 1024 * 1024;
export type ModelCatalogScope = {
  provider: ExternalAdviceProvider;
  endpoint?: string;
} & ({ owner: "teacher" } | { owner: "advice"; brainId: string; channel: ExternalAdviceChannel }
  | { owner: "connections"; channel: ExternalAdviceChannel });

export interface ModelCatalogObservation {
  kind: "provider-observed" | "imported-observation";
  discoveredAt: string;
  recordedAt: string;
  sourceEndpoint: string;
  requestId: string;
  generationCompatibilityVerified: false;
}
export interface ModelCatalogEntry {
  id: string;
  label?: string;
  origin: "user" | "provider-observed" | "imported";
  savedByUser: boolean;
  revision: number;
  createdAt: string;
  updatedAt: string;
  observations: ModelCatalogObservation[];
  /** Old observations are bounded; IDs are not silently capped in a returned page. */
  observationsTruncated: boolean;
}
export interface ModelCatalogPageQuery { after?: string; filter?: string; limit?: number; expectedRevision?: number }
export interface ModelCatalogPage {
  format: typeof MODEL_CATALOG_FORMAT;
  version: 1;
  scope: ModelCatalogScope;
  revision: number;
  entries: ModelCatalogEntry[];
  total: number;
  nextAfter?: string;
  source: "device-saved-catalog";
  currentAvailabilityVerified: false;
  generationCompatibilityVerified: false;
}
export interface ModelCatalogSave {
  scope: ModelCatalogScope;
  expectedRevision: number;
  id: string;
  label?: string;
  /** Renaming a model ID never moves a provider observation onto another ID. */
  previousId?: string;
}
export interface ModelCatalogRemove { scope: ModelCatalogScope; expectedRevision: number; id: string }
export interface ModelCatalogImport { scope: ModelCatalogScope; expectedRevision: number; contents: string; mode: "merge" | "replace" }
export interface ModelCatalogExport { scope: ModelCatalogScope; expectedRevision: number }
export interface ModelCatalogMutation { scope: ModelCatalogScope; revision: number; changed: number; source: "device-saved-catalog"; currentAvailabilityVerified: false }
export interface ModelCatalogExportResult { scope: ModelCatalogScope; revision: number; contents: string; models: number; credentialsIncluded: false }
export interface ModelCatalogApi {
  page(scope: ModelCatalogScope, query?: ModelCatalogPageQuery): Promise<ModelCatalogPage>;
  save(request: ModelCatalogSave): Promise<ModelCatalogMutation>;
  remove(request: ModelCatalogRemove): Promise<ModelCatalogMutation>;
  import(request: ModelCatalogImport): Promise<ModelCatalogMutation>;
  export(request: ModelCatalogExport): Promise<ModelCatalogExportResult>;
}

export const MODEL_CATALOG_REMOTE_ENDPOINTS: Readonly<Record<string, string>> = {
  openai: "https://api.openai.com/v1/models",
  anthropic: "https://api.anthropic.com/v1/models",
  gemini: "https://generativelanguage.googleapis.com/v1beta/models",
  openrouter: "https://openrouter.ai/api/v1/models/user",
  openuncensored: "https://api.openuncensored.com/v1/models",
  groq: "https://api.groq.com/openai/v1/models"
};
const secretLike = (value: string): boolean => /(?:\bsk-[A-Za-z0-9_-]{12,}\b|\bAIza[A-Za-z0-9_-]{16,}\b|\bgsk_[A-Za-z0-9_-]{12,}\b|\bou-[A-Za-z0-9_-]{12,}\b|\bBearer\s+|\beyJ[A-Za-z0-9_-]{15,}\.)/.test(value);
export function modelCatalogId(value: unknown, provider?: ExternalAdviceProvider): string {
  if (typeof value !== "string" || secretLike(value)) throw new Error("Enter a model identifier, not a key, URL query, or credential.");
  if (provider) modelProviderModelId(provider, value);
  else if (!/^[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}$/.test(value)) throw new Error("Enter a model identifier, not a key, URL query, or credential.");
  return value;
}
export function modelCatalogLabel(value: unknown): string | undefined {
  if (value === undefined || value === "") return undefined;
  if (typeof value !== "string" || value.length > 160 || /[\r\n\0]/.test(value) || secretLike(value)) throw new Error("A model label must be plain text up to 160 characters, without credentials.");
  return value.trim() || undefined;
}
export function normalizeModelCatalogScope(value: ModelCatalogScope): ModelCatalogScope {
  if (!value || typeof value !== "object" || Array.isArray(value) || !isModelProvider(value.provider) || !["teacher", "advice", "connections"].includes(value.owner) ||
      Object.keys(value).some(key => !["owner", "provider", "endpoint", ...(value.owner === "advice" ? ["brainId", "channel"] : value.owner === "connections" ? ["channel"] : [])].includes(key))) throw new Error("Choose an exact model-catalog owner and provider.");
  if (value.owner === "teacher" && value.provider === "groq") throw new Error("Groq is available for separate advice, not the teacher training backend.");
  if (value.owner === "teacher" && !modelProvider(value.provider).teacher) throw new Error("This connection is available for advice, not a teacher training backend.");
  let endpoint: string | undefined;
  if (value.provider === "ollama" || value.provider === "openai-compatible-local") {
    const input = value.endpoint || (value.provider === "ollama" ? "http://127.0.0.1:11434/v1" : undefined);
    if (typeof input !== "string" || input.length > 2048) throw new Error("Enter the local server endpoint to use its saved model catalog.");
    let url: URL; try { url = new URL(input); } catch { throw new Error("Enter a valid local endpoint for this saved model catalog."); }
    if (!["http:", "https:"].includes(url.protocol) || !["127.0.0.1", "localhost", "[::1]", "::1"].includes(url.hostname.toLowerCase()) ||
        url.username || url.password || url.search || url.hash || value.provider === "ollama" && !["", "/v1"].includes(url.pathname.replace(/\/+$/, ""))) throw new Error("Saved local catalogs require an explicit loopback endpoint without credentials, query or fragment; Ollama uses its base or /v1 interface.");
    url.pathname = value.provider === "ollama" || !url.pathname.replace(/\/+$/, "") ? "/v1" : url.pathname.replace(/\/+$/, "");
    endpoint = url.toString().replace(/\/$/, "");
  } else if (providerEndpointConfigurable(value.provider)) endpoint = modelProviderEndpoint(value.provider, value.endpoint);
  else if (value.endpoint !== undefined) throw new Error("Remote provider model-catalog endpoints are fixed; an arbitrary endpoint is not accepted.");
  const base = { owner: value.owner, provider: value.provider, ...(endpoint ? { endpoint } : {}) };
  if (value.owner === "teacher") return { ...base, owner: "teacher" };
  if (value.owner === "connections") {
    if (!["assistant", "reviewer"].includes(value.channel)) throw new Error("The saved app-wide connection catalog requires its exact channel.");
    return { ...base, owner: "connections", channel: value.channel };
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value.brainId) || !["assistant", "reviewer"].includes(value.channel)) throw new Error("The saved advice catalog requires its exact brain and channel.");
  return { ...base, owner: "advice", brainId: value.brainId, channel: value.channel };
}
export function modelCatalogScopeIdentity(value: ModelCatalogScope): string { return JSON.stringify(normalizeModelCatalogScope(value)); }
