/** Connection presets describe protocols, not installed engines or downloaded models. */
export const MODEL_PROVIDERS = [
  { id: "openai", label: "OpenAI", kind: "api", protocol: "responses", endpointMode: "fixed", defaultEndpoint: "https://api.openai.com/v1", key: "required", teacher: true },
  { id: "anthropic", label: "Anthropic", kind: "api", protocol: "anthropic", endpointMode: "fixed", defaultEndpoint: "https://api.anthropic.com/v1", key: "required", teacher: true },
  { id: "gemini", label: "Gemini", kind: "api", protocol: "gemini", endpointMode: "fixed", defaultEndpoint: "https://generativelanguage.googleapis.com/v1beta", key: "required", teacher: true },
  { id: "openrouter", label: "OpenRouter", kind: "api", protocol: "chat-completions", endpointMode: "fixed", defaultEndpoint: "https://openrouter.ai/api/v1", key: "required", teacher: true },
  { id: "openuncensored", label: "OpenUncensored", kind: "api", protocol: "chat-completions", endpointMode: "fixed", defaultEndpoint: "https://api.openuncensored.com/v1", key: "required", teacher: true },
  { id: "groq", label: "Groq (online LPU)", kind: "api", protocol: "chat-completions", endpointMode: "fixed", defaultEndpoint: "https://api.groq.com/openai/v1", key: "required", teacher: false },
  { id: "zai", label: "Z.ai (GLM)", kind: "api", protocol: "chat-completions", endpointMode: "fixed", defaultEndpoint: "https://api.z.ai/api/paas/v4", key: "required", teacher: true },
  { id: "ollama", label: "Ollama (local server)", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:11434/v1", key: "none", teacher: true },
  { id: "mlx-lm", label: "MLX LM (Qwen and other MLX models)", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8080/v1", key: "optional", teacher: true },
  { id: "lm-studio", label: "LM Studio", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:1234/v1", key: "optional", teacher: true },
  { id: "omlx", label: "oMLX", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8000/v1", key: "optional", teacher: true },
  { id: "tensorfold", label: "TensorFold", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8080/v1", key: "optional", teacher: true },
  { id: "prismml", label: "PrismML / Bonsai compatible server", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8080/v1", key: "optional", teacher: true },
  { id: "bitnet", label: "BitNet compatible server", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8080/v1", key: "optional", teacher: true },
  { id: "llama-cpp", label: "llama.cpp", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8080/v1", key: "optional", teacher: true },
  { id: "vllm", label: "vLLM", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8000/v1", key: "optional", teacher: true },
  { id: "localai", label: "LocalAI", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8080/v1", key: "optional", teacher: true },
  { id: "sglang", label: "SGLang", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:30000/v1", key: "optional", teacher: true },
  { id: "openai-compatible-local", label: "Other local compatible server", kind: "local", protocol: "chat-completions", endpointMode: "loopback", defaultEndpoint: "http://127.0.0.1:8080/v1", key: "optional", teacher: true },
  { id: "openai-compatible-remote", label: "Custom HTTPS compatible API", kind: "api", protocol: "chat-completions", endpointMode: "public-https", key: "optional", teacher: true },
  { id: "claude-cli", label: "Claude CLI (own sign-in)", kind: "cli", protocol: "cli", endpointMode: "none", key: "cli", teacher: false },
  { id: "codex-cli", label: "Codex CLI (own sign-in)", kind: "cli", protocol: "cli", endpointMode: "none", key: "cli", teacher: false },
  { id: "opencode-cli", label: "OpenCode (own sign-in)", kind: "cli", protocol: "cli", endpointMode: "none", key: "cli", teacher: false }
] as const;
export type ModelProviderId = typeof MODEL_PROVIDERS[number]["id"];
export type HttpModelProviderId = Extract<typeof MODEL_PROVIDERS[number], { kind: "api" | "local" }>["id"];
export type CliModelProviderId = Extract<typeof MODEL_PROVIDERS[number], { kind: "cli" }>["id"];
export type TeacherModelProviderId = Extract<typeof MODEL_PROVIDERS[number], { teacher: true }>["id"];
export interface ModelProviderDefinition {
  id: ModelProviderId; label: string; kind: "api" | "local" | "cli";
  protocol: "responses" | "anthropic" | "gemini" | "chat-completions" | "cli";
  endpointMode: "fixed" | "loopback" | "public-https" | "none"; defaultEndpoint?: string;
  key: "required" | "optional" | "none" | "cli"; teacher: boolean;
}
const REGISTRY = new Map<string, ModelProviderDefinition>(MODEL_PROVIDERS.map(provider => [provider.id, provider]));
export function modelProvider(value: unknown): ModelProviderDefinition {
  const provider = typeof value === "string" ? REGISTRY.get(value) : undefined;
  if (!provider) throw new Error("Unsupported model connection provider.");
  return provider;
}
export function isModelProvider(value: unknown): value is ModelProviderId { return typeof value === "string" && REGISTRY.has(value); }
export function isLocalModelProvider(value: unknown): boolean { return isModelProvider(value) && modelProvider(value).kind === "local"; }
export function isCliModelProvider(value: unknown): value is CliModelProviderId { return isModelProvider(value) && modelProvider(value).kind === "cli"; }
export function providerEndpointConfigurable(value: unknown): boolean {
  return isModelProvider(value) && ["loopback", "public-https"].includes(modelProvider(value).endpointMode);
}
export function providerSupportsModelDiscovery(value: ModelProviderId): boolean {
  return !isCliModelProvider(value) && value !== "zai";
}
export function modelProviderModelId(providerId: ModelProviderId, value: unknown): string {
  if (typeof value !== "string" || !value || value.trim() !== value || /[\0\r\n]/.test(value)) throw new Error("Enter an exact model identifier from this connection.");
  if (/\bou-[A-Za-z0-9_-]{12,}\b/.test(value)) throw new Error("Enter a model identifier, not an API credential.");
  const opaqueLocal = modelProvider(providerId).kind === "local" && providerId !== "ollama";
  if (opaqueLocal ? value.length > 2048 : !/^[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}$/.test(value)) throw new Error("Invalid model identifier for this provider.");
  return value;
}
/** Syntactic scope validation. Custom HTTPS requests also perform Main's DNS/network check before sending. */
export function modelProviderEndpoint(providerId: ModelProviderId, value?: unknown): string | undefined {
  const provider = modelProvider(providerId);
  if (provider.endpointMode === "none") {
    if (value !== undefined) throw new Error("CLI connections do not accept an HTTP endpoint.");
    return undefined;
  }
  if (provider.endpointMode === "fixed") {
    if (value !== undefined) throw new Error("This provider uses its fixed official endpoint.");
    return provider.defaultEndpoint;
  }
  const raw = value === undefined || value === "" ? provider.defaultEndpoint : value;
  if (typeof raw !== "string" || !raw || raw.length > 2048) throw new Error("Enter the model server's explicit API base URL.");
  let url: URL; try { url = new URL(raw); } catch { throw new Error("Enter a valid model API base URL."); }
  if (url.username || url.password || url.search || url.hash) throw new Error("Model API URLs cannot contain embedded credentials, query parameters or fragments.");
  const host = url.hostname.toLowerCase(), loopback = ["localhost", "127.0.0.1", "[::1]", "::1"].includes(host);
  if (provider.endpointMode === "loopback" && (!loopback || !["http:", "https:"].includes(url.protocol)))
    throw new Error("Local model connections require an explicit loopback HTTP(S) endpoint.");
  if (provider.endpointMode === "public-https" && (url.protocol !== "https:" || loopback || host.endsWith(".localhost") || host.endsWith(".local")))
    throw new Error("Custom remote model connections require an explicit public HTTPS endpoint.");
  const path = url.pathname.replace(/\/+$/, "");
  if (/\/(?:chat\/completions|responses|models)$/.test(path)) throw new Error("Enter the API base URL, not its chat/completions, responses or models route.");
  url.pathname = path || "/v1";
  return url.toString().replace(/\/$/, "");
}
export function providerCredentialEndpoint(providerId: ModelProviderId, endpoint?: unknown): string | undefined {
  return providerEndpointConfigurable(providerId) ? modelProviderEndpoint(providerId, endpoint) : undefined;
}
