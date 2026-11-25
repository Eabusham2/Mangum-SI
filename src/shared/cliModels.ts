/** Installed official CLIs retain their own credentials and authentication. */
export const CLI_MODEL_PROVIDERS = ["claude-cli", "codex-cli", "opencode-cli"] as const;
export type CliModelProvider = typeof CLI_MODEL_PROVIDERS[number];
export function isCliModelProvider(value: unknown): value is CliModelProvider {
  return CLI_MODEL_PROVIDERS.includes(value as CliModelProvider);
}
export interface CliModelAuthStatus {
  provider: CliModelProvider;
  installed: boolean;
  authenticated: boolean;
  authMethod: "none" | "claude.ai" | "chatgpt" | "api_key" | "other";
  accountLabel?: string;
  detail: string;
  credentialsOwnedByCli: true;
}
export interface CliModelLoginRequest {
  provider: CliModelProvider;
  method?: "browser" | "device";
  /** Explicit local executable path, or the provider's allowlisted PATH name. */
  executable?: string;
  localResidentBytes?: number;
}
export interface CliModelLoginProgress {
  provider: CliModelProvider;
  state: "starting" | "waiting" | "complete";
  message: string;
  authUrl?: string;
  verificationUrl?: string;
  userCode?: string;
}
export interface CliModelClientRequest {
  provider: CliModelProvider;
  model: string;
  text: string;
  maxOutputTokens: number;
  executable?: string;
  localResidentBytes?: number;
  /** A JSON proposal only. Omni's parent dispatcher owns every tool effect. */
  outputSchema?: Record<string, unknown>;
}
export interface CliModelClientResult { text: string; providerRequestId?: string; finishReason?: string }
export type CliModelDeltaHandler = (delta: string) => void | Promise<void>;
export type CliModelLoginProgressHandler = (progress: CliModelLoginProgress) => void | Promise<void>;
export interface CliModelApi {
  status(provider: CliModelProvider, executable?: string): Promise<CliModelAuthStatus>;
  login(request: CliModelLoginRequest): Promise<CliModelAuthStatus>;
  cancel(provider: CliModelProvider): Promise<void>;
  onProgress?(listener: (progress: CliModelLoginProgress) => void): () => void;
}
export const CLI_MODEL_DOCUMENTATION = {
  "codex-cli": "https://developers.openai.com/codex/app-server/",
  "claude-cli": "https://code.claude.com/docs/en/cli-reference",
  "opencode-cli": "https://opencode.ai/docs/cli/commands/",
  opencodePermissions: "https://opencode.ai/docs/permissions/",
  claudeAuthentication: "https://code.claude.com/docs/en/legal-and-compliance"
} as const;
