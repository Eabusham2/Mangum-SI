/** Explicitly trusted native AI-worker code, separate from isolated JavaScript UI modules. */
export interface PluginBackendModuleDefinition {
  id: string; title: string; description: string;
  language: "python";
  source: string;
  /** JSON Schema object for arbitrary module-owned configuration, including UI tickboxes. */
  settingsSchema: Record<string, unknown>;
  defaults: Record<string, unknown>;
}
export interface PluginBackendSelection {
  moduleId: string; enabled: boolean; values: Record<string, unknown>;
}
export interface PluginBackendSnapshot {
  brainId: string; pluginId: string; contentSha256: string; revision: number;
  selections: PluginBackendSelection[];
  /** @deprecated Compatibility alias for whether any module is selected. No separate approval is required. */
  nativeCodeApproved: boolean;
  /** @deprecated Always false; use selections and effective for module enablement. */
  nativeCodeApprovalRequired: boolean;
  effective: boolean;
  detail?: string;
}
export interface PluginBackendConfigureRequest {
  brainId: string; pluginId: string; contentSha256: string; expectedRevision: number;
  selections: PluginBackendSelection[];
  /** @deprecated Accepted but ignored for older callers. Module selections control enablement. */
  approveNativeCode?: boolean;
}
export interface PluginBackendApi {
  inspect(brainId: string, pluginId: string, contentSha256: string): Promise<PluginBackendSnapshot>;
  configure(request: PluginBackendConfigureRequest): Promise<PluginBackendSnapshot>;
  revoke(brainId: string, pluginId: string, contentSha256: string, expectedRevision: number): Promise<PluginBackendSnapshot>;
}
export interface PluginBackendDescriptor {
  pluginId: string; contentSha256: string; moduleId: string; sourceSha256: string;
  catalogRevision: number; instanceRevision: number; configurationRevision: number;
  language: "python"; source: string; settings: Record<string, unknown>;
}
export interface PluginBackendEnvelope {
  format: "omni-trusted-backend-extensions"; version: 1;
  brainId: string; descriptors: PluginBackendDescriptor[];
  /** Exact host canonical UTF-8 payload; avoids cross-language number-rendering drift. */
  canonicalJson: string;
  sha256: string;
}
