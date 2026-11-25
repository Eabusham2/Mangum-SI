/** Explicitly enabled, installation-local full application code. Not a sandbox. */
export interface PluginApplicationModuleDefinition {
  id: string;
  title: string;
  description: string;
  language: "javascript";
  source: string;
  settingsSchema?: Record<string, unknown>;
  defaults?: Record<string, unknown>;
}
export interface PluginApplicationSelection {
  moduleId: string;
  enabled: boolean;
  values: Record<string, unknown>;
}
export interface PluginApplicationSnapshot {
  pluginId: string;
  contentSha256: string;
  revision: number;
  selections: PluginApplicationSelection[];
  effective: boolean;
  detail?: string;
  /** Present only for an unreadable owned settings file; no private contents. */
  recoveryToken?: string;
}
export interface PluginApplicationConfigureRequest {
  pluginId: string;
  contentSha256: string;
  expectedRevision: number;
  selections: PluginApplicationSelection[];
}
export interface PluginApplicationInvokeRequest {
  pluginId: string;
  contentSha256: string;
  moduleId: string;
  action: string;
  args?: Record<string, unknown>;
}
export interface PluginApplicationApi {
  inspect(pluginId: string, contentSha256: string): Promise<PluginApplicationSnapshot>;
  configure(request: PluginApplicationConfigureRequest): Promise<PluginApplicationSnapshot>;
  invoke(request: PluginApplicationInvokeRequest): Promise<unknown>;
  revoke(pluginId: string, contentSha256: string, expectedRevision: number): Promise<PluginApplicationSnapshot>;
  reset?(request: { expectedRecoveryToken: string }): Promise<{ backupPath: string }>;
}
