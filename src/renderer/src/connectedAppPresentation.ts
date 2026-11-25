import type { McpRegistrySummary, McpServerSummary, OmniApi } from "../../shared/types";

/** A successful library stage only invalidates readers of saved connection metadata. */
export const MCP_LIBRARY_CHANGED_EVENT = "omni:mcp-library-changed";

/** Fix the draft identity before submission so a retry never creates a new app. */
export function availableConnectionId(base: string, servers: readonly Pick<McpServerSummary, "id">[]): string {
  const ids = new Set(servers.map(server => server.id));
  if (!ids.has(base)) return base;
  for (let suffix = 2; ; suffix++) { const candidate = `${base}-${suffix}`; if (!ids.has(candidate)) return candidate; }
}

/** Account authorization, saved credentials and live transport are distinct. */
export function connectedAppStatus(server: McpServerSummary): string {
  if (!server.effectiveEnabled) return "Off";
  if (server.authentication?.state === "authorizing") return "Waiting for account sign-in";
  if (server.authentication?.state === "required") return "Account sign-in needed";
  if (server.authentication?.state === "error") return "Account sign-in needs attention";
  if (server.connected) return server.authentication?.state === "authorized" ? "Connected · account linked" : "Connected";
  if (server.authentication?.state === "authorized") return "Account linked · reconnect needed";
  if (server.error) return "Connection needs attention";
  return server.credentialConfigured ? "Credentials saved · not connected" : "Not connected";
}

export function connectedAppCapabilities(server: McpServerSummary): string[] {
  const names: Record<string, string> = { tools: "Tools", resources: "Files and resources", prompts: "Prompts", completions: "Completions", logging: "Diagnostics", tasks: "Background tasks" };
  return Object.keys(server.capabilities ?? {}).flatMap(key => Object.hasOwn(names, key) && server.capabilities![key] &&
    typeof server.capabilities![key] === "object" && !Array.isArray(server.capabilities![key]) ? [names[key]!] : []);
}

export function checkedConnectedAppRegistry(brainId: string, value: McpRegistrySummary): McpRegistrySummary {
  if (!value || typeof value.enabled !== "boolean" || typeof value.instanceEnabled !== "boolean" || !Array.isArray(value.servers) ||
      value.servers.some(server => server.brainId !== brainId || typeof server.id !== "string" || !Array.isArray(server.tools) ||
        typeof server.connected !== "boolean" || typeof server.effectiveEnabled !== "boolean") ||
      new Set(value.servers.map(server => server.id)).size !== value.servers.length)
    throw new Error("Connected-app status returned a different or invalid instance.");
  return value;
}

/** One metadata read at a time. Never reconnects, signs in, or calls a tool. */
export function observeConnectedAppRegistry(brainId: string, api: Pick<OmniApi["mcp"], "registry" | "onCapabilityEvent">,
  onRegistry: (value: McpRegistrySummary) => void, onError: (error: unknown) => void) {
  let active = true, pending = false, dirty = false;
  const refresh = async () => {
    if (!active) return;
    if (pending) { dirty = true; return; }
    pending = true;
    try {
      do {
        dirty = false;
        try {
          const value = checkedConnectedAppRegistry(brainId, await api.registry(brainId));
          if (active && !dirty) onRegistry(value);
        } catch (error) { if (active) onError(error); }
      } while (active && dirty);
    } finally { pending = false; }
  };
  const unsubscribe = api.onCapabilityEvent(event => { if (active && event.brainId === brainId) void refresh(); });
  void refresh();
  return { refresh, close() { active = false; unsubscribe(); } };
}
