export const MCP_APP_SCHEME = "omni-mcp-app";
export const MCP_APP_EXTENSION = "io.modelcontextprotocol/ui";
export const MCP_APP_MIME = "text/html;profile=mcp-app";
export const MCP_APP_PROTOCOL = "2026-01-26";
export const MCP_APP_DISPLAY_MODES = ["inline", "fullscreen"] as const;
export const MCP_APP_MAX_REQUEST_BYTES = 1024 * 1024;
export const MCP_APP_MAX_REQUEST_DEPTH = 32;
export const MCP_APP_MAX_REQUEST_NODES = 8192;
export const MCP_APP_MAX_COLLECTION_ENTRIES = 4096;
export const MCP_APP_MAX_ID_BYTES = 256;
export const MCP_APP_MAX_METHOD_BYTES = 256;
export const MCP_APP_MAX_IN_FLIGHT_REQUESTS = 16;
export const MCP_APP_MAX_RETAINED_REQUESTS = 256;
export const MCP_APP_MAX_RESERVED_REQUEST_BYTES = 16 * 1024 * 1024;
export const MCP_APP_REQUEST_BURST = 64;
export const MCP_APP_REQUESTS_PER_SECOND = 32;

function jsonStringBytes(value: string): number {
  let bytes = 2;
  for (let index = 0; index < value.length; index++) {
    const code = value.charCodeAt(index);
    if (code === 0x22 || code === 0x5c) bytes += 2;
    else if (code <= 0x1f) bytes += [0x08, 0x09, 0x0a, 0x0c, 0x0d].includes(code) ? 2 : 6;
    else if (code <= 0x7f) bytes += 1;
    else if (code <= 0x7ff) bytes += 2;
    else if (code >= 0xd800 && code <= 0xdbff && index + 1 < value.length && value.charCodeAt(index + 1) >= 0xdc00 && value.charCodeAt(index + 1) <= 0xdfff) { bytes += 4; index++; }
    else if (code >= 0xd800 && code <= 0xdfff) bytes += 6;
    else bytes += 3;
    if (bytes > MCP_APP_MAX_REQUEST_BYTES) return bytes;
  }
  return bytes;
}

/** Exact JSON admission after a bounded, non-invoking walk of untrusted App data. */
export function mcpAppBoundedJson(value: unknown): { json: string; bytes: number } | undefined {
  type Frame = { value: unknown; depth: number; leave?: object };
  const ancestors = new Set<object>(), stack: Frame[] = [{ value, depth: 0 }];
  let nodes = 0, forecastBytes = 0;
  const reserve = (bytes: number): boolean => (forecastBytes += bytes) <= MCP_APP_MAX_REQUEST_BYTES;
  while (stack.length) {
    const frame = stack.pop()!;
    if (frame.leave) { ancestors.delete(frame.leave); continue; }
    if (++nodes > MCP_APP_MAX_REQUEST_NODES || frame.depth > MCP_APP_MAX_REQUEST_DEPTH) return undefined;
    const item = frame.value;
    if (item === null) { if (!reserve(4)) return undefined; continue; }
    if (typeof item === "boolean") { if (!reserve(item ? 4 : 5)) return undefined; continue; }
    if (typeof item === "number") { if (!Number.isFinite(item) || !reserve(String(item).length)) return undefined; continue; }
    if (typeof item === "string") { if (!reserve(jsonStringBytes(item))) return undefined; continue; }
    if (!item || typeof item !== "object") return undefined;
    if (!Array.isArray(item) && ![Object.prototype, null].includes(Object.getPrototypeOf(item))) return undefined;
    if (ancestors.has(item)) return undefined;
    if (Array.isArray(item) && item.length > MCP_APP_MAX_COLLECTION_ENTRIES) return undefined;
    const keys: string[] = [];
    for (const key in item) {
      if (!Object.prototype.hasOwnProperty.call(item, key)) continue;
      if (keys.push(key) > MCP_APP_MAX_COLLECTION_ENTRIES) return undefined;
    }
    if (Array.isArray(item)) {
      if (keys.length !== item.length || keys.some((key, index) => key !== String(index)) || !reserve(2 + Math.max(0, item.length - 1))) return undefined;
    } else {
      if (!reserve(2 + Math.max(0, keys.length - 1))) return undefined;
      for (const key of keys) if (!reserve(jsonStringBytes(key) + 1)) return undefined;
    }
    ancestors.add(item); stack.push({ value: null, depth: frame.depth, leave: item });
    for (let index = keys.length - 1; index >= 0; index--) {
      const key = keys[index]!;
      const field = Object.getOwnPropertyDescriptor(item, key);
      if (!field || !("value" in field)) return undefined;
      stack.push({ value: field.value, depth: frame.depth + 1 });
    }
  }
  let json: string;
  try { json = JSON.stringify(value); } catch { return undefined; }
  if (json.length > MCP_APP_MAX_REQUEST_BYTES || forecastBytes > MCP_APP_MAX_REQUEST_BYTES) return undefined;
  const bytes = new TextEncoder().encode(json).byteLength;
  return bytes <= MCP_APP_MAX_REQUEST_BYTES ? { json, bytes } : undefined;
}

export type McpAppHostDisplayMode = typeof MCP_APP_DISPLAY_MODES[number];
export type McpAppDisplayMode = McpAppHostDisplayMode | "pip";
export interface McpAppDisplayContext {
  displayMode: McpAppHostDisplayMode;
  availableDisplayModes: McpAppHostDisplayMode[];
}
export interface McpAppDisplayIdentity { brainId: string; viewId: string; viewToken: string; }
/** Main-authored command/state for an exact ephemeral view; never a device or tool grant. */
export interface McpAppDisplayEvent extends McpAppDisplayIdentity, McpAppDisplayContext {
  sequence: number;
  action: "apply" | "context" | "closed";
  operationId?: string;
  reason?: string;
}
export interface McpAppDisplayAcknowledgement extends McpAppDisplayIdentity {
  operationId: string;
  mode: McpAppHostDisplayMode;
}

export interface McpAppCsp {
  connectDomains: string[];
  resourceDomains: string[];
  frameDomains: string[];
  baseUriDomains: string[];
}
export interface McpAppDescriptor {
  id: string;
  brainId: string;
  serverId: string;
  serverLabel: string;
  resourceUri: string;
  toolId: string;
  remoteToolName: string;
  observedAt: string;
  /** Untrusted remote UI, not a Studio renderer or a native capability. */
  untrusted: true;
}
export interface McpAppLaunch {
  view: McpAppDescriptor;
  proxyUrl: string;
  proxyOrigin: string;
  viewToken: string;
  resourceUrl: string;
  resourceSha256: string;
  resourceHtml: string;
  csp: McpAppCsp;
  /** The original, completed call, not a new or replayed tool execution. */
  toolInput: Record<string, unknown>;
  toolResult: Record<string, unknown>;
  hostContext: McpAppDisplayContext & { theme: "light" | "dark" };
}
export interface McpAppRequest {
  brainId: string;
  viewId: string;
  viewToken: string;
  id: string | number;
  method: string;
  params?: Record<string, unknown>;
  /** Set by the trusted Studio relay only for a JSON-RPC message with no ID. */
  notification?: true;
}
export interface McpAppHostResult {
  result?: unknown;
  error?: { code: number; message: string };
}
export interface McpAppObservationEvent {
  brainId: string;
  artifactId: string;
  receipt?: import("./mcpAppTaskData").McpAppObservationReceipt;
  error?: string;
}
export interface McpAppsApi {
  describe(brainId: string, viewId: string): Promise<import("./mcpAppArtifacts").McpAppArtifactSummary | undefined>;
  open(brainId: string, viewId: string, selection?: { captureSha256: string; reviewedMapping: true }): Promise<McpAppLaunch>;
  request(request: McpAppRequest): Promise<McpAppHostResult>;
  close(brainId: string, viewId: string, viewToken: string): Promise<void>;
  /** Read-only projection. This listener cannot submit data or grant access. */
  onObservation?(listener: (event: McpAppObservationEvent) => void): () => void;
  /** Main-authored notifications for one exact ready view; no dispatch grant. */
  onServerNotification?(listener: (event: import("./mcpHostServices").McpAppServerNotification) => void): () => void;
  /** Exact-view presentation only. This channel never invokes a server action. */
  onDisplayMode?(listener: (event: McpAppDisplayEvent) => void): () => void;
  acknowledgeDisplayMode?(request: McpAppDisplayAcknowledgement): Promise<void>;
}
