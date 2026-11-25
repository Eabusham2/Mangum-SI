import type { ProcessMemoryIdentity } from "./processMemory";

export const PROCESS_MEMORY_WORKSPACE_FORMAT = "omni-process-memory-workspace-1" as const;
export const PROCESS_MEMORY_WORKSPACE_ACTIONS = ["capture", "snapshots", "snapshot", "read-snapshot", "search", "analyze", "name", "group", "context", "write-snapshot"] as const;
export type ProcessMemoryCaptureMode = "auto" | "full" | "partial";
export type ProcessMemoryValueType = "bytes" | "hex" | "utf8" | "utf16le" | "u8" | "i8" | "u16le" | "i16le" | "u32le" | "i32le" | "u64le" | "i64le" | "f32le" | "f64le";
export interface ProcessMemorySnapshot {
  format: typeof PROCESS_MEMORY_WORKSPACE_FORMAT;
  id: string;
  brainId: string;
  requestId: string;
  argumentsSha256: string;
  requestedMode: ProcessMemoryCaptureMode;
  scope: "readable" | "ranges";
  identity?: ProcessMemoryIdentity;
  state: "planning" | "capturing" | "complete" | "partial" | "cancelled";
  startedAt: string;
  finishedAt?: string;
  expectedBytes: number;
  capturedBytes: number;
  segmentCount: number;
  pageCount: number;
  excludedRegions: number;
  contentSha256?: string;
  failure?: string;
  /** Complete means the enumerated requested scope, not simultaneous/live RAM. */
  atomicSnapshot: false;
  freshness: "source-time-immutable";
  liveAuthority: false;
  inherited?: true;
  custody?: Array<{ brainId: string; snapshotId: string; contentSha256?: string; workspaceSha256: string }>;
}
export interface ProcessMemorySegment {
  id: string;
  ordinal: number;
  start: string;
  end: string;
  name: string | null;
  revision: number;
}
export interface ProcessMemorySnapshotPage {
  ordinal: number;
  segmentId: string;
  address: string;
  length: number;
  sha256: string;
  observedAt: string;
}
export interface ProcessMemoryContextResult {
  requestedMode: ProcessMemoryCaptureMode;
  mode: "full" | "segmented";
  state: "admitted" | "not-requested" | "unavailable" | "insufficient-context" | "stale" | "incomplete";
  snapshotId: string;
  snapshotSha256?: string;
  encodedBytes?: number;
  requiredTokens?: number;
  remainingTokens?: number;
  contextRevision?: string;
  reason?: string;
}
/** Counted by the actual current native receiver, not a guessed token ratio. */
export interface ProcessMemoryExactContextProof {
  receiver: "native-exact-context-v1";
  state: "admitted" | "unavailable" | "insufficient-context" | "stale";
  requestId: string;
  snapshotId: string;
  snapshotSha256: string;
  encodedBytes: number;
  requiredTokens: number;
  remainingTokens: number;
  contextRevision: string;
  exactValues: boolean;
  encodingSha256?: string;
  reason?: string;
}

/** Structural additions only. Root composes these with the existing native schemas. */
export function processMemoryWorkspaceSchemas(): Record<string, Record<string, unknown>> {
  const string = { type: "string" }, integer = { type: "integer", minimum: 0 };
  const schema = (properties: Record<string, unknown>, required: string[]) => ({ type: "object", additionalProperties: false, properties, required });
  const selected = { snapshotId: string, segmentId: string, groupId: string };
  return {
    capture: schema({ targetId: string, mode: { type: "string", enum: ["auto", "full", "partial"] }, scope: { type: "string", enum: ["readable", "ranges"] }, ranges: { type: "array", items: schema({ start: string, end: string }, ["start", "end"]) } }, ["targetId"]),
    snapshots: schema({ after: string, limit: integer }, []),
    snapshot: schema({ snapshotId: string, after: integer, limit: integer }, ["snapshotId"]),
    "read-snapshot": schema({ snapshotId: string, segmentId: string, offset: integer, length: integer, type: { type: "string", enum: ["bytes", "hex", "utf8", "utf16le", "u8", "i8", "u16le", "i16le", "u32le", "i32le", "u64le", "i64le", "f32le", "f64le"] } }, ["snapshotId", "segmentId", "length"]),
    search: schema({ ...selected, pattern: schema({ type: string, value: { anyOf: [string, { type: "number" }] } }, ["type", "value"]), after: string, limit: integer }, ["snapshotId", "pattern"]),
    analyze: schema(selected, ["snapshotId"]),
    name: schema({ snapshotId: string, segmentId: string, name: { type: ["string", "null"] }, expectedRevision: integer }, ["snapshotId", "segmentId", "name", "expectedRevision"]),
    group: schema({ snapshotId: string, groupId: string, operation: { type: "string", enum: ["get", "set", "add", "remove", "delete"] }, name: string, segmentIds: { type: "array", items: string }, expectedRevision: integer, after: integer, limit: integer }, ["snapshotId", "groupId", "operation"]),
    context: schema({ snapshotId: string, mode: { type: "string", enum: ["auto", "full", "partial"] } }, ["snapshotId"]),
    "write-snapshot": schema({ snapshotId: string, segmentId: string, targetId: string, offset: integer, dataBase64: string, expectedBeforeSha256: string }, ["snapshotId", "segmentId", "targetId", "dataBase64", "expectedBeforeSha256"])
  };
}
