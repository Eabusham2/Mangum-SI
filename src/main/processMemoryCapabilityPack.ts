import catalog from "../../tools/catalog.json";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";
import { processMemoryCanonical, processMemoryHash } from "./processMemoryFormat";
import { processMemoryWorkspaceSchemas } from "../shared/processMemoryWorkspace";

/** Declared semantics only: examples perform no inspection, writes or rewards. */
export function declaredProcessMemoryCapabilityPack(): DeclaredCapabilityPack {
  // Teaching describes the structural route hypothetically under Ask. This is
  // not a permission record: DMA remains Off by default and execution still
  // requires the current instance settings, tool grant and OS access. An Off
  // schema is excluded from neural schema normalization, even during teaching.
  const schemas = catalog.tools.filter(tool => tool.id === "system.memory").map(tool => ({ id: tool.id,
    actions: Object.keys(tool.actions), grant: "ask", actionInputSchemas: Object.fromEntries(Object.entries(tool.actions).map(([action, definition]) => {
      const input = (definition as { input: Record<string, string> }).input;
      return [action, { type: "object", additionalProperties: false,
        properties: Object.fromEntries(Object.entries(input).map(([key, value]) => {
          const name = value.replace(/\?$/, "");
          return [key, name.includes("|") ? { type: "string", enum: name.split("|") } : { type: name }];
        })), required: Object.entries(input).filter(([, value]) => !value.endsWith("?")).map(([key]) => key) }];
    })) }));
  for (const schema of schemas) Object.assign(schema.actionInputSchemas, processMemoryWorkspaceSchemas());
  const records: DeclaredCapabilityPack["records"] = [
    { utterance: "Inspect current DMA capabilities/settings without opening a process. This is advanced OS-permitted virtual-process memory, not unrestricted physical RAM; protected applications may be unavailable, and powerful hosts/models do not bypass those protections.", kind: "tool", toolId: "system.memory", action: "capabilities", arguments: {} },
    { utterance: "Only after the user enables DMA and current tool access allows it, attach the explicitly selected permitted process for inspection. This illustrative PID is not a discovered target; never scan processes or change privileges.", kind: "tool", toolId: "system.memory", action: "attach", arguments: { pid: 42000, access: "read", environment: "host" } },
    { utterance: "Read a bounded page of regions from the current exact process-creation lease. A host lease expires on Unload, access changes, restart, copies, and imported instances.", kind: "tool", toolId: "system.memory", action: "regions", arguments: { targetId: "example-current-host-lease", limit: 50 } },
    { utterance: "Read only the chosen exact address range under current access; hexadecimal addresses avoid floating-point rounding. No whole-process memory dump or unrelated-process access is implied.", kind: "tool", toolId: "system.memory", action: "read", arguments: { targetId: "example-current-host-lease", address: "0x1000", length: 16 } },
    { utterance: "A separately reviewed write requires a read-write lease and the exact observed preimage hash. The running target can change concurrently: this is not atomic compare-and-swap. Preserve partial/uncertain effects and never automatically repeat a lost write receipt.", kind: "tool", toolId: "system.memory", action: "write", arguments: { targetId: "example-current-host-write-lease", address: "0x1000", dataBase64: "AA==", expectedBeforeSha256: processMemoryHash(Buffer.from([0])) } },
    { utterance: "Release this current host process-memory lease without terminating the selected application or undoing committed writes.", kind: "tool", toolId: "system.memory", action: "detach", arguments: { targetId: "example-current-host-lease" } },
    { utterance: "Capture every readable region of this explicitly attached process into exact immutable source-time pages. Partial capture, moving targets, missing OS access and insufficient disk/RAM are not a full atomic live-memory view.", kind: "tool", toolId: "system.memory", action: "capture", arguments: { targetId: "example-current-host-lease", mode: "auto", scope: "readable" } },
    { utterance: "List retained exact-value memory snapshots without acquiring any new process handle or inherited host access.", kind: "tool", toolId: "system.memory", action: "snapshots", arguments: { limit: 20 } },
    { utterance: "Inspect captured section identities, addresses and coverage before selecting a bounded memory value page.", kind: "tool", toolId: "system.memory", action: "snapshot", arguments: { snapshotId: "example-snapshot", limit: 50 } },
    { utterance: "Read captured source-time bytes as typed values; this does not claim the running process still has those values.", kind: "tool", toolId: "system.memory", action: "read-snapshot", arguments: { snapshotId: "example-snapshot", segmentId: "section-0", offset: 0, length: 16, type: "u32le" } },
    { utterance: "Search captured values across page boundaries, retaining an exact snapshot-bound continuation cursor.", kind: "tool", toolId: "system.memory", action: "search", arguments: { snapshotId: "example-snapshot", pattern: { type: "u32le", value: 100 }, limit: 50 } },
    { utterance: "Measure byte coverage/distribution of a captured scope without inventing semantic program meaning.", kind: "tool", toolId: "system.memory", action: "analyze", arguments: { snapshotId: "example-snapshot" } },
    { utterance: "Name this retained section under its current annotation revision; naming does not change its captured bytes.", kind: "tool", toolId: "system.memory", action: "name", arguments: { snapshotId: "example-snapshot", segmentId: "section-0", name: "Observed counter data", expectedRevision: 0 } },
    { utterance: "Group exact retained sections for focused later reads/searches, preserving current revision ownership.", kind: "tool", toolId: "system.memory", action: "group", arguments: { snapshotId: "example-snapshot", groupId: "example-group", operation: "set", name: "Observed counters", segmentIds: ["section-0"], expectedRevision: 0 } },
    { utterance: "Request exact complete memory values in the current native working context only when its actual receiver and remaining token capacity admit every encoded byte. A large configured limit alone or recurrent summaries are not proof; otherwise use segmented reads.", kind: "tool", toolId: "system.memory", action: "context", arguments: { snapshotId: "example-snapshot", mode: "auto" } },
    { utterance: "A separately approved live write from a retained snapshot still needs a fresh lease for the identical process incarnation and an exact live preimage hash; it never resumes an exported OS handle or blindly repeats an uncertain effect.", kind: "tool", toolId: "system.memory", action: "write-snapshot", arguments: { snapshotId: "example-snapshot", segmentId: "section-0", targetId: "example-current-host-write-lease", offset: 0, dataBase64: "AA==", expectedBeforeSha256: processMemoryHash(Buffer.from([0])) } }
  ];
  const body = { format: "omni-declared-capability-pack", version: 1, id: "os-process-memory-tools-3",
    sourceKind: "project-authored-declared-examples", executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI", schemas, records };
  return { ...body, sha256: processMemoryHash(processMemoryCanonical(body)) };
}
