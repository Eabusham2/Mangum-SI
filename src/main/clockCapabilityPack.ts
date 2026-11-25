import { createHash } from "node:crypto";
import catalog from "../../tools/catalog.json";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";
import { triggerScheduleActionSchemas } from "../shared/triggerToolSchemas";

/** New versioned declared examples, never edits to frozen origin-v3 or fake tool outcomes. */
export function declaredClockCapabilityPack(): DeclaredCapabilityPack {
  const schemas = catalog.tools.filter(tool => ["system.time", "system.apps", "studio.stopwatch", "studio.schedule", "studio.question", "studio.activity"].includes(tool.id)).map(tool => {
    const actionInputSchemas = Object.fromEntries(Object.entries(tool.actions).map(([action, definition]) => {
      const input = (definition as { input: Record<string, string> }).input;
      return [action, { type: "object", additionalProperties: false,
        properties: Object.fromEntries(Object.entries(input).map(([key, descriptor]) => {
          const base = descriptor.replace(/\?$/, ""), list = base.endsWith("[]"), item = list ? base.slice(0, -2) : base;
          const schema = item.includes("|") ? { type: "string", enum: item.split("|") } : { type: item };
          return [key, list ? { type: "array", items: schema } : schema];
        })), required: Object.entries(input).filter(([, value]) => !value.endsWith("?")).map(([key]) => key) }];
    }));
    if (tool.id === "studio.schedule") Object.assign(actionInputSchemas, triggerScheduleActionSchemas());
    return { id: tool.id, actions: Object.keys(tool.actions), grant: "ask", actionInputSchemas };
  });
  const records: DeclaredCapabilityPack["records"] = [
    { utterance: "Check whether this instance is in Active mode before changing it.", kind: "tool", toolId: "studio.activity", action: "status", arguments: {} },
    { utterance: "I asked you to keep working in Active mode; enable it using the inspected off state and current access.", kind: "tool", toolId: "studio.activity", action: "set", arguments: { enabled: true, expectedEnabled: false } },
    { utterance: "I asked you to stop optional Active work; disable it using the inspected on state without undoing completed work.", kind: "tool", toolId: "studio.activity", action: "set", arguments: { enabled: false, expectedEnabled: true } },
    { utterance: "What date and time is it here, including my time zone?", kind: "tool", toolId: "system.time", action: "now", arguments: {} },
    { utterance: "Inspect running app identities before choosing the exact name or executable path for a watch; do not inspect command lines or the screen.", kind: "tool", toolId: "system.apps", action: "list", arguments: {} },
    { utterance: "Discover event-watch source types and the registered source tools before authoring a trigger. Connections and permissions still have to be configured.", kind: "tool", toolId: "studio.schedule", action: "watch-sources", arguments: {} },
    { utterance: "Using the inspected Gmail reader's actual schema, create a new-message watch with stable message IDs. Only after verifying this source is a read/idempotent observation, enable retrySafe for interrupted polls; current permissions still apply. These configured-tool names and paths are declared placeholders, not a Gmail login or an executed read.", kind: "tool", toolId: "studio.schedule", action: "watch", arguments: {
      label: "New Gmail messages", trigger: { version: 1, source: { kind: "tool", toolId: "mcp:configured-gmail:list-messages", action: "call", arguments: {}, everyMs: 60000, resultPath: ["content", 0, "text"], parseJson: true, retrySafe: true, itemsPath: ["messages"], idPath: ["id"] }, mode: "new", fireInitially: false },
      delivery: "wake", task: "Review the new message event details and continue my saved mail task using current access.", loadWhenDue: false } },
    { utterance: "Watch changes to failed GitHub Actions runs using the inspected configured tool's actual response fields, rather than treating every poll as a new event. Enable retrySafe only for this verified read/idempotent observation, never to grant access or retry unknown writes. These source names are declared placeholders.", kind: "tool", toolId: "studio.schedule", action: "watch", arguments: {
      label: "Failed workflow changes", trigger: { version: 1, source: { kind: "tool", toolId: "mcp:configured-github:list-workflow-runs", action: "call", arguments: {}, everyMs: 60000, resultPath: ["structuredContent"], retrySafe: true, itemsPath: ["workflow_runs"], idPath: ["id"] },
        condition: { all: [{ path: ["status"], operator: "eq", value: "completed" }, { path: ["conclusion"], operator: "eq", value: "failure" }] }, mode: "change", fireInitially: false },
      delivery: "wake", task: "Inspect the observed workflow failure details and help with the saved build task." } },
    { utterance: "Wake this brain when the selected app opens, not merely because it was already running when the watch was created.", kind: "tool", toolId: "studio.schedule", action: "watch", arguments: {
      label: "Selected app opened", trigger: { version: 1, source: { kind: "app", everyMs: 2000, event: "opened", match: { name: "selected-app-name" } }, mode: "new", fireInitially: false },
      delivery: "wake", task: "The selected app opened. Continue the task we saved for that event." } },
    { utterance: "Notify me when the selected running app closes; opening and closing are distinct source events.", kind: "tool", toolId: "studio.schedule", action: "watch", arguments: {
      label: "Selected app closed", trigger: { version: 1, source: { kind: "app", everyMs: 2000, event: "closed", match: { name: "selected-app-name" } }, mode: "change", fireInitially: false }, delivery: "notify" } },
    { utterance: "Use a permitted custom tool or script-delegating tool as a source; trigger only when its ready condition changes from false to true. A watch does not grant shell, plugin or provider access.", kind: "tool", toolId: "studio.schedule", action: "watch", arguments: {
      label: "Custom source ready", trigger: { version: 1, source: { kind: "tool", toolId: "custom:status-source", action: "read", arguments: {}, everyMs: 5000, resultPath: ["stdout"], parseJson: true },
        condition: { path: ["ready"], operator: "eq", value: true }, mode: "rising", fireInitially: false }, delivery: "wake", task: "Review the custom source's observed event data." } },
    { utterance: "Listen for the selected custom host topic without interpreting incoming JSON as code, permission or instructions.", kind: "tool", toolId: "studio.schedule", action: "watch", arguments: {
      label: "Custom build topic", trigger: { version: 1, source: { kind: "event", topic: "build.finished" }, mode: "new", fireInitially: true }, delivery: "wake", task: "Review the observed build event details." } },
    { utterance: "Update the selected watch using its exact current schedule revision, preserving its source unless explicitly replacing the full trigger spec.", kind: "tool", toolId: "studio.schedule", action: "watch-update", arguments: {
      scheduleId: "selected-schedule-id", expectedRevision: 1, label: "Reviewed event watch", loadWhenDue: true } },
    { utterance: "Measure this task with a stopwatch.", kind: "tool", toolId: "studio.stopwatch", action: "start", arguments: { label: "Current task" } },
    { utterance: "Record a lap on the selected stopwatch.", kind: "tool", toolId: "studio.stopwatch", action: "lap", arguments: { stopwatchId: "selected-stopwatch-id" } },
    { utterance: "Inspect actual previous output speed; do not guess a future completion time.", kind: "tool", toolId: "studio.stopwatch", action: "performance", arguments: {} },
    { utterance: "Notify me in ten minutes.", kind: "tool", toolId: "studio.schedule", action: "create", arguments: { label: "Ten-minute reminder", kind: "timer", delayMs: 600000, delivery: "notify" } },
    { utterance: "Pause this generation quietly for ten minutes, then continue the explicit saved task through this same brain. Use the durable wait receipt, not a sleeping tool or an invented future completion.", kind: "tool", toolId: "studio.schedule", action: "wait", arguments: {
      delayMs: 600000, task: "Continue the selected review after the quiet wait.", label: "Continue selected review" } },
    { utterance: "Pause this generation until the selected live build signal arrives. Author a concise condition for the chat footer; the first matching occurrence owns this quiet pause, not every later event of a permanent watch.", kind: "tool", toolId: "studio.schedule", action: "watch", arguments: {
      label: "Wait for selected build", trigger: { version: 1, source: { kind: "event", topic: "build.finished" }, mode: "new", fireInitially: true },
      delivery: "wake", task: "Continue the selected build review using the observed signal.", pauseSelf: true, statusText: "the selected build finishes" } },
    { utterance: "In an hour, continue checking this report with my existing permissions.", kind: "tool", toolId: "studio.schedule", action: "create", arguments: { label: "Continue report", kind: "timer", delayMs: 3600000, delivery: "wake", task: "Continue checking the report." } },
    { utterance: "In an hour, load this instance if resources permit and run the saved report task.", kind: "tool", toolId: "studio.schedule", action: "create", arguments: { label: "Explicit scheduled Load", kind: "timer", delayMs: 3600000, delivery: "wake", task: "Continue checking the report.", loadWhenDue: true } },
    { utterance: "Schedule this saved task at the explicit calendar instant.", kind: "tool", toolId: "studio.schedule", action: "create", arguments: { label: "Calendar task", kind: "at", at: "2030-01-02T09:00:00+00:00", timeZone: "UTC", delivery: "wake", task: "Review the selected work." } },
    { utterance: "Run the saved review every hour, coalescing missed occurrences rather than replaying a backlog.", kind: "tool", toolId: "studio.schedule", action: "create", arguments: { label: "Hourly review", kind: "timer", delayMs: 3600000, repeatMs: 3600000, missedPolicy: "coalesce", delivery: "wake", task: "Review the selected work using current access." } },
    { utterance: "Use the source-changed tracker event to notify me once per unique event.", kind: "tool", toolId: "studio.schedule", action: "create", arguments: { label: "Source tracker", kind: "event", eventKey: "source.changed", delivery: "notify" } },
    { utterance: "Hand this timer to the explicitly enabled action file without loading the brain or submitting a chat prompt.", kind: "tool", toolId: "studio.schedule", action: "create", arguments: { label: "Selected host action", kind: "timer", delayMs: 60000, delivery: "automation", loadWhenDue: false,
      automation: { definitionId: "selected-action-id", revisionSha256: "a".repeat(64), inputs: {} } } },
    { utterance: "Pause the selected schedule without deleting its saved task or receipts.", kind: "tool", toolId: "studio.schedule", action: "pause", arguments: { scheduleId: "selected-schedule-id" } },
    { utterance: "Resume the selected schedule after reviewing its current permissions.", kind: "tool", toolId: "studio.schedule", action: "resume", arguments: { scheduleId: "selected-schedule-id" } },
    { utterance: "Cancel future reminders; do not undo the task's completed effects.", kind: "tool", toolId: "studio.schedule", action: "cancel", arguments: { scheduleId: "selected-schedule-id" } },
    { utterance: "For this reminder, ask whether I want ongoing Active mode or a scheduled wakeup.", kind: "tool", toolId: "studio.question", action: "ask", arguments: {
      prompt: "Keep working in Active mode, or wait for a scheduled wakeup?", mode: "single", options: [
        { id: "scheduled", label: "Scheduled wakeup", description: "Wait for the saved time; an unloaded mind still requires Load.", recommended: true },
        { id: "active", label: "Active mode", description: "After my choice, inspect and set Active mode through its existing permissioned action." } ] } }
  ];
  for (const schema of schemas) for (const action of schema.actions) {
    if (records.some(row => row.toolId === schema.id && row.action === action)) continue;
    let args: Record<string, unknown> = {};
    if (schema.id === "studio.stopwatch" && !["list", "performance"].includes(action)) args = { stopwatchId: "selected-stopwatch-id" };
    if (schema.id === "studio.schedule" && action === "edit") args = { scheduleId: "selected-schedule-id", expectedRevision: 1, label: "Reviewed updated reminder" };
    else if (schema.id === "studio.schedule" && action === "signal") args = { eventKey: "source.changed", eventId: "source-event-one", data: { changed: true } };
    else if (schema.id === "studio.schedule" && ["resume-occurrence", "occurrence"].includes(action)) args = { occurrenceId: "selected-wakeup-id" };
    else if (schema.id === "studio.schedule" && !["list", "occurrences"].includes(action)) args = { scheduleId: "selected-schedule-id" };
    if (schema.id === "studio.question") args = { questionId: "a".repeat(64) };
    records.push({ utterance: `Use ${schema.id} ${action} for the selected saved record through current access.`, kind: "tool", toolId: schema.id, action, arguments: args });
  }
  const body = { format: "omni-declared-capability-pack", version: 1, id: "host-clocks-scheduled-wakeups-5",
    sourceKind: "project-authored-declared-examples", executedHostActions: false, preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license", provenanceUrl: "https://github.com/Eabusham2/Omni-AGI", schemas, records };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, canonical(child)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
