import { declaredCatalogLessonPack } from "./catalogLessonPack";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

export function declaredAgentLifecycleCapabilityPack() {
  const row = (action: string, utterance: string, args: Record<string, unknown> = {}): DeclaredCapabilityPack["records"][number] =>
    ({ utterance, kind: action === "spawn" ? "agent" : "tool", toolId: "agent.fork", action, arguments: args });
  const agentId = "selected-agent", jobId = "returned-merge-job";
  return declaredCatalogLessonPack("agent-lifecycle-2", [
    row("spawn", "Start one native self-fork to compare the two diagrams, if forks are enabled and the allocation admits it. Use the returned handle for follow-up.", { objective: "Compare the two diagrams." }),
    row("spawn", "Delegate the outline review to the configured helper. Return its findings to the parent; its external weights do not merge.", { objective: "Review the outline.", backend: "helper", channel: "reviewer" }),
    row("spawn", "Let the external helper use the newest permitted parent context for this task. Choose rolling if the context needs trimming; without an explicit sharing choice it gets only its delegated task.", { objective: "Review the latest outline.", backend: "helper", contextPolicy: "rolling" }),
    row("spawn", "Share the permitted parent context with this helper and preserve the beginning and end if it does not fit. Only a native fork inherits the saved brain itself.", { objective: "Compare the opening goal with the latest conclusion.", backend: "helper", contextPolicy: "truncate-middle" }),
    row("list", "List the agents for this brain so I can choose one without starting more work."),
    row("status", "Check whether my selected agent is still running. Use its actual handle.", { agentId }),
    row("read", "Read the selected native fork's job history to see which messages have settled.", { agentId }),
    row("read", "Read the selected helper's session history.", { agentId: "selected-helper" }),
    row("wait", "Wait for the selected helper's result without sending the task again.", { agentId: "selected-helper" }),
    row("wait", "Wait for this native message job by its returned job ID. Report its actual state even if still queued. Use merge-status instead for a merge.", { jobId: "returned-message-job" }),
    row("send", "Send my selected agent this follow-up: include the diagram labels in the comparison.", { agentId, text: "Include the diagram labels." }),
    row("send-parent", "From this child, report my finding to the parent brain.", { text: "The two diagrams use different labels for the same axis." }),
    row("inbox", "As the parent, check my private agent inbox before continuing."),
    row("steer", "Steer the selected active external helper to focus on the figure captions. For a native fork send a message instead.", { agentId: "selected-helper", text: "Focus on the figure captions." }),
    row("continue", "Continue the selected helper's existing session instead of creating a new agent.", { agentId: "selected-helper" }),
    row("stop", "Stop only my selected agent. Do not say earlier completed actions were undone.", { agentId }),
    row("merge", "Request learned return from the selected finished native fork when the parent is ready. A queued handoff is not a completed merge. Do not do this for an external helper.", { agentId }),
    row("merge-status", "Use the job ID from the native fork's merge receipt to check if its learned return completed.", { jobId }),
    row("native-jobs", "Show the native agent jobs for this brain so I can follow an existing handoff.")
  ]);
}
