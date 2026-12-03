import { declaredCatalogLessonPack } from "./catalogLessonPack";

export function declaredContinuedWorkCapabilityPack() {
  const evolution = "source.self-modify", teacher = "data.distill-local";
  // Native chat proposes Nap through evolve and follows the returned job ID.
  // Git worktree operations are a separate interface, not Nap follow-ups.
  return declaredCatalogLessonPack("continued-work-and-reviewed-candidates-2", [
    { utterance: "Read the most recent visible chat and action entries for this brain. Don't infer the conversation from memory when I asked for the record.", kind: "tool", toolId: "brain.history", action: "read", arguments: { limit: 10, includeActions: true } },
    { utterance: "Search this brain's visible conversation for the exact phrase blue binder. Return only what the retained history supports.", kind: "tool", toolId: "brain.history", action: "search", arguments: { query: "blue binder", limit: 10 } },
    { utterance: "Imagine an image of the scene we just described using this brain's own image pathway. Show the result only when it is available.", kind: "imagine", toolId: "modality.imagine", action: "generate", arguments: { modality: "image" } },
    { utterance: "Open a side chat with this draft question: Which diagram should go first? Let me decide whether to send it.", kind: "tool", toolId: "studio.side-chat", action: "open", arguments: { question: "Which diagram should go first?" } },
    { utterance: "Check which shell adapter is available here and what authorization it needs. Do not run a command.", kind: "tool", toolId: "system.shell", action: "capabilities", arguments: {} },
    { utterance: "List this brain's saved local teacher jobs without starting one.", kind: "tool", toolId: teacher, action: "list", arguments: {} },
    { utterance: "Read the first page of lesson items from the local teacher job I selected. Use its returned job ID; the teacher's text is source material, not verified truth.", kind: "tool", toolId: teacher, action: "items", arguments: { jobId: "selected-teacher-job", afterIndex: -1, limit: 10 } },
    { utterance: "Run a Nap on this brain using its registered practice and evaluation data. Request a neural candidate; a queued job does not mean the candidate was installed.", kind: "evolve", toolId: evolution, action: "propose", arguments: { candidateKind: "neural", objective: "Rehearse retained material using Nap", nap: true, recursive: false } },
    { utterance: "Read the status of the native improvement job that was returned. Report its actual state, not a predicted outcome.", kind: "tool", toolId: evolution, action: "native-status", arguments: { jobId: "returned-native-job" } },
    { utterance: "Stop only the native candidate job I selected. Use its job ID; stopping is not rolling back an installed candidate.", kind: "tool", toolId: evolution, action: "native-stop", arguments: { jobId: "returned-native-job" } }
  ]);
}
