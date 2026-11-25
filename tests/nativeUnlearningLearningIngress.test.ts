import { expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import type { ToolExecutionResult, ToolInvocation } from "../src/shared/types";

it("does not restage a late old-turn control answer, while a fresh actual turn remains eligible", async () => {
  const service = Object.create(BrainService.prototype) as BrainService, allowed = vi.fn(async () => false),
    stageTool = vi.fn(async () => ({ nativeImagination: null })), store = vi.fn(() => ({ stageTool })), resume = vi.fn();
  Object.assign(service, { repository: { automaticLearningTurnAllowed: allowed }, actionEvidenceStore: store,
    resumeCompletedActionLearning: resume });
  const invocation: ToolInvocation = { brainId: "owner", toolId: "studio.question", action: "ask", arguments: { prompt: "old question" } },
    execution: ToolExecutionResult = { id: "actual-resolution", toolId: "studio.question", action: "ask", state: "complete", startedAt: "now", finishedAt: "later",
      output: { text: "a late answer to an old task" } };
  await service.queueCompletedToolExecution(invocation, execution, "blocked-old-turn");
  expect(allowed).toHaveBeenCalledWith("owner", "blocked-old-turn"); expect(store).not.toHaveBeenCalled();
  allowed.mockResolvedValue(true); await service.queueCompletedToolExecution(invocation, execution, "fresh-actual-turn", "fresh-action");
  expect(stageTool).toHaveBeenCalledWith(invocation, execution, "fresh-actual-turn", "fresh-action"); expect(resume).toHaveBeenCalledWith("owner");
});
