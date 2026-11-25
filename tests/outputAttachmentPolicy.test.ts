/** Real ToolExecutor authorization, fake host only; no repository brain or external effect. */
import { expect, it, vi } from "vitest";
import { ToolExecutor } from "../src/main/toolExecutor";
import type { BrainService, RuntimeJobManager } from "../src/main/brainService";
import type { ToolPermissionLevel } from "../src/shared/types";

it.each(["off", "ask", "auto"] as ToolPermissionLevel[])("never silently attaches output under %s file policy", async level => {
  const service = { listToolPermissions: async () => [{ toolId: "system.files", level, revision: 1, updatedAt: "2026-10-22T00:00:00Z" }],
    repository: { brainDirectory: () => "/not-used/fake-owner" } } as unknown as BrainService;
  const executor = new ToolExecutor(service, {} as RuntimeJobManager);
  const host = executor as unknown as { audit(...args: unknown[]): Promise<void>; dispatch(...args: unknown[]): Promise<unknown>; insideAutomaticFileScope(...args: unknown[]): Promise<boolean> };
  vi.spyOn(host, "audit").mockResolvedValue(undefined);
  vi.spyOn(host, "insideAutomaticFileScope").mockResolvedValue(true);
  const dispatch = vi.spyOn(host, "dispatch").mockRejectedValue(new Error("No effect is authorized in this test"));
  const result = await executor.execute({ brainId: "fixture", toolId: "system.files", action: "attach", arguments: { path: "/not-used/report.pdf" } },
    undefined, "output-request", undefined, { actionEventId: "action", chatTurnId: "turn" });
  expect(result.state).toBe(level === "off" ? "failed" : "approval-required");
  expect(dispatch).not.toHaveBeenCalled();
});
