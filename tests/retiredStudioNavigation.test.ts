/** Source and fake-host contracts only: no engine, repository brain or UI. */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, it, vi } from "vitest";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { ToolExecutor } from "../src/main/toolExecutor";
import type { BrainDocument, ToolExecutionResult } from "../src/shared/types";

const source = (path: string): string => readFileSync(resolve(import.meta.dirname, "..", path), "utf8");

it("retires navigation from available schemas and teaching while retaining imagination", async () => {
  const catalog = JSON.parse(source("tools/catalog.json")) as { tools: Array<{ id: string }> };
  expect(catalog.tools.map(tool => tool.id)).not.toContain("studio.ui");
  expect(catalog.tools.map(tool => tool.id)).toContain("modality.imagine");
  const schemas = BrainService.prototype.neuralToolSchemas.call({
    externalToolSchemas: new Map([["studio.ui", { actions: ["open-creativity"] }]])
  } as unknown as BrainService, { toolPermissions: [{ toolId: "studio.ui", label: "Old creativity page", level: "full", updatedAt: "2026-10-01T00:00:00Z" }] } as BrainDocument);
  expect(schemas.map(schema => schema.id)).not.toContain("studio.ui");
  expect(schemas.map(schema => schema.id)).toContain("studio.settings");
  const permissions = await BrainService.prototype.listToolPermissions.call({
    repository: { toolPermissionSnapshot: async () => ({ records: [{ toolId: "studio.ui", label: "Old creativity page", level: "full" }] }) }
  } as unknown as BrainService, "fixture");
  expect(permissions.map(permission => permission.toolId)).not.toContain("studio.ui");
  for (const path of ["engine/omni_core/native_curriculum.py", "engine/omni_core/capability_rehearsal.py"]) {
    expect(source(path)).not.toMatch(/studio\.ui|open-creativity|creativity workspace|imagination studio/);
    expect(source(path)).toContain("modality.imagine");
  }
});

it("cannot revive removed navigation with an old Full grant", async () => {
  const service = { listToolPermissions: vi.fn(async () => [{ toolId: "studio.ui", level: "full" }]) } as unknown as BrainService;
  const executor = new ToolExecutor(service, {} as RuntimeJobManager);
  const host = executor as unknown as { audit(...args: unknown[]): Promise<void>; dispatch(...args: unknown[]): Promise<unknown> };
  vi.spyOn(host, "audit").mockResolvedValue(undefined);
  const dispatch = vi.spyOn(host, "dispatch");
  const result = await executor.execute({ brainId: "fixture", toolId: "studio.ui", action: "open-creativity", arguments: {} });
  expect(result).toMatchObject({ state: "failed", error: expect.stringContaining("workspace was retired") });
  expect(result.output).toBeUndefined();
  expect(dispatch).not.toHaveBeenCalled();
});

it("still delivers an exact retained historical receipt without executing navigation again", async () => {
  const retained: ToolExecutionResult = { id: "saved-effect", toolId: "studio.ui", action: "open-creativity", state: "complete",
    startedAt: "2026-10-01T00:00:00Z", finishedAt: "2026-10-01T00:00:01Z",
    output: { workspace: "creativity", view: "imagine", local: true, reversible: true } };
  const service = { recoverCompletedNativeEffect: vi.fn(async () => retained) } as unknown as BrainService;
  const executor = new ToolExecutor(service, {} as RuntimeJobManager);
  const host = executor as unknown as { audit(...args: unknown[]): Promise<void>; dispatch(...args: unknown[]): Promise<unknown> };
  vi.spyOn(host, "audit").mockResolvedValue(undefined);
  const dispatch = vi.spyOn(host, "dispatch");
  const completed = vi.fn(async () => undefined);
  const result = await executor.execute({ brainId: "fixture", toolId: "studio.ui", action: "open-creativity", arguments: {} },
    undefined, "restored-turn", completed, { actionEventId: "restored-action", chatTurnId: "restored-turn", nativeActionId: "a".repeat(32) });
  expect(result).toBe(retained);
  expect(completed).toHaveBeenCalledWith(retained);
  expect(dispatch).not.toHaveBeenCalled();
});
