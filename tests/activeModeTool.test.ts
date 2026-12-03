import { describe, expect, it, vi } from "vitest";
import { ActiveModeToolService, setActiveModeAtBoundary } from "../src/main/activeModeTool";
import type { BrainRepository } from "../src/main/brainRepository";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import { ToolExecutor } from "../src/main/toolExecutor";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { declaredClockCapabilityPack } from "../src/main/clockCapabilityPack";
import { DEFAULT_CONFIG } from "../src/shared/types";

function fixture() {
  let enabled = false;
  const repository = { get: vi.fn(async () => ({ id: "selected", config: { idleCognition: enabled } })),
    setActiveMode: vi.fn(async (_id: string, next: boolean) => { enabled = next; return {
      schemaVersion: 1, brain: { id: "selected", config: { idleCognition: next } }, enabled: next,
      deactivated: [], updatedAt: "2026-10-20T00:00:00Z"
    }; }) } as unknown as Pick<BrainRepository, "get" | "setActiveMode">;
  return { repository, change: (next: boolean) => { enabled = next; } };
}

describe("permissioned conversational Active mode (inert host only)", () => {
  it("inspects and sets actual saved state without loading a model or exposing another instance", async () => {
    const { repository } = fixture(), cancel = vi.fn(async () => undefined), current = vi.fn(async () => undefined);
    const service = new ActiveModeToolService(repository, cancel), signal = new AbortController().signal;
    expect(await service.execute("selected", "status", {}, signal, current)).toMatchObject({ enabled: false, modelLoadedByAction: false });
    const result = await service.execute("selected", "set", { enabled: true, expectedEnabled: false }, signal, current);
    expect(cancel).not.toHaveBeenCalled(); expect(repository.setActiveMode).toHaveBeenCalledWith("selected", true);
    expect(result).toMatchObject({ enabled: true, otherInstancesDeactivated: 0, grantsChanged: false, modelLoadedByAction: false });
    expect(JSON.stringify(result)).not.toMatch(/private-other|Never expose/);
    await service.execute("selected", "set", { enabled: false, expectedEnabled: true }, signal, current);
    expect(cancel).toHaveBeenCalledExactlyOnceWith("selected");
  });

  it("rejects coercion, unknown authority arguments and stale inspected state", async () => {
    const f = fixture(), service = new ActiveModeToolService(f.repository, async () => undefined), signal = new AbortController().signal;
    for (const args of [{ enabled: "true", expectedEnabled: false }, { enabled: true }, { enabled: true, expectedEnabled: false, brainId: "other" }])
      await expect(service.execute("selected", "set", args, signal, async () => undefined)).rejects.toThrow(/explicit/);
    f.change(true);
    await expect(service.execute("selected", "set", { enabled: false, expectedEnabled: false }, signal, async () => undefined)).rejects.toThrow(/changed/);
    expect(f.repository.setActiveMode).not.toHaveBeenCalled();
  });

  it("rechecks permission and newer human state after the optional cycle safe boundary", async () => {
    const f = fixture(), changed = vi.fn(async () => { f.change(false); });
    f.change(true);
    await expect(setActiveModeAtBoundary(f.repository, changed, "selected", false, async () => undefined, true)).rejects.toThrow(/changed while/);
    expect(f.repository.setActiveMode).not.toHaveBeenCalled();
    f.change(false); let checks = 0;
    await expect(setActiveModeAtBoundary(f.repository, async () => undefined, "selected", true,
      async () => { if (++checks === 2) throw new Error("revoked"); }, false)).rejects.toThrow("revoked");
    expect(f.repository.setActiveMode).not.toHaveBeenCalled();
  });

  it("aborted requests never change saved state", async () => {
    const f = fixture(), controller = new AbortController(); controller.abort();
    await expect(new ActiveModeToolService(f.repository, async () => undefined).execute("selected", "set",
      { enabled: true, expectedEnabled: false }, controller.signal, async () => undefined)).rejects.toThrow();
    expect(f.repository.get).not.toHaveBeenCalled(); expect(f.repository.setActiveMode).not.toHaveBeenCalled();
  });

  it("publishes real permissioned native schemas and declared learning examples, not an auto settings bypass", () => {
    expect(DEFAULT_TOOL_PERMISSIONS.find(row => row.toolId === "studio.activity")?.level).toBe("ask");
    const schemas = BrainService.prototype.neuralToolSchemas.call({ externalToolSchemas: new Map() } as unknown as BrainService,
      { config: DEFAULT_CONFIG, toolPermissions: DEFAULT_TOOL_PERMISSIONS } as never);
    expect(schemas.find(row => row.id === "studio.activity")).toMatchObject({ grant: "ask", actions: ["status", "set"] });
    const pack = declaredClockCapabilityPack();
    expect(pack.id).toBe("host-clocks-scheduled-wakeups-5");
    expect(pack.records.filter(row => row.toolId === "studio.activity")).toHaveLength(3);
    expect(pack.executedHostActions).toBe(false);
  });

  it("uses the actual ToolExecutor dispatch and current authority callback", async () => {
    const f = fixture(), service = new ActiveModeToolService(f.repository, async () => undefined);
    const executor = new ToolExecutor({} as BrainService, {} as RuntimeJobManager);
    executor.setActiveModeService(service);
    const current = vi.fn(async () => undefined);
    const dispatch = executor as unknown as { dispatch(...args: unknown[]): Promise<unknown> };
    const result = await dispatch.dispatch({ brainId: "selected", toolId: "studio.activity", action: "set",
      arguments: { enabled: true, expectedEnabled: false } }, new AbortController().signal,
      "host-request", undefined, "ask", "host-policy", undefined, "turn", undefined, current);
    expect(result).toMatchObject({ enabled: true, grantsChanged: false }); expect(current).toHaveBeenCalledTimes(3);
  });
});
