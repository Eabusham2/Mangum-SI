import { describe, expect, it, vi } from "vitest";
import type { ActionEvent, OmniApi } from "../src/shared/types";
import type { ToolDescriptionPage } from "../src/shared/toolDescriptions";
import type { PluginEvent } from "../src/shared/plugins";
import type { PluginRuntimeEvent } from "../src/shared/pluginRuntime";
import type { McpCapabilityEvent } from "../src/shared/mcpCapabilities";
import { observeToolActivityDescriptions } from "../src/renderer/src/toolActivityMetadata";

const page = (brainId = "one"): ToolDescriptionPage => ({ brainId, tools: [{ id: "plugin.my.clock", label: "My clock", source: "external",
  actions: ["set_alarm"], actionTitles: { set_alarm: "Set alarm" }, inputSchema: { privateSchemaBody: "not retained in UI" } }] });
const flush = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };
function fixture() {
  const listeners: { runtime?: (event: PluginRuntimeEvent) => void; plugin?: (event: PluginEvent) => void;
    action?: (event: ActionEvent) => void; mcp?: (event: McpCapabilityEvent) => void } = {};
  const disposers = Array.from({ length: 4 }, () => vi.fn());
  const descriptions = vi.fn(async (_id: string): Promise<ToolDescriptionPage> => page());
  const execute = vi.fn(), setPermission = vi.fn();
  const api = { tool: { descriptions, execute, setPermission },
    pluginRuntime: { onEvent: (handler: NonNullable<typeof listeners.runtime>) => { listeners.runtime = handler; return disposers[0]; } },
    plugins: { onEvent: (handler: NonNullable<typeof listeners.plugin>) => { listeners.plugin = handler; return disposers[1]; } },
    mcp: { onCapabilityEvent: (handler: NonNullable<typeof listeners.mcp>) => { listeners.mcp = handler; return disposers[2]; } },
    chat: { onAction: (handler: NonNullable<typeof listeners.action>) => { listeners.action = handler; return disposers[3]; } }
  } as unknown as OmniApi;
  return { api, descriptions, listeners, disposers, execute, setPermission };
}
const action = (toolId = "new.tool", brainId = "one") => ({ brainId, action: { toolId } }) as ActionEvent;

describe("workspace-scoped tool activity descriptions", () => {
  it("loads labels once, keeps schemas out of state and never executes or grants a tool", async () => {
    const f = fixture(), changed = vi.fn();
    const stop = observeToolActivityDescriptions(f.api, "one", changed);
    await flush();
    expect(f.descriptions).toHaveBeenCalledExactlyOnceWith("one");
    expect([...changed.mock.calls[0]![0].values()]).toEqual([{ id: "plugin.my.clock", label: "My clock", actionTitles: { set_alarm: "Set alarm" } }]);
    f.listeners.action!(action("plugin.my.clock")); await flush();
    expect(f.descriptions).toHaveBeenCalledTimes(1);
    expect(f.execute).not.toHaveBeenCalled(); expect(f.setPermission).not.toHaveBeenCalled();
    stop(); for (const dispose of f.disposers) expect(dispose).toHaveBeenCalledTimes(1);
  });
  it("refreshes live custom/MCP metadata, but ignores unrelated brains and semantic-learning activity", async () => {
    const f = fixture(), changed = vi.fn(), stop = observeToolActivityDescriptions(f.api, "one", changed);
    await flush();
    f.listeners.runtime!({ brainId: "two", kind: "tools" } as PluginRuntimeEvent);
    f.listeners.plugin!({ brainId: "one", type: "semantic-learning" } as PluginEvent);
    f.listeners.mcp!({ brainId: "one", kind: "resource-updated" } as McpCapabilityEvent);
    f.listeners.action!(action("unknown", "two")); await flush();
    expect(f.descriptions).toHaveBeenCalledTimes(1);
    f.listeners.runtime!({ brainId: "one", kind: "tools" } as PluginRuntimeEvent); await flush();
    f.listeners.plugin!({ type: "catalog" } as PluginEvent); await flush();
    f.listeners.mcp!({ brainId: "one", kind: "tools-list-changed" } as McpCapabilityEvent); await flush();
    expect(f.descriptions).toHaveBeenCalledTimes(4);
    f.listeners.action!(action()); await flush(); f.listeners.action!(action()); await flush();
    expect(f.descriptions).toHaveBeenCalledTimes(5);
    stop();
  });
  it("coalesces registry bursts and fences late/wrong-owner results after navigation", async () => {
    const f = fixture(), changed = vi.fn();
    let resolve!: (value: ToolDescriptionPage) => void;
    f.descriptions.mockImplementationOnce(() => new Promise(done => { resolve = done; }));
    const stop = observeToolActivityDescriptions(f.api, "one", changed);
    for (let i = 0; i < 10; i++) f.listeners.runtime!({ brainId: "one", kind: "tools" } as PluginRuntimeEvent);
    expect(f.descriptions).toHaveBeenCalledTimes(1);
    resolve(page()); await flush(); expect(f.descriptions).toHaveBeenCalledTimes(2);
    stop();
    f.descriptions.mockImplementationOnce(() => new Promise(done => { resolve = done; }));
    const previousCalls = changed.mock.calls.length, stopNext = observeToolActivityDescriptions(f.api, "one", changed);
    stopNext(); resolve(page()); await flush(); expect(changed).toHaveBeenCalledTimes(previousCalls);
    f.descriptions.mockResolvedValueOnce(page("two"));
    const stopWrong = observeToolActivityDescriptions(f.api, "one", changed); await flush();
    expect(changed).toHaveBeenCalledTimes(previousCalls); stopWrong();
  });
  it("keeps fallback labels available when optional metadata is unavailable", async () => {
    const changed = vi.fn(); observeToolActivityDescriptions(undefined, "one", changed)();
    const f = fixture(); f.descriptions.mockRejectedValueOnce(new Error("not currently available"));
    const stop = observeToolActivityDescriptions(f.api, "one", changed); await flush();
    expect(changed).not.toHaveBeenCalled();
    f.listeners.action!(action()); await flush(); expect(changed).toHaveBeenCalledTimes(1); stop();
  });
  it("retains only the declared local tool/action glyph metadata with the labels", async () => {
    const f = fixture(), changed = vi.fn(), response = page();
    response.tools[0]!.icon = { kind: "builtin", name: "clock" };
    response.tools[0]!.actionIcons = { set_alarm: { kind: "svg", paths: ["M3 12 L21 12"] } };
    f.descriptions.mockResolvedValueOnce(response);
    const stop = observeToolActivityDescriptions(f.api, "one", changed); await flush();
    expect(changed.mock.calls[0]![0].get("plugin.my.clock")).toEqual({ id: "plugin.my.clock", label: "My clock",
      actionTitles: { set_alarm: "Set alarm" }, icon: { kind: "builtin", name: "clock" },
      actionIcons: { set_alarm: { kind: "svg", paths: ["M3 12 L21 12"] } } });
    stop();
  });
});
