import { expect, it, vi } from "vitest";
import { IPC } from "../src/shared/ipc";
import { DEFAULT_CONFIG, type OmniApi } from "../src/shared/types";

const bridge = vi.hoisted(() => ({ invoke: vi.fn(async () => undefined), expose: vi.fn() }));
vi.mock("electron", () => ({ contextBridge: { exposeInMainWorld: bridge.expose },
  ipcRenderer: { invoke: bridge.invoke, on: vi.fn(), removeListener: vi.fn() }, webUtils: { getPathForFile: vi.fn() } }));

it("forwards the exact held turn only when the existing settings save is scoped to RAM recovery", async () => {
  await import("../src/preload/index");
  const api = bridge.expose.mock.calls.find(([name]) => name === "omni")?.[1] as OmniApi;
  const config = { ...DEFAULT_CONFIG, systemRamMode: "manual" as const, systemRamSharePercent: 90 };
  const scope = { bestWorkRamTurnId: "retained-turn" };
  await api.brain.update("brain", config, scope);
  expect(bridge.invoke).toHaveBeenLastCalledWith(IPC.brain.update, "brain", config, scope);

  await api.brain.update("brain", config);
  expect(bridge.invoke).toHaveBeenLastCalledWith(IPC.brain.update, "brain", config);
});
