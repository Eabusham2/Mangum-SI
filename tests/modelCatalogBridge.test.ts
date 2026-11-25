import { expect, it, vi } from "vitest";
import { registerModelCatalogIpc } from "../src/main/modelCatalogIpc";
import { IPC } from "../src/shared/ipc";
import type { ModelCatalogApi, ModelCatalogScope } from "../src/shared/modelCatalog";
import type { OmniApi } from "../src/shared/types";

const bridge = vi.hoisted(() => ({ invoke: vi.fn(async () => undefined), expose: vi.fn() }));
vi.mock("electron", () => ({ contextBridge: { exposeInMainWorld: bridge.expose },
  ipcRenderer: { invoke: bridge.invoke, on: vi.fn(), removeListener: vi.fn() }, webUtils: { getPathForFile: vi.fn() } }));
const scope: ModelCatalogScope = { owner: "advice", brainId: "owner", channel: "reviewer", provider: "openai-compatible-local", endpoint: "http://localhost:8080/v1" };

it("exposes typed local catalog operations without credentials or provider dispatch", async () => {
  await import("../src/preload/index");
  const api = bridge.expose.mock.calls.find(([name]) => name === "omni")?.[1] as OmniApi;
  await api.modelCatalog!.page(scope, { limit: 10 }); expect(bridge.invoke).toHaveBeenLastCalledWith(IPC.modelCatalog.page, scope, { limit: 10 });
  const save = { scope, expectedRevision: 0, id: "inert" }; await api.modelCatalog!.save(save); expect(bridge.invoke).toHaveBeenLastCalledWith(IPC.modelCatalog.save, save);
  const remove = { scope, expectedRevision: 1, id: "inert" }; await api.modelCatalog!.remove(remove); expect(bridge.invoke).toHaveBeenLastCalledWith(IPC.modelCatalog.remove, remove);
  const imported = { scope, expectedRevision: 2, mode: "merge" as const, contents: "{}" }; await api.modelCatalog!.import(imported); expect(bridge.invoke).toHaveBeenLastCalledWith(IPC.modelCatalog.import, imported);
  const exported = { scope, expectedRevision: 3 }; await api.modelCatalog!.export(exported); expect(bridge.invoke).toHaveBeenLastCalledWith(IPC.modelCatalog.export, exported);
  expect(api.modelCatalog).not.toHaveProperty("credential"); expect(api.modelCatalog).not.toHaveProperty("discoverModels"); expect(api.modelCatalog).not.toHaveProperty("start");
});

it("checks the current trusted renderer for each catalog IPC call and removes only its own handlers", async () => {
  const handlers = new Map<string, (...args: unknown[]) => unknown>();
  const ipc = { handle: vi.fn((channel: string, callback: (...args: unknown[]) => unknown) => { handlers.set(channel, callback); }), removeHandler: vi.fn((channel: string) => { handlers.delete(channel); }) };
  const page = vi.fn(async () => undefined), service = { page, save: vi.fn(), remove: vi.fn(), import: vi.fn(), export: vi.fn() } as unknown as ModelCatalogApi;
  let trusted = true;
  const close = registerModelCatalogIpc({ ipc: ipc as never, service, requireTrustedSender: () => { if (!trusted) throw new Error("Untrusted renderer"); } });
  await handlers.get(IPC.modelCatalog.page)!({}, scope); expect(page).toHaveBeenCalledWith(scope, undefined);
  trusted = false; expect(() => handlers.get(IPC.modelCatalog.page)!({}, scope)).toThrow("Untrusted"); expect(page).toHaveBeenCalledOnce();
  trusted = true; expect(() => handlers.get(IPC.modelCatalog.export)!({}, scope, "extra")).toThrow("operands");
  close(); expect(handlers.size).toBe(0); expect(ipc.removeHandler).toHaveBeenCalledTimes(5);
});
