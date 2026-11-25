import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import type { PluginBackendApi, PluginBackendConfigureRequest } from "../shared/pluginBackend";
import { RUNTIME_SHA, runtimeId } from "./pluginRuntimeValidation";

export function registerPluginBackendIpc(deps: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  service: PluginBackendApi;
}): () => void {
  const identity = (args: unknown[]): [string, string, string] => {
    const [brainId, pluginId, sha256] = args;
    if (typeof sha256 !== "string" || !RUNTIME_SHA.test(sha256)) throw new Error("Native backend review needs an exact immutable package checksum.");
    return [runtimeId(brainId), runtimeId(pluginId), sha256];
  };
  deps.ipc.handle(IPC.pluginBackend.inspect, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 3) throw new Error("Backend inspection requires a brain, add-on, and exact package checksum.");
    return deps.service.inspect(...identity(args));
  });
  deps.ipc.handle(IPC.pluginBackend.configure, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Backend configuration requires one exact revision-bound human settings request.");
    return deps.service.configure(args[0] as PluginBackendConfigureRequest);
  });
  deps.ipc.handle(IPC.pluginBackend.revoke, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 4 || !Number.isSafeInteger(args[3]) || (args[3] as number) < 0)
      throw new Error("Backend revocation requires its exact current settings revision.");
    return deps.service.revoke(...identity(args), args[3] as number);
  });
  return () => { for (const channel of Object.values(IPC.pluginBackend)) deps.ipc.removeHandler(channel); };
}
