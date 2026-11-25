import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import type { PluginApplicationApi, PluginApplicationConfigureRequest, PluginApplicationInvokeRequest } from "../shared/pluginApplication";
import { RUNTIME_SHA, runtimeId } from "./pluginRuntimeValidation";

/** Only the trusted Studio bridge may configure or invoke full-application code. */
export function registerPluginApplicationIpc(deps: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  service: PluginApplicationApi;
}): () => void {
  const identity = (args: unknown[]): [string, string] => {
    const id = runtimeId(args[0]), hash = args[1];
    if (typeof hash !== "string" || !RUNTIME_SHA.test(hash)) throw new Error("Application add-ons require an exact immutable package checksum.");
    return [id, hash];
  };
  const deliver = async <T>(event: IpcMainInvokeEvent, operation: Promise<T>): Promise<T> => {
    const result = await operation; deps.requireTrustedSender(event); return result;
  };
  deps.ipc.handle(IPC.pluginApplication.inspect, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 2) throw new Error("Application inspection requires one add-on and package checksum.");
    return deliver(event, deps.service.inspect(...identity(args)));
  });
  deps.ipc.handle(IPC.pluginApplication.configure, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Application configuration requires one revision-bound settings request.");
    return deliver(event, deps.service.configure(args[0] as PluginApplicationConfigureRequest));
  });
  deps.ipc.handle(IPC.pluginApplication.invoke, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Application invocation requires one exact module action request.");
    return deliver(event, deps.service.invoke(args[0] as PluginApplicationInvokeRequest));
  });
  deps.ipc.handle(IPC.pluginApplication.revoke, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 3 || typeof args[2] !== "number" || !Number.isSafeInteger(args[2]) || args[2] < 0)
      throw new Error("Application revocation requires its exact settings revision.");
    return deliver(event, deps.service.revoke(...identity(args), args[2]));
  });
  deps.ipc.handle(IPC.pluginApplication.reset, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1 || !deps.service.reset) throw new Error("Application recovery requires one exact reset request.");
    return deliver(event, deps.service.reset(args[0] as { expectedRecoveryToken: string }));
  });
  return () => { for (const channel of Object.values(IPC.pluginApplication)) deps.ipc.removeHandler(channel); };
}
