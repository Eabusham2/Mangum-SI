import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import type { NativeAgentCoordinator } from "./nativeAgentCoordinator";
export function registerNativeAgentsIpc(options: { ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void; service: NativeAgentCoordinator }) {
  const handlers = {
    [IPC.agentForks.nativeList]: (parent: string) => options.service.list(parent),
    [IPC.agentForks.nativeMessage]: (parent: string, child: string, input: { requestId: string; text: string }) => options.service.message(parent, child, input),
    [IPC.agentForks.nativeMerge]: (parent: string, child: string, input: { requestId: string }) => options.service.queueMerge(parent, child, input),
    [IPC.agentForks.nativeStatus]: (parent: string, job: string) => options.service.status(parent, job),
    [IPC.agentForks.nativeJobs]: (parent: string) => options.service.jobs(parent),
    [IPC.agentForks.nativeCancel]: (parent: string, job: string) => options.service.cancel(parent, job)
  };
  for (const [channel, handler] of Object.entries(handlers)) options.ipc.handle(channel, (event, ...args) => {
    options.requireTrustedSender(event); return (handler as (...args: any[]) => unknown)(...args);
  });
  return () => { for (const channel of Object.keys(handlers)) options.ipc.removeHandler(channel); };
}
