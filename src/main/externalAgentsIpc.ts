import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import type { CliModelClient } from "./cliModelClient";
import type { CliModelLoginRequest, CliModelProvider } from "../shared/cliModels";
import { isCliModelProvider } from "../shared/cliModels";
import type { ExternalAgentService } from "./externalAgentService";

export function registerExternalAgentsIpc(options: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  agents: ExternalAgentService;
  cli: CliModelClient;
}) {
  const channels: string[] = [], pending = new Map<string, AbortController>();
  const handle = (channel: string, handler: (event: IpcMainInvokeEvent, ...args: any[]) => unknown) => {
    options.ipc.handle(channel, (event, ...args) => { options.requireTrustedSender(event); return handler(event, ...args); }); channels.push(channel);
  };
  const group = IPC.externalAgents;
  handle(group.start, (_event, brainId, input) => options.agents.start(brainId, input));
  for (const action of ["send", "steer", "continue", "approve", "cancel", "list", "history"] as const)
    handle(group[action], (_event, ...args) => (options.agents[action] as (...args: any[]) => unknown).apply(options.agents, args));
  const checked = (provider: unknown): CliModelProvider => {
    if (!isCliModelProvider(provider)) throw new Error("Choose a supported installed CLI connection."); return provider;
  };
  handle(IPC.cliModels.status, (_event, provider, executable) => options.cli.status(checked(provider), new AbortController().signal, executable));
  handle(IPC.cliModels.login, async (event, request: CliModelLoginRequest) => {
    const provider = checked(request?.provider), key = `${event.sender.id}:${provider}`;
    if (pending.has(key)) throw new Error("This CLI sign-in is already in progress.");
    const controller = new AbortController(); pending.set(key, controller);
    const stop = () => controller.abort(new Error("The sign-in window closed.")); event.sender.once("destroyed", stop);
    try { return await options.cli.login(request, progress => {
      if (!event.sender.isDestroyed()) event.sender.send(IPC.cliModels.progress, progress);
    }, controller.signal); }
    finally { pending.delete(key); event.sender.removeListener("destroyed", stop); }
  });
  handle(IPC.cliModels.cancel, (event, provider) => { pending.get(`${event.sender.id}:${checked(provider)}`)?.abort(new Error("Sign-in cancelled.")); });
  return () => { for (const controller of pending.values()) controller.abort(new Error("Studio is closing.")); pending.clear();
    for (const channel of channels) options.ipc.removeHandler(channel); };
}
