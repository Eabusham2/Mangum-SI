import type { IpcMain, IpcMainInvokeEvent, WebContents } from "electron";
import { IPC } from "../shared/ipc";
import type { StarterMaterialAttachRequest } from "../shared/starterMaterials";
import type { StarterMaterialsService } from "./starterMaterials";

export function registerStarterMaterialsIpc(deps: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  service: StarterMaterialsService;
}): () => void {
  const owners = new Map<number, { sender: WebContents; closed: () => void; navigated: (...args: unknown[]) => void }>();
  const bindOwner = (sender: WebContents): void => {
    if (owners.has(sender.id)) return;
    const closed = (): void => { deps.service.cancelOwner(sender.id); owners.delete(sender.id); };
    const navigated = (...args: unknown[]): void => { if (args[3] === true) deps.service.cancelOwner(sender.id); };
    sender.once("destroyed", closed); sender.on("did-start-navigation", navigated);
    owners.set(sender.id, { sender, closed, navigated });
  };
  deps.ipc.handle(IPC.starterMaterials.catalog, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event); if (args.length) throw new Error("Catalog takes no arguments."); return deps.service.catalog();
  });
  deps.ipc.handle(IPC.starterMaterials.attach, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event); if (args.length !== 1) throw new Error("Material attachment takes one request.");
    bindOwner(event.sender);
    return deps.service.attach(event.sender.id, args[0] as StarterMaterialAttachRequest, progress => {
      if (!event.sender.isDestroyed()) event.sender.send(IPC.starterMaterials.progress, progress);
    });
  });
  deps.ipc.handle(IPC.starterMaterials.cancel, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event); if (args.length !== 1) throw new Error("Material cancellation takes one request id.");
    return deps.service.cancel(event.sender.id, args[0] as string);
  });
  return () => {
    deps.service.close();
    for (const { sender, closed, navigated } of owners.values()) {
      sender.removeListener("destroyed", closed); sender.removeListener("did-start-navigation", navigated);
    }
    owners.clear();
    for (const channel of [IPC.starterMaterials.catalog, IPC.starterMaterials.attach, IPC.starterMaterials.cancel]) deps.ipc.removeHandler(channel);
  };
}
