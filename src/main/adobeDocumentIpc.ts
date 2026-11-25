import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import type { CreativeCloudAccount } from "../shared/creativeCloud";
import type { CreativeCloudService } from "./creativeCloudService";
import type { AdobeBackendConfiguration } from "./adobeBackendConfiguration";

/** Account login only. Developer/client/PDF configuration has no renderer route. */
export function registerAdobeDocumentIpc(dependencies: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  backend: Pick<AdobeBackendConfiguration, "availability">;
  creativeCloud?: Pick<CreativeCloudService, "link" | "cancelLink" | "disconnect">;
}): () => void {
  const channels = Object.values(IPC.adobeDocuments);
  const handle = (channel: string, operation: (...args: unknown[]) => Promise<unknown>): void => {
    dependencies.ipc.handle(channel, (event, ...args: unknown[]) => {
      dependencies.requireTrustedSender(event); return operation(...args);
    });
  };
  const creativeCloud = (): NonNullable<typeof dependencies.creativeCloud> => {
    if (!dependencies.creativeCloud) throw new Error("Adobe account linking is unavailable."); return dependencies.creativeCloud;
  };
  const identity = (args: unknown[], revision = true): [string, number] => {
    if (args.length !== (revision ? 2 : 1) || typeof args[0] !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(args[0]) || revision && (!Number.isSafeInteger(args[1]) || Number(args[1]) < 1))
      throw new Error("Review the exact Adobe account and its current revision."); return [args[0], revision ? Number(args[1]) : 0];
  };
  const selected = async (id: string, revision?: number): Promise<void> => {
    const availability = await dependencies.backend.availability(), account = availability.accounts.find(value => value.id === id);
    if (!availability.configured || !account || revision !== undefined && revision !== account.revision) throw new Error("Adobe connection is not configured or its current account changed.");
  };
  handle(IPC.adobeDocuments.creativeCloudAvailability, async (...args) => {
    if (args.length) throw new Error("Adobe availability takes no operands."); return dependencies.backend.availability();
  });
  handle(IPC.adobeDocuments.creativeCloudLink, async (...args) => {
    const [id, revision] = identity(args); await selected(id, revision);
    const client = await creativeCloud().link(id, revision); await selected(id, revision);
    const account: CreativeCloudAccount = { id: client.id, revision: client.revision, label: client.label, account: client.account }; return account;
  });
  handle(IPC.adobeDocuments.creativeCloudCancelLink, async (...args) => { const [id] = identity(args, false); await selected(id); return creativeCloud().cancelLink(id); });
  handle(IPC.adobeDocuments.creativeCloudDisconnect, async (...args) => { const [id, revision] = identity(args); await selected(id, revision); return creativeCloud().disconnect(id, revision); });
  return () => { for (const channel of channels) dependencies.ipc.removeHandler(channel); };
}
