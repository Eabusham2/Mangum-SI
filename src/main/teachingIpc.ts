import type { IpcMain, IpcMainInvokeEvent } from "electron";
import type { BrainService } from "./brainService";
import { normalizeTeachFactRequest } from "./teachFactContract";
import { IPC } from "../shared/ipc";

export function registerTeachingIpc(deps: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  service: Pick<BrainService, "teachFact">;
}): () => void {
  deps.ipc.handle(IPC.teaching.teach, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Teach requires one short fact request.");
    return deps.service.teachFact(normalizeTeachFactRequest(args[0]));
  });
  return () => deps.ipc.removeHandler(IPC.teaching.teach);
}
