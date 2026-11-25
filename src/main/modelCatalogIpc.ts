import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import type { ModelCatalogApi, ModelCatalogExport, ModelCatalogImport, ModelCatalogPageQuery, ModelCatalogRemove, ModelCatalogSave, ModelCatalogScope } from "../shared/modelCatalog";

/** Catalog maintenance only: no credential, provider discovery, or model-dispatch endpoint. */
export function registerModelCatalogIpc(dependencies: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  service: ModelCatalogApi;
}): () => void {
  const handle = (channel: string, operands: number[], operation: (...args: unknown[]) => Promise<unknown>): void => {
    dependencies.ipc.handle(channel, (event, ...args: unknown[]) => {
      dependencies.requireTrustedSender(event);
      if (!operands.includes(args.length)) throw new Error("Model catalog request has unexpected operands.");
      return operation(...args);
    });
  };
  handle(IPC.modelCatalog.page, [1, 2], (scope, query) => dependencies.service.page(scope as ModelCatalogScope, query as ModelCatalogPageQuery | undefined));
  handle(IPC.modelCatalog.save, [1], request => dependencies.service.save(request as ModelCatalogSave));
  handle(IPC.modelCatalog.remove, [1], request => dependencies.service.remove(request as ModelCatalogRemove));
  handle(IPC.modelCatalog.import, [1], request => dependencies.service.import(request as ModelCatalogImport));
  handle(IPC.modelCatalog.export, [1], request => dependencies.service.export(request as ModelCatalogExport));
  return () => { for (const channel of Object.values(IPC.modelCatalog)) dependencies.ipc.removeHandler(channel); };
}
