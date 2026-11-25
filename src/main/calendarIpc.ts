import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import type { CalendarConnectionSave } from "../shared/calendar";
import type { CalendarService } from "./calendarService";
import { calendarId, calendarInteger } from "./calendarProvider";

export function registerCalendarIpc(deps: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  service: Pick<CalendarService, "list" | "save" | "connect" | "cancelConnect" | "disconnect" | "remove">;
}): () => void {
  deps.ipc.handle(IPC.calendars.list, (event, ...args: unknown[]) => { deps.requireTrustedSender(event); if (args.length) throw new Error("Calendar list takes no arguments."); return deps.service.list(); });
  deps.ipc.handle(IPC.calendars.save, (event, ...args: unknown[]) => { deps.requireTrustedSender(event); if (args.length !== 1) throw new Error("Calendar save takes one trusted settings object."); return deps.service.save(args[0] as CalendarConnectionSave); });
  deps.ipc.handle(IPC.calendars.cancelConnect, (event, ...args: unknown[]) => { deps.requireTrustedSender(event); if (args.length !== 1) throw new Error("Calendar cancel takes one connection id."); return deps.service.cancelConnect(calendarId(args[0])); });
  for (const action of ["connect", "disconnect", "remove"] as const) {
    deps.ipc.handle(IPC.calendars[action], (event, ...args: unknown[]) => { deps.requireTrustedSender(event); if (args.length !== 2) throw new Error("Calendar connection changes require their exact current revision."); return deps.service[action](calendarId(args[0]), calendarInteger(args[1], 1)); });
  }
  return () => { for (const channel of Object.values(IPC.calendars)) deps.ipc.removeHandler(channel); };
}
