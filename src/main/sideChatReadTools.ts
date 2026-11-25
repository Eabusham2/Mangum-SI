import { UtilityService } from "./utilityService";
import { hostClockSnapshot } from "./hostClock";
import type { ToolPermissionRecord } from "../shared/types";

type SideRead = { toolId: "system.time" } | { toolId: "utility.calculate"; expression: string };
export function sideReadRequest(text: string): SideRead | undefined {
  if (text.trim() === "@side-time") return { toolId: "system.time" };
  const expression = /^@side-calc ([0-9a-zA-Z()+*/.^% _-]{1,1024})$/.exec(text.trim())?.[1];
  return expression ? { toolId: "utility.calculate", expression } : undefined;
}
export const sideReadTools = (permissions: ToolPermissionRecord[]) =>
  (["system.time", "utility.calculate"] as const).filter(id =>
    permissions.some(value => value.toolId === id && (value.level === "auto" || value.level === "full")));

/** No arbitrary dispatch, external reviewer, plugin, filesystem or resource setter. */
export async function executeSideRead(request: SideRead, permissions: ToolPermissionRecord[], signal: AbortSignal): Promise<string> {
  signal.throwIfAborted();
  if (!sideReadTools(permissions).includes(request.toolId)) return "This read-only tool is not allowed by the main brain's permissions.";
  if (request.toolId === "system.time") {
    const value = hostClockSnapshot();
    return JSON.stringify({ local: value.local, utc: value.utc, timeZone: value.timeZone });
  }
  try {
    return JSON.stringify(await new UtilityService().execute("utility.calculate", "evaluate", { expression: request.expression }, signal));
  } catch (error) {
    signal.throwIfAborted();
    return JSON.stringify({ error: error instanceof Error ? error.message : String(error) });
  }
}
