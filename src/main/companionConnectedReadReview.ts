import { creativeCloudRequiredToolIds } from "../shared/creativeCloud";

const record = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const resource = (value: unknown): boolean => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9:._-]{0,255}$/.test(value);
const integer = (value: unknown, min: number, max = Number.MAX_SAFE_INTEGER): boolean =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= min && value <= max;
const only = (value: Record<string, unknown>, names: readonly string[]) => Object.keys(value).every(key => names.includes(key));

/** Eligibility for a paired review, not the backend's path or provider authorization. */
export function companionConnectedReadPermissions(toolId: string, action: string, value: unknown): readonly string[] | undefined {
  if (!record(value)) return;
  if (toolId === "user.vault" && action === "read") {
    if (!only(value, ["path"])) return;
    const path = value.path;
    if (path !== undefined && (typeof path !== "string" || !/\.(md|markdown|txt)$/i.test(path) ||
        /[\\:\u0000-\u001f\u007f]/u.test(path) || path.split("/").some(part => !part || part.startsWith(".")))) return;
    return ["user.vault", "system.files"];
  }
  if (toolId !== "adobe.creative-cloud" || !["libraries", "library", "elements", "element"].includes(action) ||
      !resource(value.clientId) || !integer(value.expectedRevision, 0)) return;
  const paging = action === "libraries" || action === "elements";
  const fields = ["clientId", "expectedRevision", ...(action === "libraries" ? [] : ["libraryId"]),
    ...(action === "element" ? ["elementId"] : []), ...(paging ? ["start", "limit"] : [])];
  if (!only(value, fields) || action !== "libraries" && !resource(value.libraryId) ||
      action === "element" && !resource(value.elementId) ||
      paging && (value.start !== undefined && !integer(value.start, 0) ||
        value.limit !== undefined && !integer(value.limit, 1, action === "libraries" ? 10 : 100))) return;
  return creativeCloudRequiredToolIds(action);
}

export function companionConnectedReadReview(output: unknown, toolId: string, action: string, args: unknown) {
  const expected = companionConnectedReadPermissions(toolId, action, args);
  if (!expected || !record(output) || Object.keys(output).sort().join(",") !== "detail,kind,permissionSources" ||
      output.kind !== "connected-app-access" || typeof output.detail !== "string" ||
      !Array.isArray(output.permissionSources) || output.permissionSources.length !== expected.length) return;
  const permissionSources = [];
  for (const [index, permission] of output.permissionSources.entries()) {
    if (!record(permission) || Object.keys(permission).sort().join(",") !== "level,toolId" ||
        permission.toolId !== expected[index] || typeof permission.level !== "string" ||
        !["ask", "auto", "full"].includes(permission.level)) return;
    permissionSources.push({ toolId: expected[index], level: permission.level });
  }
  return { operation: "read-only", permissionSources };
}
