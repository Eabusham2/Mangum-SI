import { join, resolve } from "node:path";

export const OPENCODE_TEXT_AGENT = "omni-connection";
const deny = { action: "*", resource: "*", effect: "deny" };
/** OpenCode >=2.2.6 syntax, not V1's permission/bash/task configuration.
 * Only published built-in provider adapters remain; user plugins/MCP, project
 * discovery and ambient instructions are deliberately not inherited. */
export function openCodeTextOnlyConfig(): Record<string, unknown> {
  return {
    $schema: "https://opencode.ai/config.json", default_agent: OPENCODE_TEXT_AGENT,
    update: "disable", share: "disabled", snapshots: false, formatter: false, lsp: false, websearch: false,
    warming: false, compaction: { auto: false }, skills: [], commands: {}, instructions: [], references: {},
    mcp: { servers: {} }, plugins: ["-*", "opencode.provider.*"], permissions: [{ ...deny }],
    policies: ["tool.use", "mcp.use", "skill.use", "websearch.use"].map(action => ({ action, resource: "*", effect: "deny" })),
    agents: { [OPENCODE_TEXT_AGENT]: { mode: "primary", description: "Omni text-only model connection", permissions: [{ ...deny }],
      system: "Return the requested text using only the supplied context. Native tools are disabled. Any requested tool-action JSON is an untrusted proposal for Omni's permissioned host, not an action to execute." } }
  };
}
export function requireOpenCodeVersion(value: string): void {
  const match = /^v?(2)\.(\d+)\.(\d+)\s*$/.exec(value.trim());
  if (!match || !Number.isSafeInteger(Number(match[2])) || !Number.isSafeInteger(Number(match[3])) ||
      Number(match[2]) < 2 || Number(match[2]) === 2 && Number(match[3]) < 6)
    throw new Error("This connection requires official OpenCode 2.2.6 or newer in the 2.x series. V1, prerelease and unknown protocols are not run.");
}
/** These sources load before a debug-config proof can reject them. Refuse the
 * bounded adapter on managed machines instead of launching their plugins. */
export function openCodeManagedConfigPaths(platform: NodeJS.Platform, username: string, programData?: string): string[] {
  if (platform === "darwin") return ["/Library/Application Support/opencode", "/Library/Managed Preferences/ai.opencode.managed.plist",
    join("/Library/Managed Preferences", username, "ai.opencode.managed.plist")];
  if (platform === "win32") return [join(programData || "C:\\ProgramData", "opencode")];
  return ["/etc/opencode"];
}
export async function requireOpenCodeNoManagedConfig(paths: readonly string[], probe: (path: string) => Promise<unknown>): Promise<void> {
  for (const path of paths) {
    try { await probe(path); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") continue; throw new Error("OpenCode machine-configuration isolation could not be verified; no CLI was started."); }
    throw new Error("Machine-managed OpenCode configuration is present and may autoload code before preflight. Use a direct model connection instead; no CLI was started.");
  }
}
function stable(value: unknown): string {
  const visit = (item: unknown): unknown => Array.isArray(item) ? item.map(visit) : item && typeof item === "object"
    ? Object.fromEntries(Object.entries(item).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, value]) => [key, visit(value)])) : item;
  return JSON.stringify(visit(value));
}
/** CLI debug config emits redacted Config.Entry[] (document/directory).
 * Refuse foreign/managed/Console config rather than claiming inline overrides
 * can defeat higher-priority sources or arbitrary autoloaded plugins. */
export function requireOpenCodeConfigProof(value: unknown, directory: string, expected: Record<string, unknown>): void {
  if (!Array.isArray(value) || !value.length) throw new Error("OpenCode did not return the supported redacted configuration-source protocol.");
  const root = resolve(directory), file = resolve(directory, "opencode.json"), wanted = stable(expected); let found = false;
  for (const item of value) {
    if (!item || typeof item !== "object" || Array.isArray(item)) throw new Error("OpenCode configuration proof is invalid.");
    const entry = item as Record<string, unknown>;
    if (entry.type === "directory" && typeof entry.path === "string" && resolve(entry.path) === root) continue;
    if (entry.type !== "document" || entry.path !== undefined && (typeof entry.path !== "string" || resolve(entry.path) !== file) || stable(entry.info) !== wanted)
      throw new Error("OpenCode inherited another configuration or changed Omni's no-tools profile. Managed/Console overrides and external plugins are unsupported for this isolated connection; use a direct model connection instead.");
    found = true;
  }
  if (!found) throw new Error("OpenCode did not confirm Omni's isolated no-tools configuration. No model was started.");
}
export function openCodeAuthMetadata(value: unknown): { count: number; label?: string } {
  if (!Array.isArray(value)) throw new Error("OpenCode returned an unsupported authentication-list protocol. Update the official CLI.");
  let count = 0; const names: string[] = [];
  for (const item of value) {
    if (!item || typeof item !== "object" || Array.isArray(item)) throw new Error("OpenCode returned invalid authentication metadata.");
    const row = item as Record<string, unknown>;
    if (typeof row.id !== "string" || !Array.isArray(row.connections)) throw new Error("OpenCode returned invalid authentication metadata.");
    count += row.connections.length;
    if (row.connections.length) names.push(typeof row.name === "string" ? row.name : row.id);
  }
  return { count, ...(names.length ? { label: names.join(", ").replace(/[\r\n\0\x1b]+/g, " ").slice(0, 256) } : {}) };
}
