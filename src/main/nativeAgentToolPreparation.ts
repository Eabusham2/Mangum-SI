import { createHash } from "node:crypto";
import type { BrainDocument, ToolPermissionRecord } from "../shared/types";
import type { PermissionDecision } from "./toolExecutor";

interface NativeAgentToolPreparationPorts {
  brain(brainId: string): Promise<Pick<BrainDocument, "id" | "lineage" | "config">>;
  permissions(brainId: string): Promise<ToolPermissionRecord[]>;
  /** Installation-owned trusted fork marker, never an imported grant. */
  parentFor?(brainId: string): string | undefined | Promise<string | undefined>;
  requireRunnable(brainId: string): void;
  mcp(parentId: string, childId: string, signal: AbortSignal, current: () => Promise<void>): Promise<void>;
  plugins(childId: string, parentId: string, signal: AbortSignal, current: () => Promise<void>): Promise<void>;
}

/** One preparation path for synchronous self-forks and queued child messages.
 * This does not load models, grant tools, or copy live sessions/approval tokens. */
export function nativeAgentToolPreparation(ports: NativeAgentToolPreparationPorts) {
  const inherited = new Map<string, { parentId: string; toolIds: Set<string> }>();
  const prepare = async (childId: string, parentId: string, signal: AbortSignal): Promise<void> => {
    const current = async (): Promise<void> => {
      signal.throwIfAborted(); ports.requireRunnable(childId);
      if (childId === parentId) throw new Error("A self-fork needs its exact saved parent.");
      const child = await ports.brain(childId);
      if (child.id !== childId || child.lineage.parentId !== parentId) throw new Error("Self-fork tool inheritance belongs to another parent.");
      const parent = await ports.brain(parentId), permissions = await ports.permissions(parentId);
      if (parent.id !== parentId || parent.config.agentForkEnabled !== true ||
          !permissions.some(row => row.toolId === "agent.fork" && row.level !== "off"))
        throw new Error("Self-fork access is no longer enabled by its parent.");
      signal.throwIfAborted(); ports.requireRunnable(childId);
    };
    await current();
    const source = await ports.permissions(parentId); await current();
    const prior = inherited.get(childId);
    if (prior && prior.parentId !== parentId) throw new Error("Self-fork tool authority cannot change parents.");
    const toolIds = prior?.toolIds ?? new Set<string>();
    for (const row of source) {
      // These namespaces have owner-specific identities and live source guards
      // in their respective inheritance adapters, not an identity mapping.
      if (!row.toolId.startsWith("mcp.") && !row.toolId.startsWith("extension.")) toolIds.add(row.toolId);
    }
    inherited.set(childId, { parentId, toolIds });
    await ports.mcp(parentId, childId, signal, current);
    await current();
    await ports.plugins(childId, parentId, signal, current);
    await current();
  };
  const permission = async (childId: string, toolId: string, visited = new Set<string>()): Promise<PermissionDecision | undefined> => {
    let source = inherited.get(childId);
    if (!source && !toolId.startsWith("mcp.") && !toolId.startsWith("extension.")) {
      const parentId = await ports.parentFor?.(childId);
      if (parentId) {
        source = { parentId, toolIds: new Set((await ports.permissions(parentId)).map(row => row.toolId)
          .filter(id => !id.startsWith("mcp.") && !id.startsWith("extension."))) };
        inherited.set(childId, source);
      }
    }
    if (!source?.toolIds.has(toolId)) return undefined;
    if (visited.has(childId)) throw new Error("Inherited agent tool permissions contain a cycle.");
    visited.add(childId);
    const child = await ports.brain(childId), parent = await ports.brain(source.parentId);
    const records = await ports.permissions(source.parentId);
    const allowed = child.id === childId && child.lineage.parentId === source.parentId && parent.id === source.parentId &&
      parent.config.agentForkEnabled === true && records.some(row => row.toolId === "agent.fork" && row.level !== "off");
    const row = allowed ? records.find(item => item.toolId === toolId) : undefined;
    const own: PermissionDecision = { level: row?.level ?? "off", revision: createHash("sha256").update(JSON.stringify({
      childId, parentId: source.parentId, toolId, allowed, level: row?.level ?? "off", revision: row?.revision ?? 0, updatedAt: row?.updatedAt ?? null
    })).digest("hex") };
    return combinedAgentPermissionCeiling(own, await permission(source.parentId, toolId, visited));
  };
  const affected = (parentId: string, toolId: string): Array<{ brainId: string; toolId: string }> =>
    [...inherited].flatMap(([brainId, source]) => source.parentId === parentId && source.toolIds.has(toolId) ? [{ brainId, toolId }] : []);
  return Object.assign(prepare, { permission, affected });
}

export function combinedAgentPermissionCeiling(...values: Array<PermissionDecision | undefined>): PermissionDecision | undefined {
  const decisions = values.filter((value): value is PermissionDecision => value !== undefined);
  if (!decisions.length) return undefined;
  const levels = ["off", "ask", "auto", "full"] as const;
  const rank = Math.min(...decisions.map(value => levels.indexOf(value.level)));
  if (rank < 0 || decisions.some(value => !value.revision)) throw new Error("Invalid inherited tool authority.");
  return { level: levels[rank]!, revision: createHash("sha256").update(JSON.stringify(decisions)).digest("hex") };
}

/** A source revocation invalidates exact child calls/approvals recursively;
 * neither a copied Full grant nor a descendant can retain a stale lease. */
export function invalidateInheritedAgentTools(brainId: string, toolId: string,
  sources: Array<(brainId: string, toolId: string) => Array<{ brainId: string; toolId: string }>>,
  retire: (brainId: string, toolIds: readonly string[]) => void): void {
  const queue = [{ brainId, toolId }], seen = new Set<string>([`${brainId}\0${toolId}`]);
  for (let index = 0; index < queue.length; index++) {
    const source = queue[index]!;
    for (const child of sources.flatMap(find => find(source.brainId, source.toolId))) {
      const key = `${child.brainId}\0${child.toolId}`;
      if (seen.has(key)) continue;
      seen.add(key); retire(child.brainId, [child.toolId]); queue.push(child);
    }
  }
}
