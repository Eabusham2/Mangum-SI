import type { ChildProcess } from "node:child_process";

interface OwnedHostProcess { brainId: string; child: ChildProcess; token: object }
const owned = new Map<number, OwnedHostProcess>();
let revision = 0;
export const ownedHostProcessRevision = (): number => revision;

/** Live main-spawned handles only, not model-supplied PIDs or persisted grants. */
export function retainOwnedHostProcess(brainId: string, child: ChildProcess): () => void {
  const refuse = (message: string, protectedChild?: ChildProcess): never => {
    // A failed new launch cannot be left running unaccounted. A foreign claim
    // on an already retained handle must not kill that other owner's process.
    if (protectedChild !== child) { try { child.kill(); } catch { /* Original custody error remains. */ } }
    throw new Error(message);
  };
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(brainId) || !Number.isSafeInteger(child.pid) || child.pid! < 1)
    return refuse("A host helper needs its actual saved brain and child handle.");
  const pid = child.pid!, previous = owned.get(pid);
  if (previous && (previous.brainId !== brainId || previous.child !== child))
    return refuse("A host helper process already belongs to another owner or incarnation.", previous.child);
  if (previous) return () => undefined;
  const entry = { brainId, child, token: {} }; owned.set(pid, entry); revision++;
  const release = (): void => { if (owned.get(pid) === entry) { owned.delete(pid); revision++; } };
  child.once("close", release);
  return release;
}

/** Exact owners are assigned before helper effects and retained until close. */
export function ownedHostProcessInventory(): readonly { brainId: string; processIds: readonly number[] }[] {
  const groups = new Map<string, number[]>();
  for (const [pid, entry] of owned) {
    const pids = groups.get(entry.brainId) ?? []; pids.push(pid); groups.set(entry.brainId, pids);
  }
  return [...groups].sort(([a], [b]) => a.localeCompare(b)).map(([brainId, processIds]) => ({ brainId, processIds: processIds.sort((a, b) => a - b) }));
}
