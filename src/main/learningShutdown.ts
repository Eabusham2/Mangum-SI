import { lstat, readdir } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import type { InstanceLifecycleState } from "../shared/instanceLifecycle";
import type { BrainDocument } from "../shared/types";

type FoundationShutdownDocument = Pick<BrainDocument, "id" | "readiness" | "provenance" | "lineage" | "counters"
  | "concepts" | "synapses" | "ideas" | "workingMemory" | "messages" | "traces" | "trainingSources"
  | "liquidState" | "conversation" | "activity">;

/** No native status RPC is needed for a failed birth that has no learned owner. */
export async function neverBornFailedFoundationCanSkipShutdown(
  brain: FoundationShutdownDocument, directory: string, hasActiveWork: () => boolean
): Promise<boolean> {
  if (hasActiveWork() || brain.readiness.state !== "failed" || brain.readiness.failure?.phase !== "foundation"
    || brain.readiness.completedAt !== undefined
    || brain.readiness.recovery !== undefined && brain.readiness.recovery.foundation.origin !== "ground-up"
    || brain.provenance?.originKind !== "ground-up" || brain.provenance.randomInitialization || brain.provenance.merge
    || brain.lineage.generation !== 0 || brain.lineage.rootId !== brain.id || brain.lineage.parentId || brain.lineage.parentIds?.length
    || Object.values(brain.counters).some(value => value !== 0)
    || Object.keys(brain.concepts).length || Object.keys(brain.synapses).length
    || [brain.ideas, brain.workingMemory, brain.messages, brain.traces, brain.trainingSources].some(values => values.length)
    || brain.liquidState.values.some(value => value !== 0)) return false;
  if (brain.conversation && [brain.conversation.totalEntries, brain.conversation.messageCount, brain.conversation.actionCount,
    brain.conversation.traceCount, brain.conversation.headSequence, brain.conversation.attentionEpoch].some(value => value !== 0)) return false;
  if (brain.activity && [brain.activity.trainingSourceCount, brain.activity.trainingSourceVersionCount, brain.activity.trainingSourceBytes,
    brain.activity.learnedIdeas, brain.activity.learnedConcepts, brain.activity.learnedSynapses, brain.activity.learnedRecords,
    brain.activity.learnedParameterSteps, brain.activity.parametersChangedSources].some(value => value !== 0)) return false;
  // This is an absence proof, never an attempt to parse or forgive corrupt saved
  // metadata. Unknown files, links and every non-ENOENT I/O error retain the veto.
  for (let path = resolve(directory); ; path = dirname(path)) {
    const info = await lstat(path);
    if (!info.isDirectory() || info.isSymbolicLink()) return false;
    if (dirname(path) === path) break;
  }
  const entriesOnly = async (path: string, allowed: readonly string[]): Promise<boolean> => {
    let info;
    try { info = await lstat(path); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return true; throw error; }
    return info.isDirectory() && !info.isSymbolicLink() && (await readdir(path)).every(name => allowed.includes(name));
  };
  const engine = join(directory, "engine"), state = join(engine, "state"), cache = join(state, "live-substrate-cache");
  // Native constructors open these ledgers before their first checkpoint.
  // Retain them; without checkpoint metadata they are not saved neural authority.
  const ledgers = ["conversation.sqlite3", "events.sqlite3"].flatMap(name => [name, `${name}-wal`, `${name}-shm`]);
  const stateLedgers = ["replay.sqlite3", "working-memory.sqlite3"].flatMap(name => [name, `${name}-wal`, `${name}-shm`]);
  if (!await entriesOnly(engine, ["state", ...ledgers]) || !await entriesOnly(state, ["live-substrate-cache", ...stateLedgers])) return false;
  for (const name of [...ledgers, ...stateLedgers.map(name => join("state", name))]) {
    try {
      const info = await lstat(join(engine, name));
      if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1) return false;
    } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
  }
  try { const info = await lstat(cache); if (!info.isDirectory() || info.isSymbolicLink()) return false; }
  catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
  return !hasActiveWork();
}

/** A worker shutdown is teardown, never proof of an execution checkpoint. */
export async function checkpointLearningBeforeQuit(dependencies: {
  owners(): Promise<Array<{ id: string }>>;
  status(brainId: string): Promise<InstanceLifecycleState>;
  unload(brainId: string): Promise<InstanceLifecycleState>;
  isLearning(brainId: string): boolean;
  canSkipNeverBornFoundation?(brainId: string): Promise<boolean>;
  closeLearning(): Promise<void>;
  stopWorker(): Promise<void>;
}): Promise<void> {
  for (const { id } of await dependencies.owners()) {
    if (!dependencies.isLearning(id) && await dependencies.canSkipNeverBornFoundation?.(id)) continue;
    const state = await dependencies.status(id);
    if (!dependencies.isLearning(id) && !state.learnedRuntimeResident && !["loaded", "loading", "resuming", "suspending"].includes(state.phase)) continue;
    const suspended = await dependencies.unload(id);
    if (suspended.learnedRuntimeResident || !["unloaded", "suspended"].includes(suspended.phase) || suspended.waitingFor) {
      throw new Error(`Cannot safely quit while ${id} is waiting: ${suspended.waitingFor?.label ?? suspended.error?.message ?? suspended.phase}. The application has not confirmed a saved boundary.`);
    }
  }
  await dependencies.closeLearning();
  await dependencies.stopWorker();
}
