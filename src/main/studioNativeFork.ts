import type { BrainRepository } from "./brainRepository";
import type { BrainStorageOperationHooks, BrainStorageOperationManager } from "./brainStorageOperations";

export interface StudioNativeForkOrigin {
  signal: AbortSignal;
  assertCurrent(): Promise<void>;
}

/** The trusted desktop save operation, optionally narrowed by another
 * Main-owned origin. This creates a saved identity; it never loads or runs it. */
export async function saveStudioNativeFork(repository: Pick<BrainRepository, "fork">,
  manager: Pick<BrainStorageOperationManager, "create" | "finish">, brainId: string,
  name: string | undefined, operationId: string, origin?: StudioNativeForkOrigin) {
  const session = manager.create(operationId, "fork", brainId);
  const abort = () => session.cancel();
  if (origin) {
    origin.signal.addEventListener("abort", abort, { once: true });
    if (origin.signal.aborted) abort();
  }
  const current = async () => {
    session.hooks.signal.throwIfAborted();
    await origin?.assertCurrent();
    session.hooks.signal.throwIfAborted();
  };
  const checkedHooks: BrainStorageOperationHooks = {
    ...session.hooks,
    checkpoint: async update => { await session.hooks.checkpoint(update); await current(); },
    beforeForkPublication: current
  };
  try {
    if (origin) await current();
    const brain = await repository.fork(brainId, name, origin ? checkedHooks : session.hooks);
    session.complete({ targetBrainId: brain.id });
    return brain;
  } catch (error) {
    session.fail(error);
    throw error;
  } finally {
    origin?.signal.removeEventListener("abort", abort);
    manager.finish(operationId);
  }
}
