import type { BrainRepository } from "./brainRepository";
import type { BrainActiveModeResult } from "../shared/types";

type ActivityRepository = Pick<BrainRepository, "get" | "setActiveMode">;
type CurrentAuthority = () => Promise<void>;

/** Shared by the human switch and permissioned conversation action. Never Loads a brain. */
export async function setActiveModeAtBoundary(
  repository: ActivityRepository,
  cancelOptionalCycle: (brainId: string) => Promise<unknown>,
  brainId: string,
  enabled: boolean,
  assertCurrent: CurrentAuthority = async () => undefined,
  expectedEnabled?: boolean
): Promise<BrainActiveModeResult> {
  if (typeof enabled !== "boolean" || expectedEnabled !== undefined && typeof expectedEnabled !== "boolean") {
    throw new Error("Active mode requires an explicit boolean choice.");
  }
  await assertCurrent();
  const current = await repository.get(brainId, false);
  if (expectedEnabled !== undefined && current.config.idleCognition !== expectedEnabled) {
    throw new Error("Active mode changed since inspection; inspect it again before applying this request.");
  }
  if (current.config.idleCognition && !enabled) await cancelOptionalCycle(brainId);
  // Cancelling an optional cycle can await a native safe boundary. Neither a
  // stale approval nor a newer human switch may be overwritten after that wait.
  await assertCurrent();
  const fresh = await repository.get(brainId, false);
  if (expectedEnabled !== undefined && fresh.config.idleCognition !== expectedEnabled) {
    throw new Error("Active mode changed while waiting for its safe boundary; inspect it again.");
  }
  await assertCurrent();
  return repository.setActiveMode(brainId, enabled);
}

export class ActiveModeToolService {
  constructor(
    private readonly repository: ActivityRepository,
    private readonly cancelOptionalCycle: (brainId: string) => Promise<unknown>
  ) {}

  async execute(brainId: string, action: string, args: Record<string, unknown>, signal: AbortSignal,
    assertCurrent: CurrentAuthority): Promise<unknown> {
    const guard = async () => { signal.throwIfAborted(); await assertCurrent(); signal.throwIfAborted(); };
    if (action === "status") {
      if (Object.keys(args).length) throw new Error("Active mode status takes no arguments.");
      await guard();
      const brain = await this.repository.get(brainId, false);
      await guard();
      return { brainId, enabled: brain.config.idleCognition, grantsChanged: false,
        modelLoadedByAction: false, source: "saved-instance-settings" };
    }
    if (action !== "set") throw new Error("Unknown Active mode action.");
    if (Object.keys(args).some(key => !["enabled", "expectedEnabled"].includes(key)) ||
      typeof args.enabled !== "boolean" || typeof args.expectedEnabled !== "boolean") {
      throw new Error("Set Active mode with explicit enabled and freshly inspected expectedEnabled booleans.");
    }
    const result = await setActiveModeAtBoundary(this.repository, this.cancelOptionalCycle,
      brainId, args.enabled, guard, args.expectedEnabled);
    // Other brains' names/configuration are not conversation-visible data.
    return { brainId, enabled: result.enabled, otherInstancesDeactivated: result.deactivated.length,
      updatedAt: result.updatedAt, grantsChanged: false, modelLoadedByAction: false,
      policy: "existing-tool-permissions-and-loaded-resource-gates" };
  }
}
