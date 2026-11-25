import { AsyncLocalStorage } from "node:async_hooks";
import type { UserProfileResourceAdmission } from "./userProfileService";

export const USER_PROFILE_RESOURCE_MESSAGE = "More RCC/resource headroom is needed for these user facts. Increase the active allocation or free RAM/storage, then retry. Your saved profile and draft are unchanged.";

/** One installation-global settings operation at a time; never a fake brain
 * owner or another content quota. Each stage rechecks current RCC/host room. */
export class UserProfileResources implements UserProfileResourceAdmission {
  private readonly owner = new AsyncLocalStorage<{ active: boolean }>();
  private tail: Promise<unknown> = Promise.resolve();
  constructor(private readonly check: (additionalBytes: number) => Promise<void>,
    private readonly write: (bytes: number) => Promise<void>) {}

  run<T>(work: () => Promise<T>): Promise<T> {
    if (this.owner.getStore()?.active) return work();
    const operation = this.tail.then(() => {
      const scope = { active: true };
      return this.owner.run(scope, async () => {
        try { return await work(); }
        finally { scope.active = false; }
      });
    });
    this.tail = operation.catch(() => undefined);
    return operation;
  }

  admitMemory = async (peakBytes: number, _purpose: string, retainedBytes = 0): Promise<void> => {
    if (![peakBytes, retainedBytes].every(value => Number.isSafeInteger(value) && value >= 0) || retainedBytes > peakBytes)
      throw new Error(USER_PROFILE_RESOURCE_MESSAGE);
    await this.check(peakBytes - retainedBytes);
  };

  checkWrite = async (bytes: number): Promise<void> => {
    if (!Number.isSafeInteger(bytes) || bytes < 0) throw new Error(USER_PROFILE_RESOURCE_MESSAGE);
    await this.write(bytes);
  };

  async checkTextTransfer(textUnits: number): Promise<void> {
    // The renderer already holds the draft. Preflight the incoming structured
    // clone and bridge scratch; the store checks each later actual phase too.
    if (!Number.isSafeInteger(textUnits) || textUnits < 0) throw new Error(USER_PROFILE_RESOURCE_MESSAGE);
    const bytes = textUnits * 4 + 4096;
    await this.run(() => this.admitMemory(bytes, "profile draft transfer"));
  }
}
