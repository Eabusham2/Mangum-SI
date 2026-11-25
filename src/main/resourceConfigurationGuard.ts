import { createHash } from "node:crypto";
import type { BrainConfig } from "../shared/types";

function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.entries(value)
    .filter(([, entry]) => entry !== undefined).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, entry]) => `${JSON.stringify(key)}:${canonical(entry)}`).join(",")}}`;
  return JSON.stringify(value);
}
export function resourceConfigurationHash(config: BrainConfig): string {
  return createHash("sha256").update(canonical(config)).digest("hex");
}
/** A pending reply may review more RAM, not replace its executing policy.
 * Compare normalized configs before planner-derived residency fields change. */
export function requireOutputRamOnlyConfiguration(current: BrainConfig, proposed: BrainConfig): void {
  const comparison = { ...proposed, systemRamMode: current.systemRamMode, systemRamSharePercent: current.systemRamSharePercent };
  if (canonical(proposed.deviceResources) !== canonical(current.deviceResources)) {
    const before = current.deviceResources, after = proposed.deviceResources;
    const oldRam = before?.allocations.find(value => value.deviceId === "ram:system");
    const newRam = after?.allocations.find(value => value.deviceId === "ram:system");
    if (!before || !after || !oldRam || !newRam || !oldRam.enabled || !newRam.enabled ||
        canonical({ ...newRam, mode: oldRam.mode, percent: oldRam.percent }) !== canonical(oldRam)) {
      throw new Error("The pending reply can review a RAM ceiling increase only; keep its device, storage and execution choices unchanged.");
    }
    comparison.deviceResources = { ...after, allocations: after.allocations.map(value => value.deviceId === "ram:system" ? oldRam : value) };
  }
  if (resourceConfigurationHash(comparison) !== resourceConfigurationHash(current)) {
    throw new Error("The pending reply can review a RAM ceiling increase only; apply other settings after receiving that reply.");
  }
}
export interface ResourceConfigurationGuard {
  expectedConfigSha256: string;
  signal: AbortSignal;
  assertCurrent(): Promise<void>;
  applying?(): Promise<void>;
}
export async function assertResourceConfiguration(current: BrainConfig, guard?: ResourceConfigurationGuard): Promise<void> {
  if (!guard) return;
  guard.signal.throwIfAborted();
  await guard.assertCurrent();
  guard.signal.throwIfAborted();
  if (resourceConfigurationHash(current) !== guard.expectedConfigSha256) {
    throw new Error("The instance settings changed after this review. Inspect and review the current settings again.");
  }
}
