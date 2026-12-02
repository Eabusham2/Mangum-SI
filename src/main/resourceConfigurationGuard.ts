import { createHash } from "node:crypto";
import { isAbsolute } from "node:path";
import { DEFAULT_DEVICE_RESOURCE_SETTINGS } from "../shared/deviceResources";
import type { BrainConfig } from "../shared/types";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";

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

/** The retained graph and all unrelated application settings stay locked. */
export function requireConnectedMiniColdResourceConfig(current: BrainConfig, requested: BrainConfig): BrainConfig {
  const deviceResources = requested.deviceResources === undefined ? undefined : validateDeviceResourceSettings(requested.deviceResources);
  const row = deviceResources?.allocations.find(allocation => allocation.deviceId === "ram:system");
  const systemRamMode = row?.mode ?? requested.systemRamMode;
  const systemRamSharePercent = systemRamMode === "manual" ? row?.percent ?? requested.systemRamSharePercent : 0;
  if (current.nativeArchitecture?.formatVersion !== 9 || !["auto", "manual"].includes(systemRamMode) ||
      systemRamMode === "manual" && (!Number.isFinite(systemRamSharePercent) || systemRamSharePercent < 30 || systemRamSharePercent > 100) ||
      !["auto", "manual"].includes(requested.storagePoolMode) || !Number.isSafeInteger(requested.storagePoolBytes) || requested.storagePoolBytes <= 0)
    throw new Error("Connected Mini cold resource settings need exact RAM and storage preferences.");
  const cfg = { ...current, deviceResources, systemRamMode, systemRamSharePercent,
    storagePoolMode: requested.storagePoolMode, storagePoolBytes: requested.storagePoolBytes };
  if (resourceConfigurationHash({ ...requested, systemRamMode, systemRamSharePercent, deviceResources }) !== resourceConfigurationHash(cfg))
    throw new Error("Connected Mini cold resource settings cannot change selected geometry or other brain settings.");
  return cfg;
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
  assertPlanned?(config: BrainConfig): void;
}

/** Paired storage reviews contain preferences, never drive paths or grants. */
export function companionStorageReview(config: BrainConfig) {
  const mode = config.storagePoolMode, bytes = config.storagePoolBytes;
  if (!["auto", "manual"].includes(mode) || !Number.isSafeInteger(bytes) || bytes < (mode === "manual" ? 1 : 0)) return undefined;
  const settings = config.deviceResources;
  return { mode, bytes, ...(settings ? {
    spillEnabled: settings.allowStorageSpill === true,
    automaticIncrease: settings.allowStorageSpill === true && settings.autoIncreaseStorage === true
  } : {}) };
}

export function checkedCompanionStorageChange(config: BrainConfig, value: unknown): BrainConfig {
  const reviewed = companionStorageReview(config);
  const draft = value as { mode?: unknown; bytes?: unknown; spillEnabled?: unknown; automaticIncrease?: unknown } | undefined;
  const keys = draft && typeof draft === "object" ? Object.keys(draft) : [];
  const spill = keys.includes("spillEnabled"), increase = keys.includes("automaticIncrease");
  const spillEnabled = spill ? draft?.spillEnabled : reviewed?.spillEnabled;
  if (!reviewed || !draft || keys.some(key => !["bytes", "mode", "spillEnabled", "automaticIncrease"].includes(key)) ||
      (draft.mode !== "auto" && draft.mode !== "manual") || typeof draft.bytes !== "number" || !Number.isSafeInteger(draft.bytes) ||
      (draft.mode === "manual" ? draft.bytes < 1 : draft.bytes !== reviewed.bytes) ||
      (spill && (reviewed.spillEnabled === undefined || typeof draft.spillEnabled !== "boolean")) ||
      (increase && (reviewed.automaticIncrease === undefined || typeof draft.automaticIncrease !== "boolean" ||
        draft.automaticIncrease && spillEnabled !== true))) {
    throw new Error("Review the exact storage budget and any available storage increase option.");
  }
  const settings = config.deviceResources;
  const deviceResources = settings && (spill || increase)
    ? { ...settings, allowStorageSpill: spillEnabled === true,
      autoIncreaseStorage: spillEnabled === true && (increase ? draft.automaticIncrease === true : settings.autoIncreaseStorage) }
    : settings;
  return { ...config, storagePoolMode: draft.mode, storagePoolBytes: draft.bytes, deviceResources };
}

export function requireExactCompanionStoragePlan(selected: BrainConfig, requested: BrainConfig, planned: BrainConfig): void {
  if (planned.storagePoolMode !== requested.storagePoolMode ||
      requested.storagePoolMode === "manual" && planned.storagePoolBytes !== requested.storagePoolBytes ||
      planned.contextWindowTokens !== selected.contextWindowTokens || planned.workingMemorySlots !== selected.workingMemorySlots ||
      planned.systemRamMode !== selected.systemRamMode || planned.systemRamSharePercent !== selected.systemRamSharePercent ||
      canonical(planned.deviceResources) !== canonical(requested.deviceResources)) {
    throw new Error("This storage budget cannot be applied without changing the selected RAM, context, or device policy.");
  }
}

/** Only Main's host-side approved picker may supply these paths. */
export function appendCompanionAuthorizedSpillDirectories(config: BrainConfig, paths: readonly string[]): BrainConfig {
  if (!Array.isArray(paths) || !paths.length || paths.length > 32 ||
      paths.some(path => typeof path !== "string" || !isAbsolute(path) || path.length > 4096 || path.includes("\0"))) {
    throw new Error("The host did not confirm any valid drive directories.");
  }
  const settings = config.deviceResources ?? { ...DEFAULT_DEVICE_RESOURCE_SETTINGS, allowStorageSpill: false };
  const storageDirectories = [...new Set([...settings.storageDirectories, ...paths])];
  if (storageDirectories.length > 32 || storageDirectories.length === settings.storageDirectories.length)
    throw new Error("Choose a new directory without exceeding the selected drive limit.");
  return { ...config, deviceResources: validateDeviceResourceSettings({ ...settings, storageDirectories }) };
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
