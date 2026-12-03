import type { ArchitectureChoice, HardwareTier, WorkingMemoryPlanRequest, WorkingMemoryResourcePlan } from "../../shared/types";
import { DEFAULT_DEVICE_RESOURCE_SETTINGS, type DeviceResourceSettings } from "../../shared/deviceResources";
import type { MiniBpwPreset } from "../../shared/miniBpw";

/** Device detection must settle visibly; cancelled Setup reads never publish late results. */
export function observeBuilderHardwareProfile<T>(load: () => Promise<T>,
  receive: (profile: T) => void, refuse: (error: unknown) => void): () => void {
  let active = true;
  void Promise.resolve().then(load).then(profile => { if (active) receive(profile); })
    .catch(error => { if (active) refuse(error); });
  return () => { active = false; };
}

export type BuilderHardwareChoice = "auto" | Exclude<HardwareTier, "ultra-workstation">;
const miniStorageReviewDefault = Object.freeze({ ...DEFAULT_DEVICE_RESOURCE_SETTINGS, allowStorageSpill: false });

/** Match the reviewed Mini policy in the existing checkbox, without silently
 * sending a new preference or changing other architectures' defaults. */
export function displayedBuilderDeviceSettings(choice: ArchitectureChoice, settings: DeviceResourceSettings | undefined) {
  return settings ?? (choice === "mini" ? miniStorageReviewDefault : undefined);
}

/** Auto sizes the chosen architecture; it never selects another architecture. */
export function builderArchitectureRequest(architectureChoice: ArchitectureChoice,
  hardware: BuilderHardwareChoice, detectedTier?: HardwareTier, miniBpw?: MiniBpwPreset): {
    architectureChoice: ArchitectureChoice; hardwareTier?: HardwareTier; miniBpw?: MiniBpwPreset;
  } {
  if (architectureChoice === "ultra") return { architectureChoice, hardwareTier: "ultra-workstation" };
  const hardwareTier = hardware === "auto" ? detectedTier : hardware;
  if (hardwareTier === "ultra-workstation") throw new Error("Device Auto cannot switch the selected brain to Ultra.");
  return { architectureChoice, hardwareTier, ...(architectureChoice === "mini" && miniBpw ? { miniBpw } : {}) };
}

/** A fresh build must not reuse a stale plan or a saved connected descriptor. */
export function builderPlanMatchesArchitecture(choice: ArchitectureChoice, formatVersion?: number): boolean {
  return formatVersion !== undefined && formatVersion === ({ mini: 8, basic: 6, standard: 5, ultra: 3 } as const)[choice];
}

export interface BuilderResourcePlanResult {
  requestKey: string;
  plan: WorkingMemoryResourcePlan | null;
  pending: boolean;
  error: string;
}

/** Local freshness only, never a resource/descriptor admission receipt.
 * Use the EXACT request sent to Main, including every active manual override.
 */
export function builderResourcePlanRequestKey(request: WorkingMemoryPlanRequest): string {
  return JSON.stringify(request);
}

/** Edits invalidate the old result during render, BEFORE a debounced effect.
 * A late response can only describe its own input and cannot enable Create.
 */
export function currentBuilderResourcePlan(choice: ArchitectureChoice, requestKey: string | null,
  result: BuilderResourcePlanResult | null): { plan: WorkingMemoryResourcePlan | null; pending: boolean; error: string } {
  const current = requestKey !== null && result?.requestKey === requestKey ? result : null;
  const matches = current?.plan && builderPlanMatchesArchitecture(choice, current.plan.nativeArchitecture?.formatVersion);
  return {
    plan: matches
      ? current.plan : null,
    pending: requestKey !== null && (current?.pending ?? true),
    error: current?.error || (current?.plan && !current.pending && !matches
      ? "The returned resource plan does not match the selected architecture. Change the selection to retry." : "")
  };
}
