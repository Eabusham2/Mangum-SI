export const MINI_BPW_PRESETS = ["0.10", "0.30", "0.55"] as const;
export type MiniBpwPreset = (typeof MINI_BPW_PRESETS)[number];
export const DEFAULT_MINI_BPW: MiniBpwPreset = "0.30";

export const MINI_COMPACT_RUNTIME_PROFILE = "native-mini-littlebit-f16-transformer-010-v1";
export const MINI_PRECISE_RUNTIME_PROFILE = "native-mini-littlebit-f16-transformer-055-v1";

export function isMiniBpwPreset(value: unknown): value is MiniBpwPreset {
  return MINI_BPW_PRESETS.some(preset => value === preset);
}

/** Read the saved packing choice, not a renderer label. A connected graph
 * can mix retained profiles and does not assert one arbitrary BPW value. */
export function miniBpwForArchitecture(value: unknown): MiniBpwPreset | undefined {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return undefined;
  const outer = value as Record<string, unknown>;
  const descriptor = outer.nativeArchitecture ?? value;
  if (descriptor === null || typeof descriptor !== "object" || Array.isArray(descriptor)) return undefined;
  const { formatVersion, runtimeProfile } = descriptor as Record<string, unknown>;
  if (formatVersion !== 8) return undefined;
  switch (runtimeProfile) {
    case MINI_COMPACT_RUNTIME_PROFILE: return "0.10";
    case "native-mini-littlebit-f16-pooled-v1":
    case "native-mini-littlebit-f16-v1": return "0.30";
    case MINI_PRECISE_RUNTIME_PROFILE: return "0.55";
    default: return undefined;
  }
}

/** List the verified birth presets, not the BPW of the combined graph. */
export function miniBpwPresetsForRegions(regions: readonly unknown[]): readonly MiniBpwPreset[] | undefined {
  if (regions.length < 2) return undefined;
  const known = new Set<MiniBpwPreset>();
  for (const region of regions) {
    const preset = miniBpwForArchitecture(region);
    if (preset === undefined) return undefined;
    known.add(preset);
  }
  return MINI_BPW_PRESETS.filter(preset => known.has(preset));
}

export function commonMiniBpwForRegions(regions: readonly unknown[]): MiniBpwPreset | undefined {
  const presets = miniBpwPresetsForRegions(regions);
  return presets?.length === 1 ? presets[0] : undefined;
}

export function miniArchitectureLabel(preset: MiniBpwPreset | undefined, retainedPresets?: readonly MiniBpwPreset[]): string {
  if (isMiniBpwPreset(preset)) return `Mini · ${preset} BPW`;
  if (!Array.isArray(retainedPresets) || !retainedPresets.every(isMiniBpwPreset)) return "Mini";
  const known = MINI_BPW_PRESETS.filter(value => retainedPresets.includes(value));
  return known.length > 1 ? `Mini · ${known.join(" / ")} BPW` : "Mini";
}
