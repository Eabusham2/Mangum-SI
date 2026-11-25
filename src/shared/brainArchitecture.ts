import type { ArchitectureChoice } from "./types";

type RecordValue = Record<string, unknown>;
const record = (value: unknown): RecordValue | undefined =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? value as RecordValue : undefined;
const configRecord = (value: unknown): RecordValue => {
  const outer = record(value);
  return record(outer?.config) ?? outer ?? {};
};

/** Classification only, not descriptor validation or permission to load it.
 * Saved native format wins over an obsolete selector/resource preset. Names,
 * parameter counts and size never imply a learned architecture.
 */
function architectureEvidence(config: unknown): ArchitectureChoice | undefined {
  const value = configRecord(config);
  const native = record(value.native_architecture) ?? record(value.nativeArchitecture);
  const version = native?.formatVersion ?? native?.format_version;
  if (version === 6 || version === 7) return "basic";
  if (version === 3 || version === 4) return "ultra";
  if (version === 1 || version === 2 || version === 5) return "standard";
  const selected = value.architectureChoice ?? value.architecture_choice;
  if (selected === "basic" || selected === "standard" || selected === "ultra") return selected;
  if ((value.hardware_tier ?? value.hardwareTier) === "ultra-workstation") return "ultra";
  return undefined;
}

export function brainArchitectureChoice(config: unknown): ArchitectureChoice {
  return architectureEvidence(config) ?? "standard";
}

export function architectureChoiceLabel(choice: ArchitectureChoice): string {
  switch (choice) {
    case "basic": return "Basic";
    case "standard": return "Standard";
    case "ultra": return "Ultra";
    default: throw new Error("Unknown brain architecture.");
  }
}

/** A merge preserves one architecture family; it never converts a parent. */
export function requireSameMergeArchitecture(parentConfigs: readonly unknown[], destinationConfig?: unknown): ArchitectureChoice {
  if (parentConfigs.length < 2) throw new Error("Choose at least two brains of the same architecture to merge.");
  const choice = brainArchitectureChoice(parentConfigs[0]);
  if (parentConfigs.some(config => brainArchitectureChoice(config) !== choice)) {
    throw new Error("Merge only Basic with Basic, Standard with Standard, or Ultra with Ultra.");
  }
  if (destinationConfig !== undefined) {
    const destination = architectureEvidence(destinationConfig);
    if (destination !== undefined && destination !== choice) {
      throw new Error(`The merged brain must keep its parents’ ${architectureChoiceLabel(choice)} architecture.`);
    }
    const value = configRecord(destinationConfig), tier = value.hardware_tier ?? value.hardwareTier;
    if (tier !== undefined && (choice === "ultra") !== (tier === "ultra-workstation")) {
      throw new Error("The reviewed hardware dispatch must match the preserved brain architecture.");
    }
  }
  return choice;
}
