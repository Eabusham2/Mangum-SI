import source from "../../engine/omni_core/ultra_workstation_readiness.json";

/** Source-owned declaration. Renderer requests and saved metadata cannot override it. */
export interface UltraWorkstationReadiness {
  format: "omni-ultra-workstation-readiness"; version: 1; hardwareTier: "ultra-workstation";
  publicAvailability: "blocked" | "available"; requiredMechanisms: 23; acceptedMechanisms: number;
  crossCuttingAccepted: boolean; acceptedSourceSha256: string | null; automaticRecommendation: false;
}
function checkedSource(value: unknown): Readonly<UltraWorkstationReadiness> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid Ultra readiness source.");
  const row = value as Record<string, unknown>;
  const keys = ["format", "version", "hardwareTier", "publicAvailability", "requiredMechanisms", "acceptedMechanisms", "crossCuttingAccepted", "acceptedSourceSha256", "automaticRecommendation"];
  if (Object.keys(row).sort().join(",") !== keys.sort().join(",") || row.format !== "omni-ultra-workstation-readiness" || row.version !== 1 || row.hardwareTier !== "ultra-workstation" ||
      !["blocked", "available"].includes(String(row.publicAvailability)) || row.requiredMechanisms !== 23 || !Number.isSafeInteger(row.acceptedMechanisms) || Number(row.acceptedMechanisms) < 0 || Number(row.acceptedMechanisms) > 23 ||
      typeof row.crossCuttingAccepted !== "boolean" || row.automaticRecommendation !== false || row.acceptedSourceSha256 !== null && (typeof row.acceptedSourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.acceptedSourceSha256))) throw new Error("Ultra readiness source declaration differs.");
  if (row.crossCuttingAccepted && (row.acceptedMechanisms !== 23 || row.acceptedSourceSha256 === null))
    throw new Error("Ultra lifecycle acceptance lacks its recorded evidence.");
  return Object.freeze({ ...row }) as unknown as Readonly<UltraWorkstationReadiness>;
}
export const ULTRA_WORKSTATION_READINESS = checkedSource(source);
export function ultraWorkstationPublicReady(): boolean { return ULTRA_WORKSTATION_READINESS.publicAvailability === "available"; }
export function requireUltraWorkstationReady(): void {
  if (!ultraWorkstationPublicReady()) throw new Error("Ultra is disabled by this app's availability policy.");
}
