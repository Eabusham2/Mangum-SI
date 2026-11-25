import source from "../../engine/omni_core/standard_readiness.json";

/** A sealed birth layout never overrides this source-owned acceptance. */
export function standardArchitectureReadiness() {
  const value = source as Record<string, unknown>;
  const fields = ["format", "version", "runtimeProfile", "publicAvailability", "requiredSharedMechanisms",
    "acceptedSharedMechanisms", "wholeLifecycleAccepted", "acceptedSourceSha256"];
  if (Object.keys(value).sort().join(",") !== fields.sort().join(",")
      || value.format !== "omni-standard-architecture-readiness" || value.version !== 1
      || value.runtimeProfile !== "native-standard16-overlapping-regional-v2"
      || !["blocked", "available"].includes(String(value.publicAvailability)) || value.requiredSharedMechanisms !== 6
      || !Number.isSafeInteger(value.acceptedSharedMechanisms) || Number(value.acceptedSharedMechanisms) < 0
      || Number(value.acceptedSharedMechanisms) > 6 || typeof value.wholeLifecycleAccepted !== "boolean"
      || value.acceptedSourceSha256 !== null && (typeof value.acceptedSourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.acceptedSourceSha256))) {
    throw new Error("New Standard source acceptance declaration is invalid.");
  }
  if (value.wholeLifecycleAccepted && (value.acceptedSharedMechanisms !== 6 || value.acceptedSourceSha256 === null))
    throw new Error("Standard lifecycle acceptance lacks its recorded evidence.");
  return Object.freeze({ ...source });
}
export function standardArchitecturePublicReady(): boolean { return standardArchitectureReadiness().publicAvailability === "available"; }
export function standardArchitectureLifecycleVerified(): boolean { return standardArchitectureReadiness().wholeLifecycleAccepted; }
