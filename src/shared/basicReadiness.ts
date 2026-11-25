import source from "../../engine/omni_core/basic_readiness.json";

/** Availability is product policy; it is not an integration-test result. */
export function basicArchitectureReadiness() {
  const value = source as Record<string, unknown>;
  const fields = ["format", "version", "publicAvailability", "wholeLifecycleAccepted", "acceptedSourceSha256"];
  if (Object.keys(value).sort().join(",") !== fields.sort().join(",")
    || value.format !== "omni-basic-architecture-readiness" || value.version !== 1
    || !["blocked", "available"].includes(String(value.publicAvailability)) || typeof value.wholeLifecycleAccepted !== "boolean"
    || value.acceptedSourceSha256 !== null && (typeof value.acceptedSourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.acceptedSourceSha256))
    || value.wholeLifecycleAccepted && value.acceptedSourceSha256 === null) throw new Error("Invalid Basic availability/verification declaration.");
  return Object.freeze({ ...source });
}
export function basicArchitecturePublicReady(): boolean { return basicArchitectureReadiness().publicAvailability === "available"; }
