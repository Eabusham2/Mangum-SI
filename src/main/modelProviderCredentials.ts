import { createHash } from "node:crypto";
import { modelProvider, providerCredentialEndpoint, type ModelProviderId } from "../shared/modelProviders";

/** Preserve existing fixed-provider and legacy generic-local slots. New
 * configurable connections never reuse a key at a different API endpoint. */
export function modelProviderCredentialSlot(provider: ModelProviderId, endpoint?: unknown): string {
  const definition = modelProvider(provider);
  if (definition.endpointMode === "fixed" || definition.endpointMode === "none" || definition.key === "none" || provider === "openai-compatible-local") return provider;
  const target = providerCredentialEndpoint(provider, endpoint);
  return `${provider}:${createHash("sha256").update(target!).digest("hex")}`;
}
