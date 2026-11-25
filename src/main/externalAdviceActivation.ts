import type { ExternalAdviceConfigureInput, ExternalAdviceSettings } from "../shared/externalAdvice";
import type { ExternalAdviceAuthorityStore } from "./externalAdviceAuthority";
import type { ExternalAdviceService } from "./externalAdviceService";

interface ActivationPorts {
  ensureOwner(brainId: string): Promise<void>;
  authority: Pick<ExternalAdviceAuthorityStore, "set">;
  advice: Pick<ExternalAdviceService, "suspend" | "configureBrainActivation" | "settings" | "notifySettingsChanged">;
  configurationChanged(brainId: string): void;
}

/** Consent transition used by trusted brain settings IPC. Publish only once the
 * final grant (or fail-safe revocation) can be observed by retained windows. */
export async function configureBrainAdviceActivation(brainId: string, input: ExternalAdviceConfigureInput,
  ports: ActivationPorts): Promise<ExternalAdviceSettings> {
  await ports.ensureOwner(brainId);
  try {
    await ports.authority.set(brainId, input?.channel, false);
    ports.configurationChanged(brainId);
    await ports.advice.suspend(brainId);
    await ports.advice.configureBrainActivation(brainId, input);
    await ports.authority.set(brainId, input.channel, input.configuration.enabled);
    return await ports.advice.settings(brainId);
  } finally {
    ports.configurationChanged(brainId);
    ports.advice.notifySettingsChanged();
  }
}
