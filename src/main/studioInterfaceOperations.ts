import { checkedStudioInterfaceCommand, STUDIO_INTERFACE_DESTINATIONS, type StudioInterfaceCommand } from "../shared/studioInterface";
import type { StudioSettingsService } from "./studioSettingsService";

export function registerStudioInterfaceOperations(registry: StudioSettingsService, deliver: (command: StudioInterfaceCommand) => boolean): void {
  for (const [kind, field, schema] of [
    ["open", "destination", { enum: [...STUDIO_INTERFACE_DESTINATIONS] }],
    ["notice", "text", { type: "string", minLength: 1, maxLength: 480 }]
  ] as const) {
    registry.register({ id: kind === "open" ? "interface.open" : "interface.notify",
      label: kind === "open" ? "Open an Omni screen" : "Show an in-app notice",
      description: kind === "open" ? "Requests a real Omni page or panel for this brain's focused desktop workspace. No sign-in or change to saved settings."
        : "Shows a plain local notice for this brain's focused desktop workspace. Does not send a chat turn or contact any service.",
      scope: "brain", mutates: true,
      inputSchema: { type: "object", required: [field], additionalProperties: false, properties: { [field]: schema } },
      execute: async (context, args) => {
        const command = checkedStudioInterfaceCommand({ kind, brainId: context.brainId, [field]: args[field] });
        if (!command) throw new Error("Choose a real Omni screen or a short plain-text notice.");
        await context.requireCurrent(); context.signal.throwIfAborted();
        return { requested: deliver(command), ...(command.kind === "open" ? { destination: command.destination } : {}), settingsChanged: false };
      }
    });
  }
}
