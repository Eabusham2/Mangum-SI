export const STUDIO_INTERFACE_DESTINATIONS = ["home", "conversation", "learn", "brain-map", "tools", "connected-apps",
  "brain-settings", "models", "add-ons", "personalization", "guide"] as const;
export type StudioInterfaceDestination = typeof STUDIO_INTERFACE_DESTINATIONS[number];
export type StudioInterfaceCommand = { brainId: string } & (
  { kind: "open"; destination: StudioInterfaceDestination } | { kind: "notice"; text: string });

/** Only installation-owned data shapes cross the renderer notification port. */
export function checkedStudioInterfaceCommand(value: unknown): StudioInterfaceCommand | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const row = value as Record<string, unknown>, fields = Object.keys(row).sort().join(",");
  if (typeof row.brainId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(row.brainId)) return undefined;
  if (row.kind === "open" && fields === "brainId,destination,kind" &&
      STUDIO_INTERFACE_DESTINATIONS.some(destination => destination === row.destination))
    return { kind: "open", brainId: row.brainId, destination: row.destination as StudioInterfaceDestination };
  if (row.kind === "notice" && fields === "brainId,kind,text" && typeof row.text === "string" && row.text.trim() &&
      row.text.length <= 480 && !/[\x00-\x1f\x7f]/.test(row.text))
    return { kind: "notice", brainId: row.brainId, text: row.text.trim() };
  return undefined;
}

export function studioInterfaceCommandForBrain(value: unknown, activeBrainId?: string): StudioInterfaceCommand | undefined {
  const command = checkedStudioInterfaceCommand(value);
  return command && command.brainId === activeBrainId ? command : undefined;
}
