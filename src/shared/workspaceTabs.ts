export const WORKSPACE_COMMAND_CHANNEL = "studio:workspace-command";

export const WORKSPACE_COMMANDS = [
  "new-tab", "close-tab", "split-right", "split-down", "close-pane", "focus-next-pane", "navigate-back"
] as const;

export type WorkspaceCommand = typeof WORKSPACE_COMMANDS[number];

export function isWorkspaceCommand(value: unknown): value is WorkspaceCommand {
  return typeof value === "string" && (WORKSPACE_COMMANDS as readonly string[]).includes(value);
}

export interface WorkspaceTabsApi {
  /** Presentation-only native menu commands; no engine or file authority. */
  onCommand(listener: (command: WorkspaceCommand) => void): () => void;
}
