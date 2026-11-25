import type { ToolIcon } from "./toolIcons";

/** Presentation metadata only. Describing an Off tool never grants access. */
export interface ToolDescription {
  id: string;
  label: string;
  actions: string[];
  /** Human-readable, presentation-only titles for declared actions. Never grants. */
  actionTitles?: Record<string, string>;
  icon?: ToolIcon;
  actionIcons?: Record<string, ToolIcon>;
  source: "builtin" | "external" | "unregistered";
  actionInputSchemas?: Record<string, Record<string, unknown>>;
  inputSchema?: Record<string, unknown>;
}
export interface ToolDescriptionPage { brainId: string; tools: ToolDescription[] }
