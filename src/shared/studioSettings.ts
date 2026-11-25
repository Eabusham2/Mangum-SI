export const STUDIO_CONFIGURE_TOOL_ID = "studio.configure";
export const STUDIO_CONFIGURE_ACTIONS = ["catalog", "inspect", "change"] as const;
export interface StudioSettingsReview {
  kind: "omni-settings-review";
  brainId: string;
  operation: string;
  label: string;
  registryRevision: number;
  requiresHumanReview: boolean;
  requested: Record<string, unknown>;
  current: unknown;
}

/** Discover sections on demand instead of feeding every app setting into a turn. */
export function studioSettingsActionSchemas(): Record<string, Record<string, unknown>> {
  const object = (properties: Record<string, unknown>, required: string[] = []) => ({
    type: "object", properties, required, additionalProperties: false
  });
  const operation = { type: "string", minLength: 1, description: "Exact operation ID returned by catalog. Settings are scoped to the requesting brain unless explicitly installation-wide." };
  const argumentsSchema = { type: "object", description: "Exact typed operands advertised for this operation. Current revisions/hashes are required for changes. Never supply credentials or caller-selected brain IDs." };
  return {
    catalog: object({ prefix: { type: "string" }, includeSchemas: { type: "boolean" } }),
    inspect: object({ operation, arguments: argumentsSchema }, ["operation"]),
    change: object({ operation, arguments: argumentsSchema }, ["operation", "arguments"])
  };
}
