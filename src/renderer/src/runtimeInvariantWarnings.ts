/** Mandatory architecture is not a setting/status row. Only an observed violation is actionable. */
export function runtimeInvariantWarningRows(workspace?: {
  hiddenBehavioralPrompt: boolean;
  rawLongTermTextInjected: boolean;
} | null): Array<[string, string]> {
  const rows: Array<[string, string]> = [];
  if (workspace?.hiddenBehavioralPrompt === true)
    rows.push(["Behavioral prompt warning", "Unexpected behavioral system prompt detected."]);
  if (workspace?.rawLongTermTextInjected === true)
    rows.push(["Source injection warning", "Unexpected long-term source text injection detected."]);
  return rows;
}
