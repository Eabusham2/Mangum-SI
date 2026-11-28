/** Closed, turn-local settings. This data never grants a Worker or modifies a brain. */
export function checkedMiniConnectedBestWork(value: unknown): Readonly<{ enabled: boolean; explorationBranches: number }> {
  if (value === null || typeof value !== "object" || Array.isArray(value) ||
      Object.keys(value).length !== 2 || !Object.hasOwn(value, "enabled") || !Object.hasOwn(value, "explorationBranches"))
    throw new Error("Connected Mini cursor has foreign Best Work settings.");
  const { enabled, explorationBranches } = value as Record<string, unknown>;
  if (typeof enabled !== "boolean" || typeof explorationBranches !== "number" || !Number.isInteger(explorationBranches) ||
      explorationBranches < 1 || explorationBranches > 16) throw new Error("Connected Mini cursor has invalid Best Work settings.");
  return Object.freeze({ enabled, explorationBranches });
}
