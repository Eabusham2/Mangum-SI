/** Presentation only. The engine's current allocation admission remains
 * authoritative even before this read-only snapshot reaches the renderer. */
function record(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown> : undefined;
}

export function developmentalAllocationLock(runtimeCard: unknown): { message: string } | undefined {
  const growth = record(record(runtimeCard)?.growth);
  const pause = record(growth?.pause);
  if (growth?.paused !== true || pause?.rccAllocationLocked !== true
      || pause?.allocationReviewRequired !== true && pause?.allocationIncreaseRequired !== true) return undefined;
  return {
    message: "The brain is paused near its 90% RCC limit. Reduce or disable agents, or increase the needed RAM, GPU or storage allocation. Work can resume when a fresh check shows the pending operation fits below 90%. Your draft and existing state are retained."
  };
}
