/** One rolling first-web-learning reserve; final crawl volume remains unknown. */
export const INITIAL_WEB_CRAWL_RESERVE_BYTES = 1_073_741_824;

/** One explicit choice across creation/config/preview; contradictory inputs
 * cannot silently enable or disable private initial learning. */
export function personalizedBuildChoice(request: {
  personalized?: unknown;
  config?: { personalized?: unknown };
  workingMemory?: { personalized?: unknown };
}): boolean {
  const values = [request.personalized, request.config?.personalized, request.workingMemory?.personalized]
    .filter(value => value !== undefined);
  if (values.some(value => typeof value !== "boolean") || values.some(value => value !== values[0]))
    throw new Error("Personalized must be one consistent on/off choice for this Build.");
  return values[0] === true;
}

export function exactInitialLearningBytes(selectedBytes: number, additionalBytes: number): number {
  if (![selectedBytes, additionalBytes].every(value => Number.isSafeInteger(value) && value >= 0)
      || !Number.isSafeInteger(selectedBytes + additionalBytes))
    throw new Error("Initial learning needs exact nonnegative source-byte counts.");
  return selectedBytes + additionalBytes;
}
