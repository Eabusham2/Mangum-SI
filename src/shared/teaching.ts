import type { BrainDocument } from "./types";

export const TEACH_FACT_CHARACTER_LIMIT = 500;
export const TEACH_FACT_USE_LEARN = "This fact is too large for Teach. Use Learn instead.";
export interface TeachFactRequest { brainId: string; requestId: string; text: string }
export interface TeachFactReceipt {
  format: "omni-teach-fact-receipt";
  version: 1;
  brainId: string;
  requestId: string;
  contentSha256: string;
  characters: number;
  /** Exact admitted payload plus its two native role markers. */
  tokenCount: number;
  context: { beforeTokens: number; afterTokens: number; capacityTokens: number };
  learning: { policy: "experience"; parameterSteps: number };
  committed: true;
}
export interface TeachFactResult { brain: BrainDocument; receipt: TeachFactReceipt }
export interface TeachingApi { teach(request: TeachFactRequest): Promise<TeachFactResult> }

/** Count Unicode characters without allocating a second copy of a large paste. */
export function validateShortFact(value: unknown): string {
  if (typeof value !== "string") throw new Error("Teach needs a text fact.");
  let characters = 0;
  for (const _character of value) {
    if (++characters > TEACH_FACT_CHARACTER_LIMIT) throw new Error(`${TEACH_FACT_USE_LEARN} Teach accepts at most ${TEACH_FACT_CHARACTER_LIMIT} characters.`);
  }
  if (!/\S/u.test(value)) throw new Error("Enter a short fact to teach.");
  if (value.includes("\0") || /\p{Surrogate}/u.test(value)) throw new Error("Teach needs valid text without NUL characters.");
  return value;
}
