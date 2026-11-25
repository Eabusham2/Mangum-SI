import { createHash } from "node:crypto";
import { profileRecord } from "../shared/userProfile";
import { validateShortFact, type TeachFactReceipt, type TeachFactRequest } from "../shared/teaching";

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const integer = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
export function normalizeTeachFactRequest(value: unknown): TeachFactRequest {
  const row = profileRecord(value, ["brainId", "requestId", "text"], "Teach fact request");
  if (typeof row.brainId !== "string" || !ID.test(row.brainId) || typeof row.requestId !== "string" || !ID.test(row.requestId))
    throw new Error("Teach requires a valid brain and request identity.");
  return { brainId: row.brainId, requestId: row.requestId, text: validateShortFact(row.text) };
}

/** A native success proves both retained context and its weight-learning step. */
export function checkedTeachFactReceipt(value: unknown, request: TeachFactRequest): TeachFactReceipt {
  const row = profileRecord(value, ["format", "version", "brainId", "requestId", "contentSha256", "characters", "tokenCount", "context", "learning", "committed"], "Native Teach receipt");
  const context = profileRecord(row.context, ["beforeTokens", "afterTokens", "capacityTokens"], "Teach context receipt");
  const learning = profileRecord(row.learning, ["policy", "parameterSteps"], "Teach weight receipt");
  if (row.format !== "omni-teach-fact-receipt" || row.version !== 1 || row.committed !== true || row.brainId !== request.brainId || row.requestId !== request.requestId ||
      row.contentSha256 !== createHash("sha256").update(request.text, "utf8").digest("hex") || row.characters !== Array.from(request.text).length ||
      !integer(row.tokenCount) || row.tokenCount < 3 || !integer(context.beforeTokens) || !integer(context.afterTokens) || !integer(context.capacityTokens) ||
      context.afterTokens !== context.beforeTokens + row.tokenCount || context.afterTokens + 1 > context.capacityTokens ||
      learning.policy !== "experience" || !integer(learning.parameterSteps) || learning.parameterSteps < 1)
    throw new Error("Teach did not return a complete matching context-and-weight learning receipt.");
  return row as unknown as TeachFactReceipt;
}
