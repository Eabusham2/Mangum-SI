export interface BestWorkSteeringRequest {
  brainId: string;
  turnId: string;
  episodeId: string;
  /** Omit to address every candidate, including any admitted later. */
  branchIndex?: number;
  text: string;
}

export function checkedBestWorkSteeringRequest(value: unknown): BestWorkSteeringRequest {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid Best Work direction.");
  const row = value as Record<string, unknown>;
  const id = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value);
  const { brainId, turnId, episodeId, branchIndex } = row;
  if (Object.keys(row).some(key => !["brainId", "turnId", "episodeId", "branchIndex", "text"].includes(key)) ||
      !id(brainId) || !id(turnId) || !id(episodeId) ||
      branchIndex !== undefined && (typeof branchIndex !== "number" || !Number.isInteger(branchIndex) || branchIndex < 0 || branchIndex > 16)) {
    throw new Error("Invalid Best Work direction target.");
  }
  const text = typeof row.text === "string" ? row.text.trim() : "";
  if (!text || text.length > 4096 || text.includes("\0")) throw new Error("Enter a valid Best Work direction of up to 4 KiB.");
  const bytes = new TextEncoder().encode(text);
  if (bytes.length > 4096 || new TextDecoder("utf-8", { ignoreBOM: true }).decode(bytes) !== text)
    throw new Error("Enter a valid Best Work direction of up to 4 KiB.");
  return { brainId, turnId, episodeId, ...(branchIndex === undefined ? {} : { branchIndex }), text };
}
