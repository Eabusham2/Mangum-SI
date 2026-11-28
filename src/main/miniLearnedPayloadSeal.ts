import { createHash } from "node:crypto";
import { canonicalBasicData } from "./basicNativeArchitecture";

export interface NormalizedMiniLearnedPayload {
  readonly payloadSha256: string;
  readonly parameterSha256: string;
}

/** Call only with physically verified stream digests. Offsets, packaging,
 * header owner revisions and graph ID are not tensor data. Exact controls
 * belong to the full payload but cannot alone prove a change in parameters. */
export function normalizedMiniLearnedPayload(
  tensors: ReadonlyMap<string, { dtype: string; shape: readonly number[] }>,
  seals: ReadonlyMap<string, string>,
  parameters?: ReadonlySet<string>
): NormalizedMiniLearnedPayload {
  const domain = "omni-mini-connected-role-streams-1\0";
  const payload = createHash("sha256").update(domain), learned = createHash("sha256").update(domain);
  for (const name of [...seals.keys()].sort()) {
    const { dtype, shape } = tensors.get(name)!;
    const record = `${canonicalBasicData([name, dtype, shape, seals.get(name)!])}\n`;
    payload.update(record);
    if (!parameters || parameters.has(name)) learned.update(record);
  }
  return { payloadSha256: payload.digest("hex"), parameterSha256: learned.digest("hex") };
}
