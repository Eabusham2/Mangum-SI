import { createHash } from "node:crypto";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";

export function linkedVaultActionSchemas(): Record<string, Record<string, unknown>> {
  const object = (properties: Record<string, unknown>, required: string[]) => ({ type: "object", properties, required, additionalProperties: false });
  return {
    status: object({}, []),
    read: object({ path: { type: "string" } }, []),
    write: object({ path: { type: "string" }, text: { type: "string" }, expectedHash: {
      anyOf: [{ type: "string", pattern: "^[a-f0-9]{64}$" }, { type: "null" }]
    } }, ["path", "text", "expectedHash"])
  };
}

/** Public usage examples only; no private vault path, notes or link authority. */
export function declaredLinkedVaultCapabilityPack(): DeclaredCapabilityPack {
  const body = {
    format: "omni-declared-capability-pack", version: 1, id: "linked-obsidian-vault-1",
    sourceKind: "project-authored-declared-examples", executedHostActions: false,
    preferenceLabels: false, rewardModel: false,
    license: "PolyForm-Noncommercial-1.0.0-or-commercial-license",
    provenanceUrl: "https://github.com/Eabusham2/Omni-AGI",
    schemas: [{ id: "user.vault", actions: ["status", "read", "write"], grant: "ask",
      actionInputSchemas: linkedVaultActionSchemas() as DeclaredCapabilityPack["schemas"][number]["actionInputSchemas"] }],
    records: [
      { utterance: "Check whether my personalized brain has live access to my linked Obsidian vault.", kind: "tool", toolId: "user.vault", action: "status", arguments: {} },
      { utterance: "Read the latest saved notes from my linked Obsidian vault.", kind: "tool", toolId: "user.vault", action: "read", arguments: {} },
      { utterance: "Read Projects.md from my linked vault before proposing an edit; use its returned sha256 as expectedHash when writing.", kind: "tool", toolId: "user.vault", action: "read", arguments: { path: "Projects.md" } },
      { utterance: "Create a new Draft.md note in my linked vault without overwriting an existing note.", kind: "tool", toolId: "user.vault", action: "write", arguments: { path: "Draft.md", text: "# Draft\n", expectedHash: null } }
    ]
  };
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
    ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0).map(([key, item]) => [key, canonical(item)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}
