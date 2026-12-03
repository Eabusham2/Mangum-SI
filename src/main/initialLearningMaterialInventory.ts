/** Volume/provenance of the lessons actually selected for initial learning.
 * This is not an intelligence score, token-coverage claim, or storage charge.
 * No user paths are opened and no remote material is fetched here.
 */
import { createHash } from "node:crypto";
import originInventory from "../../architecture/initial-origin-material-inventory-v1.json";
import nativeCurriculumSource from "../../engine/omni_core/native_curriculum.py?raw";
import groundUpSource from "../../engine/omni_core/ground_up.py?raw";
import { declaredDocumentationCurriculumPack } from "./documentationCurriculumPack";
import { initialCapabilityCurriculumPacks } from "./initialCapabilityCurriculum";
import type { WeightLessonFormat } from "./weightSpaceCapabilityPack";
import type { InitialLearningMaterialsSummary } from "./initialLearningDevelopment";

export interface InitialBakedMaterial {
  readonly id: string;
  readonly kind: "native-origin" | "capability-pack" | "documentation";
  readonly records: number;
  readonly bytes: number;
  readonly sha256: string;
}

function sha256(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
      .map(([key, child]) => [key, canonical(child)]));
  }
  return value;
}

function exactBytes(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`${label} must be a nonnegative safe byte count.`);
  return value;
}

/** Validate generated data against exactly the shipped sources, not file sizes
 * or a silent stale constant. The companion data-only test regenerates every
 * group directly from the stdlib-only curriculum modules.
 */
export function validateNativeOriginMaterialInventory(
  inventory: typeof originInventory,
  sources: Readonly<Record<string, string>>
): readonly InitialBakedMaterial[] {
  if (inventory.format !== "omni-native-origin-material-inventory" || inventory.version !== 1
      || inventory.curriculumId !== "omni-local-capability-curriculum-5"
      || !/^[a-f0-9]{64}$/.test(inventory.curriculumSha256)
      || inventory.basis !== "unique-source-records-not-derived-training-views"
      || inventory.serialization !== "canonical-json-lines-utf8"
      || inventory.sourceTextNormalization !== "line-endings-to-lf"
      || inventory.sourceFiles.length !== 2 || inventory.groups.length !== 3) {
    throw new Error("The native initial-learning material inventory is invalid.");
  }
  for (const source of inventory.sourceFiles) {
    if (!Object.hasOwn(sources, source.path) || sha256(sources[source.path]!.replace(/\r\n?/g, "\n")) !== source.sha256) {
      throw new Error("The native initial-learning material inventory is stale; regenerate it from the shipped curriculum.");
    }
  }
  if (new Set(inventory.sourceFiles.map(source => source.path)).size !== 2
      || new Set(inventory.groups.map(group => group.id)).size !== 3) {
    throw new Error("The native initial-learning inventory repeats a source group.");
  }
  return inventory.groups.map(group => {
    exactBytes(group.bytes, "Native initial-learning bytes");
    if (!Number.isSafeInteger(group.records) || group.records < 1 || !/^[a-f0-9]{64}$/.test(group.sha256)) {
      throw new Error("The native initial-learning source group is invalid.");
    }
    return Object.freeze({ id: `${inventory.curriculumId}/${group.id}`, kind: "native-origin" as const,
      records: group.records, bytes: group.bytes, sha256: group.sha256 });
  });
}

const nativeSources = Object.freeze({
  "engine/omni_core/native_curriculum.py": nativeCurriculumSource,
  "engine/omni_core/ground_up.py": groundUpSource
});
const baked = new Map<WeightLessonFormat, readonly InitialBakedMaterial[]>();

/** Immutable, shipped initial source content only. Derived views, repeated
 * training epochs, schema/wrapper metadata and readiness tests add no bytes.
 */
export function initialBakedMaterialInventory(format: WeightLessonFormat = "ternary"): readonly InitialBakedMaterial[] {
  const cached = baked.get(format);
  if (cached) return cached;
  const result = [...validateNativeOriginMaterialInventory(originInventory, nativeSources)];
  for (const pack of initialCapabilityCurriculumPacks(format)) {
    const payload = pack.records.map(record => JSON.stringify(canonical(record))).join("\n");
    result.push(Object.freeze({ id: pack.id, kind: "capability-pack", records: pack.records.length,
      bytes: Buffer.byteLength(payload, "utf8"), sha256: sha256(payload) }));
  }
  const docs = declaredDocumentationCurriculumPack();
  for (const record of docs.records) {
    if (Buffer.byteLength(record.content, "utf8") !== record.bytes || sha256(record.content) !== record.contentSha256) {
      throw new Error("An initial documentation record differs from its declared bytes.");
    }
    result.push(Object.freeze({ id: `${docs.id}/${record.id}`, kind: "documentation", records: 1,
      bytes: record.bytes, sha256: record.contentSha256 }));
  }
  if (new Set(result.map(record => record.id)).size !== result.length) {
    throw new Error("The initial-learning material inventory repeats an identity.");
  }
  const inventory = Object.freeze(result);
  baked.set(format, inventory);
  return inventory;
}

export function initialLearningMaterialsSummary(selectedBytes: number, selectedEstimate = true): InitialLearningMaterialsSummary {
  exactBytes(selectedBytes, "Selected initial-learning bytes");
  if (typeof selectedEstimate !== "boolean") throw new Error("Initial-learning estimate evidence must be boolean.");
  const bakedBytes = initialBakedMaterialInventory().reduce((total, record) => exactBytes(total + record.bytes,
    "Combined baked initial-learning bytes"), 0);
  exactBytes(bakedBytes + selectedBytes, "Combined initial-learning bytes");
  return Object.freeze({ bakedBytes, selectedBytes, completeness: selectedEstimate ? "estimated" : "complete" });
}
