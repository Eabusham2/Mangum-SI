import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import origin from "../architecture/initial-origin-material-inventory-v1.json";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";
import { declaredDocumentationCurriculumPack } from "../src/main/documentationCurriculumPack";
import {
  initialBakedMaterialInventory, initialLearningMaterialsSummary, validateNativeOriginMaterialInventory
} from "../src/main/initialLearningMaterialInventory";

const root = resolve(import.meta.dirname, "..");
const digest = (value: string) => createHash("sha256").update(value, "utf8").digest("hex");

describe("initial-learning source DATA inventory", () => {
  it("regenerates exact native source metadata using no brain or neural imports", () => {
    const regenerated = JSON.parse(execFileSync(process.env.OMNI_TEST_PYTHON ?? "python3", [
      resolve(root, "tests/helpers/initial_origin_material_inventory.py"), root
    ], { encoding: "utf8", timeout: 10000, maxBuffer: 64 * 1024,
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } }));
    expect(regenerated).toEqual(origin);
    expect(origin.groups.reduce((sum, group) => sum + group.records, 0)).toBe(67);
    expect(origin.groups.reduce((sum, group) => sum + group.bytes, 0)).toBe(8755);
  });

  it("fails closed when bundled native curriculum differs from its generated metadata", () => {
    const sources = Object.fromEntries(origin.sourceFiles.map(source => [source.path,
      readFileSync(resolve(root, source.path), "utf8")]));
    expect(validateNativeOriginMaterialInventory(origin, sources)).toHaveLength(3);
    expect(validateNativeOriginMaterialInventory(origin, Object.fromEntries(Object.entries(sources)
      .map(([path, content]) => [path, content.replace(/\n/g, "\r\n")])))).toHaveLength(3);
    expect(() => validateNativeOriginMaterialInventory(origin, { ...sources,
      [origin.sourceFiles[0]!.path]: sources[origin.sourceFiles[0]!.path] + "\n" })).toThrow(/stale/);
    expect(() => validateNativeOriginMaterialInventory(origin, {})).toThrow(/stale/);
  });

  it("uses the same complete roster as initial teaching, without executing it", () => {
    const packs = initialCapabilityCurriculumPacks();
    expect(packs.map(pack => pack.id)).toContain("native-call-transcript-before-speech-1");
    expect(new Set(packs.map(pack => pack.id)).size).toBe(packs.length);
    expect(packs[0]!.id).toBe("specific-learn-fact-check-1");
    expect(packs.every(pack => pack.executedHostActions === false)).toBe(true);
    const source = readFileSync(resolve(root, "src/main/brainService.ts"), "utf8");
    const initial = source.slice(source.indexOf("async teachInitialCapabilities("),
      source.indexOf("private async commitSupplementaryCapabilities("));
    expect(initial).toContain("initialCapabilityCurriculumPacks()");
    expect(initial).toContain("for (const supplement of supplements)");
    const inventory = initialBakedMaterialInventory();
    expect(inventory.filter(row => row.kind === "capability-pack").map(row => row.id))
      .toEqual(packs.map(pack => pack.id));
  });

  it("counts actual normalized manuals, not source-code files or wrapper schemas", () => {
    const inventory = initialBakedMaterialInventory();
    const docs = declaredDocumentationCurriculumPack();
    expect(inventory).toHaveLength(3 + initialCapabilityCurriculumPacks().length + docs.records.length);
    const docRows = inventory.filter(row => row.kind === "documentation");
    expect(docRows.map(row => row.bytes)).toEqual(docs.records.map(row => Buffer.byteLength(row.content, "utf8")));
    expect(docRows.map(row => row.sha256)).toEqual(docs.records.map(row => digest(row.content)));
    expect(Object.isFrozen(inventory)).toBe(true);
    expect(inventory.every(Object.isFrozen)).toBe(true);
    expect(initialBakedMaterialInventory()).toBe(inventory);
  });

  it("adds only selected-source bytes and preserves uncertainty, with exact overflow checks", () => {
    const bakedBytes = initialBakedMaterialInventory().reduce((sum, row) => sum + row.bytes, 0);
    expect(initialLearningMaterialsSummary(0, false)).toEqual({ bakedBytes, selectedBytes: 0, completeness: "complete" });
    expect(initialLearningMaterialsSummary(4096)).toEqual({ bakedBytes, selectedBytes: 4096, completeness: "estimated" });
    expect(initialLearningMaterialsSummary(4096, false)).toEqual({ bakedBytes, selectedBytes: 4096, completeness: "complete" });
    for (const bytes of [-1, NaN, Infinity, 0.5, Number.MAX_SAFE_INTEGER]) {
      expect(() => initialLearningMaterialsSummary(bytes)).toThrow();
    }
  });
});
