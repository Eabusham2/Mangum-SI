/** Static declarations only: no brain, engine, tool dispatch or training. */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import Ajv from "ajv";
import { describe, expect, it } from "vitest";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { declaredAdobeCapabilityPack } from "../src/main/adobeCapabilityPack";
import { declaredHtmlArtifactCapabilityPack } from "../src/main/htmlArtifactCapabilityPack";
import { declaredLocalTeacherCapabilityPack } from "../src/main/localTeacherCapabilityPack";
import { declaredProcessMemoryCapabilityPack } from "../src/main/processMemoryCapabilityPack";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";

const declarations = [
  ["local teacher", declaredLocalTeacherCapabilityPack],
  ["HTML artifacts", declaredHtmlArtifactCapabilityPack],
  ["process memory", declaredProcessMemoryCapabilityPack],
  ["Adobe", declaredAdobeCapabilityPack]
] as const;

// Reproduce the native validator's sorted JSON identity independently of each
// pack's implementation. Nothing in this check evaluates learning examples.
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object") return `{${Object.keys(value).sort().map(key =>
    `${JSON.stringify(key)}:${canonical((value as Record<string, unknown>)[key])}`).join(",")}}`;
  const result = JSON.stringify(value);
  if (result === undefined) throw new Error("Capability declarations must contain JSON values.");
  return result;
}

describe("added initial capability declarations", () => {
  for (const [label, declare] of declarations) {
    it(`${label} has a deterministic native-compatible canonical identity`, () => {
      const pack = declare(), { sha256, ...body } = pack;
      expect(pack).toMatchObject({ format: "omni-declared-capability-pack", version: 1,
        sourceKind: "project-authored-declared-examples", executedHostActions: false,
        preferenceLabels: false, rewardModel: false });
      expect(sha256).toBe(createHash("sha256").update(canonical(body), "utf8").digest("hex"));
      expect(declare()).toEqual(pack);
    });

    it(`${label} examples match their actual structured route schemas`, () => {
      const pack = declare(), ajv = new Ajv({ strict: false });
      expect(pack.records.length).toBeGreaterThan(0);
      expect(new Set(pack.records.map(record => record.utterance)).size).toBe(pack.records.length);
      for (const record of pack.records) {
        expect(record.kind).toBe("tool");
        const route = pack.schemas.find(schema => schema.id === record.toolId);
        expect(route, record.toolId ?? "missing route").toBeDefined();
        expect(route!.grant).not.toBe("off");
        expect(route!.actions).toContain(record.action);
        const schema = route!.actionInputSchemas[record.action!];
        expect(schema, `${record.toolId}.${record.action}`).toBeDefined();
        const validate = ajv.compile(schema!);
        expect(validate(record.arguments), `${record.toolId}.${record.action}: ${ajv.errorsText(validate.errors)}`).toBe(true);
      }
    });
  }

  it("describing hypothetical process-memory routes does not change any runtime default grant", () => {
    const before = structuredClone(DEFAULT_TOOL_PERMISSIONS);
    const pack = declaredProcessMemoryCapabilityPack();
    expect(pack.id).toBe("os-process-memory-tools-3");
    expect(pack.schemas.find(schema => schema.id === "system.memory")?.grant).toBe("ask");
    expect(DEFAULT_TOOL_PERMISSIONS.find(permission => permission.toolId === "system.memory")?.level).toBe("off");
    expect(DEFAULT_TOOL_PERMISSIONS).toEqual(before);
    expect(pack.records.some(record => /Only after the user enables DMA/.test(record.utterance))).toBe(true);
    expect(pack.executedHostActions).toBe(false);
  });

  it("teaches all four declarations during initial setup before marking the brain ready", () => {
    const readSource = (path: string): string => readFileSync(resolve(import.meta.dirname, "..", path), "utf8");
    const service = readSource("src/main/brainService.ts");
    const initial = service.slice(service.indexOf("async teachInitialCapabilities("),
      service.indexOf("private async commitSupplementaryCapabilities("));
    expect(initial).toContain("const authorize = async");
    const returnPosition = initial.indexOf("return receipt;");
    expect(returnPosition).toBeGreaterThan(0);
    const packs = initialCapabilityCurriculumPacks();
    for (const [name, factory] of declarations) {
      const pack = factory();
      expect(packs.find(value => value.id === pack.id)?.sha256, name).toBe(pack.sha256);
    }
    expect(initial.indexOf("initialCapabilityCurriculumPacks()")).toBeLessThan(returnPosition);
    const supplement = initial.indexOf("await this.commitSupplementaryCapabilities(brainId, supplement, signal, authorize);");
    expect(supplement).toBeGreaterThan(0);
    expect(supplement).toBeLessThan(returnPosition);
    expect(packs.find(value => value.id === declaredHtmlArtifactCapabilityPack().id)?.records.some(record =>
      record.arguments.chatDraft === true && String(record.arguments.script).includes("omniArtifact.proposeChatDraft"))).toBe(true);
    const coordinator = readSource("src/main/buildInitializationCoordinator.ts");
    const docs = coordinator.indexOf("await this.service.teachInitialDocumentation(brainId);");
    const capabilities = coordinator.indexOf("await this.service.teachInitialCapabilities(brainId);");
    const complete = coordinator.indexOf("await this.repository.completeInitialization(brainId);");
    expect(docs).toBeGreaterThan(0);
    expect(capabilities).toBeGreaterThan(docs);
    expect(complete).toBeGreaterThan(capabilities);
  });
});
