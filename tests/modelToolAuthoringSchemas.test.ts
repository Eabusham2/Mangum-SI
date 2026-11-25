import Ajv from "ajv";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { modelToolActionSchemas, modelToolDelegatedExample, modelToolJavascriptExample } from "../src/shared/modelToolAuthoring";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import { addApplicationStarter, APPLICATION_STARTERS } from "../src/renderer/src/pluginApplicationDraft";
import { addPluginBackendStarter, PLUGIN_BACKEND_STARTERS } from "../src/renderer/src/pluginBackendDraft";
import { addPluginModuleStarter, newPluginAuthoringPackage, PLUGIN_MODULE_STARTERS } from "../src/renderer/src/pluginModuleDraft";

describe("model tool authoring schema and registry joins (no code execution)", () => {
  it.each([modelToolJavascriptExample(), modelToolDelegatedExample()])("declares canonical inert package %j", packageValue => {
    const validate = new Ajv({ strict: false }).compile(modelToolActionSchemas().create);
    expect(validate({ package: packageValue }), JSON.stringify(validate.errors)).toBe(true);
    const canonical = canonicalPluginPackage(packageValue);
    expect(canonical.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(canonical.package.manifest.id).toBe(packageValue.manifest.id);
  });

  it("accepts all existing maker feature families rather than reducing creation to wrappers or pure scripts", () => {
    let packageValue = newPluginAuthoringPackage();
    for (const starter of PLUGIN_MODULE_STARTERS) packageValue = addPluginModuleStarter(packageValue, starter.id).packageValue;
    for (const starter of PLUGIN_BACKEND_STARTERS) packageValue = addPluginBackendStarter(packageValue, starter.id).packageValue;
    for (const starter of APPLICATION_STARTERS) packageValue = addApplicationStarter(packageValue, starter.id).packageValue;
    packageValue.manifest.runtimeModules![0]!.script = 'throw new Error("Do not execute source during schema validation")';
    packageValue.manifest.backendModules![0]!.source = 'raise RuntimeError("Do not execute backend source")';
    packageValue.manifest.applicationModules![0]!.source = 'throw new Error("Do not execute application source")';
    const validate = new Ajv({ strict: false }).compile(modelToolActionSchemas().create);
    expect(validate({ package: packageValue }), JSON.stringify(validate.errors)).toBe(true);
    const canonical = canonicalPluginPackage(packageValue).package;
    expect(canonical.manifest.runtimeModules).toHaveLength(PLUGIN_MODULE_STARTERS.length);
    expect(canonical.manifest.backendModules).toHaveLength(PLUGIN_BACKEND_STARTERS.length);
    expect(canonical.manifest.applicationModules).toHaveLength(APPLICATION_STARTERS.length);
    const noStaticTools = modelToolJavascriptExample();
    noStaticTools.manifest.tools = [];
    noStaticTools.manifest.runtimeModules = [];
    noStaticTools.manifest.applicationModules = canonical.manifest.applicationModules;
    expect(validate({ package: noStaticTools }), JSON.stringify(validate.errors)).toBe(true);
  });

  it("keeps request envelopes closed so model operands cannot claim approval or mutate a reviewed activation source", () => {
    const ajv = new Ajv({ strict: false }), schemas = modelToolActionSchemas();
    const create = ajv.compile(schemas.create), activate = ajv.compile(schemas.activate), list = ajv.compile(schemas.list);
    expect(create({ package: modelToolJavascriptExample(), approved: true })).toBe(false);
    expect(create({ package: "not a package" })).toBe(false);
    expect(activate({ pluginId: "model-text-stats", contentSha256: "a".repeat(64) })).toBe(true);
    expect(activate({ pluginId: "model-text-stats", contentSha256: "a".repeat(64), approved: true })).toBe(false);
    expect(activate({ pluginId: "model-text-stats", contentSha256: "wrong" })).toBe(false);
    expect(activate({ pluginId: "model-text-stats", contentSha256: "a".repeat(64), package: modelToolJavascriptExample() })).toBe(false);
    expect(list({})).toBe(true);
    expect(list({ brainId: "another-brain" })).toBe(false);
  });

  it("publishes a complete executable-source example in the baked guide without executing it", () => {
    const guide = readFileSync(resolve(import.meta.dirname, "../docs/v2/plugins.md"), "utf8");
    const section = guide.split("### A complete JavaScript tool request")[1]!.split("## Add and use a plugin")[0]!;
    const request = JSON.parse(section.match(/```json\n([\s\S]*?)\n```/)![1]!);
    const validate = new Ajv({ strict: false }).compile(modelToolActionSchemas().create);
    expect(validate(request), JSON.stringify(validate.errors)).toBe(true);
    expect(canonicalPluginPackage(request.package).package.manifest.runtimeModules?.[0]?.script).toContain("registerTool");
    expect(guide).toContain("Manual **New plugin**, **Paste JSON**, and **Import package** stay direct");
  });
});
