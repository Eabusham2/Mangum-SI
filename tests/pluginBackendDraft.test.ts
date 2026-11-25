import { describe, expect, it } from "vitest";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import type { OmniPluginPackage } from "../src/shared/plugins";
import { newPluginAuthoringPackage, readPluginAuthoringPackage } from "../src/renderer/src/pluginModuleDraft";
import { addPluginBackendStarter, backendDraftSelections, backendJsonObject, backendSchemaProperties, checkBackendDraftModules,
  PLUGIN_BACKEND_STARTERS, removePluginBackendModule, replacePluginBackendModule } from "../src/renderer/src/pluginBackendDraft";

describe("trusted backend package drafts — text only, no worker or brain", () => {
  it("adds arbitrary Python modules while preserving existing package sections and immutable lineage", () => {
    const original: OmniPluginPackage = { ...newPluginAuthoringPackage(), parentSha256: "b".repeat(64) };
    original.manifest.documentation = "Existing instructions";
    original.manifest.panels.push({ id: "kept", title: "Keep", html: "<p>Existing panel</p>" });
    const before = JSON.stringify(original);
    let combined = original;
    for (const kind of PLUGIN_BACKEND_STARTERS) {
      combined = addPluginBackendStarter(combined, kind.id).packageValue;
      expect(() => canonicalPluginPackage(combined)).not.toThrow();
    }
    expect(JSON.stringify(original)).toBe(before);
    expect(combined.parentSha256).toBe(original.parentSha256);
    expect(combined.manifest.panels).toEqual(original.manifest.panels);
    expect(combined.manifest.documentation).toBe(original.manifest.documentation);
    expect(readPluginAuthoringPackage(JSON.stringify(combined))).toEqual(combined);
    expect(combined.manifest.backendModules).toHaveLength(4);
    const added = addPluginBackendStarter(combined, "custom");
    expect(added.moduleId).toBe("backend-custom-2");
  });

  it("does not evaluate Python or restrict authors to the supplied modes", () => {
    const added = addPluginBackendStarter(newPluginAuthoringPackage(), "custom"), module = added.packageValue.manifest.backendModules![0]!;
    const source = "import os\n\ndef around_request(ctx, call_next):\n    ctx.worker.my_arbitrary_feature = ctx.settings\n    return call_next()\n";
    const changed = replacePluginBackendModule(added.packageValue, module.id, { ...module, source,
      settingsSchema: { type: "object", additionalProperties: true }, defaults: { nested: { pluginOwnedMode: [1, "custom", true] } } });
    expect(readPluginAuthoringPackage(JSON.stringify(changed)).manifest.backendModules?.[0]?.source).toBe(source);
    expect(added.packageValue.manifest.backendModules![0]!.source).not.toBe(source);
  });

  it("requires object-shaped schema/defaults without treating incomplete draft text as executable", () => {
    const { packageValue } = addPluginBackendStarter(newPluginAuthoringPackage(), "custom");
    const module = packageValue.manifest.backendModules![0]!;
    for (const malformed of [null, {}, { ...module, source: 1 }, { ...module, language: "javascript" }, { ...module, settingsSchema: [] }, { ...module, defaults: null }]) {
      expect(() => checkBackendDraftModules([malformed])).toThrow("Backend modules");
      expect(() => readPluginAuthoringPackage(JSON.stringify({ ...packageValue, manifest: { ...packageValue.manifest, backendModules: [malformed] } }))).toThrow("Backend modules");
    }
    expect(() => backendJsonObject("[]", "Defaults")).toThrow("Defaults must be a JSON object");
    expect(() => backendJsonObject("null")).toThrow();
    expect(() => backendJsonObject("{broken")).toThrow();
    expect(backendJsonObject('{"nested":{"a":[1,true]}}')).toEqual({ nested: { a: [1, true] } });
  });

  it("keeps every new module off and clones settings without erasing arbitrary module-owned data", () => {
    const { packageValue } = addPluginBackendStarter(newPluginAuthoringPackage(), "custom");
    const modules = packageValue.manifest.backendModules!, defaults = backendDraftSelections(modules);
    expect(defaults).toEqual([{ moduleId: "backend-custom", enabled: false, values: { customMode: false } }]);
    defaults[0]!.values.customMode = true;
    expect(modules[0]!.defaults.customMode).toBe(false);
    const prior = { moduleId: "backend-custom", enabled: true, values: { customMode: true, custom: { retained: [3] } } };
    const inherited = backendDraftSelections(modules, [prior]);
    (inherited[0]!.values.custom as { retained: number[] }).retained.push(4);
    expect(prior.values.custom.retained).toEqual([3]);
  });

  it("removes only the selected native draft module and rejects stale or duplicate ID replacements", () => {
    const one = addPluginBackendStarter(newPluginAuthoringPackage(), "custom"), two = addPluginBackendStarter(one.packageValue, "branch");
    const selected = two.packageValue.manifest.backendModules![0]!;
    expect(() => replacePluginBackendModule(two.packageValue, "missing", selected)).toThrow("selected backend module changed");
    expect(() => replacePluginBackendModule(two.packageValue, selected.id, { ...selected, id: two.moduleId })).toThrow("already exists");
    const renamed = replacePluginBackendModule(two.packageValue, selected.id, { ...selected, id: "my-own-algorithm" });
    expect(renamed.manifest.backendModules?.map(item => item.id)).toEqual(["my-own-algorithm", two.moduleId]);
    expect(removePluginBackendModule(renamed, two.moduleId).manifest.backendModules?.map(item => item.id)).toEqual(["my-own-algorithm"]);
  });

  it("describes partial recall and learning experiments honestly and exposes nested settings through JSON", () => {
    const learning = addPluginBackendStarter(newPluginAuthoringPackage(), "learning").packageValue.manifest.backendModules![0]!;
    const recall = addPluginBackendStarter(newPluginAuthoringPackage(), "recall").packageValue.manifest.backendModules![0]!;
    expect(learning.defaults).toEqual({ pause: false }); expect(learning.source).toContain("not every possible neural write");
    expect(recall.defaults).toEqual({ suppressRecall: false }); expect(recall.source).toContain("without deletion");
    const schema = { ...recall, settingsSchema: { properties: { suppressRecall: { type: "boolean" }, complex: { type: "object" }, malformed: null } } };
    expect(backendSchemaProperties(schema).map(([key]) => key)).toEqual(["suppressRecall", "complex"]);
  });
});
