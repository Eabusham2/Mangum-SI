import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import {
  compileRuntimeActionInput,
  validateRuntimeContribution,
  validateRuntimeTool,
  normalizePluginRuntimeModule
} from "../src/main/pluginRuntimeValidation";
import {
  type PluginRuntimeContribution,
  type PluginRuntimeModuleDefinition,
  type PluginRuntimeToolDefinition,
  type PluginRuntimeParserStep,
  type PluginRuntimeParserStepResult,
  PLUGIN_RUNTIME_STUDIO_SLOTS,
  type PluginRuntimeMountedContribution
} from "../src/shared/pluginRuntime";
import { PluginModuleAuthoring } from "../src/renderer/src/PluginModuleAuthoring";
import {
  PLUGIN_MODULE_STARTERS,
  addPluginModuleStarter,
  newPluginAuthoringPackage,
  pluginStyleModuleCss,
  readPluginAuthoringPackage,
  removePluginRuntimeModule,
  replacePluginRuntimeModule,
  replacePluginStyleModuleCss,
  replaceInteractiveFeature
} from "../src/renderer/src/pluginModuleDraft";
import { checkedPluginRuntimeContributions, PluginRuntimeContributionItems } from "../src/renderer/src/PluginRuntimeContributions";
import type { OmniPluginPackage } from "../src/shared/plugins";
import { addPluginBackendStarter, backendDraftSelections, backendJsonObject, backendSchemaProperties, checkBackendDraftModules,
  PLUGIN_BACKEND_STARTERS, removePluginBackendModule, replacePluginBackendModule } from "../src/renderer/src/pluginBackendDraft";

/** Known local template bodies only; no renderer process, worker, host effects or AI. */
function moduleFixture(kind: typeof PLUGIN_MODULE_STARTERS[number]["id"]) {
  return addPluginModuleStarter(newPluginAuthoringPackage(), kind).packageValue.manifest.runtimeModules![0]!;
}

describe("feature module authoring", () => {
  it("creates valid real feature, CSS, typed-tool and streaming-parser packages without changing the input", () => {
    const original = newPluginAuthoringPackage(), before = JSON.stringify(original);
    let combined = original;
    for (const starter of PLUGIN_MODULE_STARTERS) {
      const next = addPluginModuleStarter(combined, starter.id);
      expect(() => canonicalPluginPackage(next.packageValue)).not.toThrow();
      combined = next.packageValue;
    }
    expect(JSON.stringify(original)).toBe(before);
    expect(combined.manifest.runtimeModules).toHaveLength(5);
    expect(combined.manifest.interactivePanels).toHaveLength(1);
    expect(combined.manifest.trainingFormats[0]).toMatchObject({ extensions: ["omnitext"], parser: { kind: "runtime-stream", moduleId: "parser", output: "jsonl" } });
    expect(combined.manifest.capabilities).toEqual([{ toolId: "data.training-parser", actions: ["parser"], reason: expect.any(String) }]);
    const duplicate = addPluginModuleStarter(combined, "parser");
    expect(duplicate.moduleId).toBe("parser-2"); expect(() => canonicalPluginPackage(duplicate.packageValue)).not.toThrow();
  });

  it("keeps arbitrary existing package sections and immutable edit lineage when adding or editing code", () => {
    const base = { ...newPluginAuthoringPackage(), parentSha256: "a".repeat(64) };
    base.manifest.panels.push({ id: "kept", title: "Existing", html: "<p>Keep me.</p>" });
    const next = addPluginModuleStarter(base, "feature");
    const module = next.packageValue.manifest.runtimeModules![0]!;
    const edited = replacePluginRuntimeModule(next.packageValue, module.id, { ...module, script: module.script + "\n// Local edit" });
    expect(edited.parentSha256).toBe(base.parentSha256); expect(edited.manifest.panels).toEqual(base.manifest.panels);
    expect(next.packageValue.manifest.runtimeModules![0]!.script).not.toContain("Local edit");
    expect(() => replacePluginRuntimeModule(edited, module.id, { ...module, id: "other" })).toThrow("selected module changed");
  });

  it("edits recognized stylesheet data without executing or deleting custom module code", () => {
    const module = moduleFixture("style"), script = module.script + "\n// Keep my extra callback";
    expect(pluginStyleModuleCss(script)).toContain("@media");
    const changed = replacePluginStyleModuleCss(script, ".chat { gap: 22px; }");
    expect(pluginStyleModuleCss(changed)).toBe(".chat { gap: 22px; }"); expect(changed).toContain("Keep my extra callback");
    expect(pluginStyleModuleCss("globalThis.doNotRun()" )).toBeUndefined();
    expect(() => replacePluginStyleModuleCss("arbitrary()", "body{}" )).toThrow("style envelope");
  });

  it("removes only the draft module and its parser declarations, keeping other format permissions", () => {
    const first = addPluginModuleStarter(newPluginAuthoringPackage(), "parser");
    const second = addPluginModuleStarter(first.packageValue, "parser");
    const kept = addPluginModuleStarter(second.packageValue, "feature");
    const removed = removePluginRuntimeModule(kept.packageValue, first.moduleId);
    expect(removed.manifest.runtimeModules?.map(module => module.id)).toEqual(["parser-2", "feature"]);
    expect(removed.manifest.trainingFormats.map(format => format.id)).toEqual(["parser-2"]);
    expect(removed.manifest.capabilities[0]!.actions).toEqual(["parser-2"]);
    expect(() => canonicalPluginPackage(removed)).not.toThrow();
  });

  it("presents executable source, CSS and package JSON editing without running any code or requesting access", () => {
    const feature = addPluginModuleStarter(newPluginAuthoringPackage(), "feature").packageValue;
    const html = renderToStaticMarkup(<PluginModuleAuthoring value={JSON.stringify(feature)} onChange={() => { throw new Error("render is read-only"); }} />);
    expect(html).toContain("Feature JavaScript"); expect(html).toContain("Complete package JSON");
    expect(html).toContain("+ Training format"); expect(html).toContain("explicitly activate");
    expect(html).not.toContain("activate its reviewed version");
    expect(html).not.toContain("JSON only"); expect(html).not.toContain('aria-label="Edit module"');
    const style = addPluginModuleStarter(newPluginAuthoringPackage(), "style").packageValue;
    expect(renderToStaticMarkup(<PluginModuleAuthoring value={JSON.stringify(style)} onChange={() => undefined} />)).toContain("Feature stylesheet");
    expect(() => readPluginAuthoringPackage("arbitrary()" )).toThrow();
    expect(() => readPluginAuthoringPackage(JSON.stringify({ ...feature, manifest: { ...feature.manifest, trainingFormats: [null] } }))).toThrow("Training formats");
  });

  it("opens complete package JSON for the manual paste entrypoint without requesting clipboard access", () => {
    const html = renderToStaticMarkup(<PluginModuleAuthoring value={JSON.stringify(newPluginAuthoringPackage())}
      showPackageJson onChange={() => { throw new Error("render is read-only"); }} />);
    expect(html).toContain('<details open=""><summary>Complete package JSON · paste or edit</summary>');
    expect(html).toContain('aria-label="Plugin package JSON"');
  });

  it("feature callbacks use supported declared placements and publish inert button/menu/panel payloads", async () => {
    const module = moduleFixture("feature"), contributions: PluginRuntimeContribution[] = [], handlers = new Map<string, () => unknown>();
    let activate: (() => unknown) | undefined;
    const runtime = { onActivate: (fn: () => unknown) => { activate = fn; }, on: (event: string, fn: () => unknown) => handlers.set(event, fn),
      ui: { put: async (value: PluginRuntimeContribution) => { contributions.push(validateRuntimeContribution(value, module)); } } };
    new Function("globalThis", module.script)({ omniRuntime: runtime });
    expect(contributions).toHaveLength(0); await activate!();
    expect(contributions.map(value => value.kind)).toEqual(["button", "menu"]);
    await handlers.get("ui:open")!(); expect(contributions.at(-1)).toMatchObject({ kind: "panel", slot: "tools" });
    await handlers.get("chat.action")!(); expect(contributions.at(-1)?.html).toContain("chat action event");
  });

  it("the tool starter registers a real typed local handler only on activation", async () => {
    const module = moduleFixture("tool"); let activate: (() => unknown) | undefined;
    let registered: { definition: PluginRuntimeToolDefinition; handlers: Record<string, (value: { text: string }) => unknown> } | undefined;
    new Function("globalThis", module.script)({ omniRuntime: { onActivate: (fn: () => unknown) => { activate = fn; },
      registerTool: async (definition: PluginRuntimeToolDefinition, handlers: Record<string, (value: { text: string }) => unknown>) => {
        registered = { definition: validateRuntimeTool(definition), handlers };
      } } });
    expect(registered).toBeUndefined(); await activate!();
    const validate = compileRuntimeActionInput(registered!.definition.actions[0]!.inputSchema);
    expect(validate({ text: "A😀" })).toBe(true); expect(validate({ text: 3 })).toBe(false);
    expect(registered!.handlers.measure!({ text: "A😀" })).toEqual({ characters: 2 });
  });

  it("the parser starter streams split UTF-8 into bounded complete JSONL without a model or whole-file buffer", async () => {
    const module: PluginRuntimeModuleDefinition = moduleFixture("parser");
    let parser: { push(step: PluginRuntimeParserStep): PluginRuntimeParserStepResult; drain(step: PluginRuntimeParserStep): PluginRuntimeParserStepResult } | undefined;
    new Function("globalThis", module.script)({ omniRuntime: { context: { purpose: "training-parser" }, registerParser: (value: typeof parser) => { parser = value; } } });
    const input = Buffer.from("A😀B\nsecond line", "utf8"), pieces = [input.subarray(0, 3), input.subarray(3, 5), input.subarray(5)];
    const output: Buffer[] = []; let sequence = 0;
    for (const bytes of [...pieces, Buffer.alloc(0)]) {
      const step: PluginRuntimeParserStep = { id: `push-${sequence}`, operation: "push", sequence: sequence++, maxOutputBytes: 3,
        inputBase64: bytes.toString("base64"), final: bytes.length === 0 };
      let result = parser!.push(step);
      while (result.state === "output") {
        const part = Buffer.from(result.outputBase64, "base64"); expect(part.length).toBeLessThanOrEqual(3); output.push(part);
        result = parser!.drain({ ...step, operation: "drain" });
      }
      expect(result.state).toBe(step.final ? "done" : "need-input");
    }
    const records = Buffer.concat(output).toString("utf8").trimEnd().split("\n").map(line => JSON.parse(line) as { text: string });
    expect(records.map(record => record.text).join("")).toBe(input.toString("utf8"));
  });
});

function fixture() {
  const p = addPluginModuleStarter(newPluginAuthoringPackage(), "interactive").packageValue;
  return { p, module: p.manifest.runtimeModules![0]!, panel: p.manifest.interactivePanels![0]! };
}
describe("user-authored interactive add-on features (no engine or host effects)", () => {
  it("creates an immutable valid package and contributes its real scripted feature only on activation", async () => {
    const f = fixture(); expect(() => canonicalPluginPackage(f.p)).not.toThrow();
    const seen: PluginRuntimeContribution[] = []; let activate: (() => Promise<unknown>) | undefined;
    new Function("globalThis", f.module.script)({ omniRuntime: {
      onActivate: (fn: () => Promise<unknown>) => { activate = fn; },
      ui: { put: (value: unknown) => { seen.push(validateRuntimeContribution(value, f.module, new Set([f.panel.id]))); } }
    } });
    expect(seen).toHaveLength(0); await activate!();
    expect(seen).toEqual([{ id: "app", kind: "interactive-panel", slot: "chat.after", title: "My interactive feature", panelId: f.panel.id }]);
    expect(f.panel.script).toContain("addEventListener"); expect(f.panel.tools).toEqual([]);
  });

  it("supports declared app placements but never silently accepts an unmounted or undeclared slot", () => {
    const f = fixture();
    for (const slot of PLUGIN_RUNTIME_STUDIO_SLOTS) {
      const module = normalizePluginRuntimeModule({ ...f.module, ui: { kinds: ["interactive-panel"], slots: [slot] } });
      expect(validateRuntimeContribution({ id: "feature", kind: "interactive-panel", slot, panelId: f.panel.id }, module, new Set([f.panel.id])).slot).toBe(slot);
    }
    expect(() => normalizePluginRuntimeModule({ ...f.module, ui: { ...f.module.ui, slots: ["made-up.surface"] } })).toThrow(/does not mount/);
    expect(() => validateRuntimeContribution({ id: "feature", kind: "interactive-panel", slot: "settings.after", panelId: f.panel.id }, f.module, new Set([f.panel.id]))).toThrow(/reviewed manifest/);
  });

  it("refuses other-package panel identities and injected code/URL fields", () => {
    const f = fixture(), input = { id: "feature", kind: "interactive-panel", slot: "chat.after", panelId: f.panel.id };
    expect(() => validateRuntimeContribution(input, f.module, new Set())).toThrow(/own reviewed immutable/);
    for (const extra of [{ html: "<script>bad()</script>" }, { css: "body{}" }, { event: "self-approve" }, { url: "https://example.invalid" }])
      expect(() => validateRuntimeContribution({ ...input, ...extra }, f.module, new Set([f.panel.id]))).toThrow();
  });

  it("edits HTML/CSS/interaction code as a draft without running it or mutating installed input", () => {
    const f = fixture(), before = JSON.stringify(f.p);
    const next = replaceInteractiveFeature(f.p, f.panel.id, { ...f.panel, html: '<output id="answer">Ready</output>', script: "document.querySelector('#answer').textContent = 'Edited';" });
    expect(JSON.stringify(f.p)).toBe(before); expect(next.manifest.interactivePanels![0]!.script).toContain("Edited");
    expect(() => canonicalPluginPackage(next)).not.toThrow();
    const html = renderToStaticMarkup(<PluginModuleAuthoring value={JSON.stringify(next)} onChange={() => { throw new Error("render cannot write"); }} />);
    expect(html).toContain("+ Interactive feature"); expect(html).toContain("Interactive feature editor");
    expect(html).toContain("Interactive feature script"); expect(html).not.toContain("<script>");
  });

  it("mounts only exact current-owner interactive panels through the existing explicit host relay", () => {
    const f = fixture(); const value: PluginRuntimeMountedContribution = { id: "app", kind: "interactive-panel", slot: "training.after",
      title: "Owned interactive add-on", panelId: f.panel.id, brainId: "selected", pluginId: f.p.manifest.id,
      contentSha256: "a".repeat(64), moduleId: f.module.id, sessionId: "owned-session", revision: 1 };
    expect(checkedPluginRuntimeContributions("other", [value])).toEqual([]);
    expect(checkedPluginRuntimeContributions("selected", [value])).toEqual([value]);
    expect(checkedPluginRuntimeContributions("selected", [{ ...value, panelId: "../foreign" }])).toEqual([]);
    const html = renderToStaticMarkup(<PluginRuntimeContributionItems slot="training.after" values={[value]} pending="" visibleError="" onInvoke={() => undefined} />);
    expect(html).toContain("Owned interactive add-on"); expect(html).not.toContain("<script>"); expect(html).not.toContain(f.panel.script);
  });
});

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
