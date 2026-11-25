import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import { normalizePluginRuntimeModule, validateRuntimeContribution } from "../src/main/pluginRuntimeValidation";
import { PLUGIN_RUNTIME_STUDIO_SLOTS, type PluginRuntimeContribution, type PluginRuntimeMountedContribution } from "../src/shared/pluginRuntime";
import { addPluginModuleStarter, newPluginAuthoringPackage, replaceInteractiveFeature } from "../src/renderer/src/pluginModuleDraft";
import { PluginModuleAuthoring } from "../src/renderer/src/PluginModuleAuthoring";
import { checkedPluginRuntimeContributions, PluginRuntimeContributionItems } from "../src/renderer/src/PluginRuntimeContributions";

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
