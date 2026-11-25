/** Presentation only. No app window, plugin source, engine or brain runs. */
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ApplicationAddonsPanel, APPLICATION_ADDONS_PANEL_ID } from "../src/renderer/src/ApplicationAddonsPanel";

describe("global Add-ons entry", () => {
  it("uses the existing modal and plugin manager without requiring a brain", () => {
    const html = renderToStaticMarkup(<ApplicationAddonsPanel onClose={() => {}} />);
    expect(html).toContain(`id="${APPLICATION_ADDONS_PANEL_ID}"`);
    expect(html).toContain('aria-modal="true"');
    expect(html).toContain('aria-label="Close add-ons"');
    expect(html).toContain('class="onboarding-tour"');
    const source = readFileSync(new URL("../src/renderer/src/ApplicationAddonsPanel.tsx", import.meta.url), "utf8");
    expect(source).toContain("<PluginManager api={api} onNotice={setNotice} />");
    expect(source).not.toMatch(/brainId=|\.load\(|\.create\(|\.configure\(|\.invoke\(/);
    expect(source).toContain("useWorkspaceBackScope"); expect(source).toContain("modal.showModal()");
    expect(source).toContain("modal?.close()"); expect(source).toContain("previous.focus({ preventScroll: true })");
  });
  it("opens through a global titlebar action without changing RCC controls or replacing workspace routes", () => {
    const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    expect(source).toContain('onClick={onAddons} title="Add-ons"');
    expect(source).toContain('aria-controls={addonsOpen ? APPLICATION_ADDONS_PANEL_ID : undefined}');
    expect(source).toContain('onAddons={() => { setModelConnectionsOpen(false); setOnboardingOpen(false); setPersonalizationOpen(false); setAddonsOpen(true); }}');
    expect(source).toContain('<ApplicationAddonsPanel api={window.omni?.plugins} onClose={() => setAddonsOpen(false)} />');
    expect(source).toContain('<PluginManager key={brain.id} brainId={brain.id}');
  });
});
