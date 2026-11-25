import React from "react";
import { readFileSync } from "node:fs";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModelConnectionsPanel, MODEL_CONNECTIONS_PANEL_ID } from "../src/renderer/src/ModelConnectionsPanel";

describe("app-wide model connections", () => {
  it("reuses the existing form and modal styles with no brain or execution controls", () => {
    const html = renderToStaticMarkup(<ModelConnectionsPanel onClose={() => {}} />);
    expect(html).toContain(`id="${MODEL_CONNECTIONS_PANEL_ID}"`);
    expect(html).toContain('aria-modal="true"'); expect(html).toContain('aria-label="Close model connections"');
    expect(html).toContain("external-advice-panel--embedded"); expect(html).toContain("Shared across the app");
    expect(html).toContain("OpenUncensored"); expect(html).toContain("OpenCode");
    expect(html).not.toContain("Run as agent"); expect(html).not.toContain("Assistant history");
    const source = readFileSync(new URL("../src/renderer/src/ModelConnectionsPanel.tsx", import.meta.url), "utf8");
    expect(source).toContain("<ExternalAdvicePanel api={api} embedded");
    expect(source).not.toMatch(/brainId=|brain\.load|brain\.create|\.history\(/);
    expect(source).toContain("useWorkspaceBackScope"); expect(source).toContain("modal.showModal()");
    expect(source).toContain("modal?.close()"); expect(source).toContain("previous.focus({ preventScroll: true })");
  });
  it("places the entry in the global home titlebar independently of brain selection", () => {
    const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    expect(source).toContain('onClick={onModelConnections} title="Model connections"');
    expect(source).toContain('aria-controls={modelConnectionsOpen ? MODEL_CONNECTIONS_PANEL_ID : undefined}');
    expect(source).toContain('<ModelConnectionsPanel api={window.omni?.advice}');
    expect(source).toContain('window.addEventListener("omni-open-model-connections", open)');
    const panel = readFileSync(new URL("../src/renderer/src/ExternalAdvicePanel.tsx", import.meta.url), "utf8");
    expect(panel).toContain("appWide ? api.globalSettings() : api.settings(brainId!)");
    expect(panel).toContain("appWide ? Promise.resolve(undefined) : api.history(brainId!)");
    expect(panel).toContain("api!.configureGlobal("); expect(panel).toContain("api.onSettingsChanged?.(");
  });
});
