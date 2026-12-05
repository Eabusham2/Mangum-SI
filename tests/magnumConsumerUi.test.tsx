import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, expect, it, vi } from "vitest";
import { MagnumBuildWizard } from "../src/renderer/src/MagnumBuildWizard";
import { MagnumHelp } from "../src/renderer/src/MagnumHelp";
import { loadAppearanceWorkspace } from "../src/renderer/src/appearanceWorkspace";

afterEach(() => vi.unstubAllGlobals());
it("starts with chat in focus but preserves a saved user's arrangement", () => {
  expect(loadAppearanceWorkspace({ getItem: () => null, setItem() {} }).arrangement).toBe("focus");
  const saved = JSON.stringify({ schemaVersion: 1, arrangement: "mixed", notificationsEnabled: false, profiles: [] });
  expect(loadAppearanceWorkspace({ getItem: () => saved, setItem() {} }).arrangement).toBe("mixed");
});
it("offers a single simple creation action without exposing hardware/architecture selectors", () => {
  vi.stubGlobal("window", {});
  const html = renderToStaticMarkup(<MagnumBuildWizard permissions={{ files: "ask" }} onCancel={() => {}} onCreate={async () => {}} />);
  expect(html).toContain("Add AI");
  expect(html).toContain("Interface preview");
  expect(html).toContain('type="checkbox"');
  expect(html).toContain("checked");
  expect(html).not.toContain('type="range"');
  expect(html).not.toContain("Architecture");
});
it("explains chat, teaching and permission controls without requiring setup knowledge", () => {
  const html = renderToStaticMarkup(<MagnumHelp onClose={() => {}} onStartSetup={() => {}} />);
  expect(html).toContain('role="dialog"');
  expect(html).toContain("About you");
  expect(html).toContain("Teach");
  expect(html).toContain("permission");
  expect(html).toContain("Add your AI");
});
