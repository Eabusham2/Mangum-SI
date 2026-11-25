import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { WorkspaceDomScopeProvider, useWorkspaceDomIds } from "../src/renderer/src/WorkspaceDomScope";
import { UniversalSourcePicker } from "../src/renderer/src/UniversalSourcePicker";

function Field() { const id = useWorkspaceDomIds(); return <><label htmlFor={id("draft")}>Draft</label><input id={id("draft")} aria-describedby={id("help")} /><small id={id("help")}>Help</small></>; }
it("keeps identical field names local to each retained workspace", () => {
  const html = renderToStaticMarkup(<><WorkspaceDomScopeProvider prefix="first"><Field /></WorkspaceDomScopeProvider><WorkspaceDomScopeProvider prefix="second"><Field /></WorkspaceDomScopeProvider></>);
  expect(html).toContain('for="first-draft"'); expect(html).toContain('id="first-draft"'); expect(html).toContain('aria-describedby="second-help"'); expect(html).toContain('id="second-help"');
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]); expect(new Set(ids).size).toBe(ids.length);
});
it("hides inactive workspace pickers without choosing a source or altering work", () => {
  const html = renderToStaticMarkup(<WorkspaceDomScopeProvider prefix="closed" visible={false} focused={false}><UniversalSourcePicker label="Learn" onSelect={() => { throw new Error("Static presentation cannot select a source."); }} /></WorkspaceDomScopeProvider>);
  expect(html.match(/disabled=""/g)).toHaveLength(3);
});
it("native modal presentation requires the current visible/focused owner while fit work remains retained", () => {
  const source = readFileSync(new URL("../src/renderer/src/InstanceLifecycleControls.tsx", import.meta.url), "utf8");
  expect(source).toContain("const present = open && presentation.visible && presentation.focused;");
  expect(source).toContain("else if (!present && element?.open) element.close();");
  expect(source).toContain("if (!api || !open) return;");
  expect(source).not.toContain("if (!api || !open || !presentation.visible)");
});
