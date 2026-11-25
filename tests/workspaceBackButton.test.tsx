import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";
import { WorkspaceBackButton } from "../src/renderer/src/WorkspaceBackButton";
import { WorkspaceDomScopeProvider, WorkspacePresentationScope, useWorkspaceDomIds, useWorkspacePresentation } from "../src/renderer/src/WorkspaceDomScope";

it("renders an accessible disabled root Back button without performing navigation", () => {
  const onBack = vi.fn(), html = renderToStaticMarkup(<WorkspaceBackButton canNavigateBack={false} onBack={onBack} />);
  expect(html).toContain('aria-label="Back"'); expect(html).toContain('disabled=""'); expect(html).toContain('title="Back (Alt+Left)"');
  expect(onBack).not.toHaveBeenCalled();
});
it("enables the existing titlebar control when presentation history exists", () => {
  expect(renderToStaticMarkup(<WorkspaceBackButton canNavigateBack onBack={vi.fn()} />)).not.toContain('disabled=""');
});
it("retained subpages inherit the same ID namespace but cannot present focused dialogs while hidden", () => {
  function Field() { const id = useWorkspaceDomIds(), presentation = useWorkspacePresentation(); return <input id={id("only-this-view")} data-visible={presentation.visible} data-focused={presentation.focused} />; }
  const html = renderToStaticMarkup(<WorkspaceDomScopeProvider prefix="retained-session"><WorkspacePresentationScope visible={false} focused={false}><Field /></WorkspacePresentationScope></WorkspaceDomScopeProvider>);
  expect(html).toContain('id="retained-session-only-this-view"'); expect(html).toContain('data-visible="false"'); expect(html).toContain('data-focused="false"');
});
