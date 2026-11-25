/** Settings presentation only: no engine, brain, real profile or vault access. */
import React, { type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { PersonalizationPanel, PersonalizationPanelContents } from "../src/renderer/src/PersonalizationPanel";
import { OnboardingProfileStep, type OnboardingProfileApi } from "../src/renderer/src/OnboardingProfileStep";
import { ONBOARDING_EMAIL_URL, ONBOARDING_GITHUB_URL } from "../src/renderer/src/onboardingTutorial";
import { PersonalizationMaterials } from "../src/renderer/src/PersonalizationMaterials";

function api(): OnboardingProfileApi {
  return { get: vi.fn(async () => ({ revision: 0, fields: {} })),
    save: vi.fn(async request => ({ revision: 1, fields: request.fields })),
    clear: vi.fn(async () => ({ revision: 1, fields: {} })) };
}

describe("standalone Personalization settings", () => {
  it("reuses the exact Aboutyou component and bridge without tutorial callbacks or copied forms", () => {
    const host = api(), close = vi.fn();
    const root = PersonalizationPanelContents({ api: host, titleId: "profile-title", onClose: close });
    const body = React.Children.toArray(root.props.children).find(child => React.isValidElement(child) && child.type === "div") as ReactElement<{ children: React.ReactNode }>;
    const profile = React.Children.toArray(body.props.children).find(child => React.isValidElement(child) && child.type === OnboardingProfileStep) as ReactElement<Record<string, unknown>>;
    expect(profile.props.api).toBe(host);
    expect(profile.props.showTutorialHints).toBe(false);
    expect(profile.props.onSkip).toBeUndefined();
    expect(profile.props.onInteract).toBeUndefined();
    const source = readFileSync(new URL("../src/renderer/src/PersonalizationPanel.tsx", import.meta.url), "utf8");
    expect(source).not.toMatch(/<textarea|<input|api\.save|api\.clear|LinkedVaultControls|setInterval|setTimeout|localStorage|autoAdvance/);
  });

  it("renders the existing real profile fields and normal Close with no tutorial controls", () => {
    const host = api();
    const html = renderToStaticMarkup(<PersonalizationPanel api={host} onClose={() => {}} />);
    expect(html).toContain('aria-modal="true"');
    expect(html).toContain('id="personalization-panel"');
    expect(html).toContain('aria-label="Close personalization"');
    for (const label of ["About you", "Full name", "Preferred handle", "What should we call you?", "Birthday", "Gender", "omni-profile-notes", "Save about you"]) expect(html).toContain(label);
    expect(html).not.toMatch(/Fast play|Next, Skip|Skip tutorial|Tutorial steps|Tutorial playback|Return through Guide/);
    expect(host.get).not.toHaveBeenCalled(); // SSR only; the actual form reads on mount.
    expect(host.save).not.toHaveBeenCalled(); expect(host.clear).not.toHaveBeenCalled();
  });
  it("shows the AI export picker inside the existing About you form, without importing on open", () => {
    const host = { ...api(), importAiExports: vi.fn(async () => ({ kind: "cancelled" as const })) };
    const html = renderToStaticMarkup(<PersonalizationPanel api={host} onClose={() => {}} />);
    expect(html).toContain("Exports from other AI interfaces…");
    expect(html).toContain("one or more ZIP, JSON, Markdown or text exports");
    expect(html).toContain("ChatGPT conversations");
    expect(host.importAiExports).not.toHaveBeenCalled(); expect(host.save).not.toHaveBeenCalled();
  });
  it("shares the personal file/folder controls with onboarding without attaching or saving on open", () => {
    const host = { ...api(), attachPersonalMaterial: vi.fn(async () => ({ kind: "cancelled" as const })),
      discardPersonalMaterial: vi.fn(async () => undefined), cancelPersonalMaterial: vi.fn(async () => undefined) };
    const html = renderToStaticMarkup(<PersonalizationPanel api={host} onClose={() => {}} />);
    for (const label of ["Files about you", "Attach files…", "Attach folders…"]) expect(html).toContain(label);
    expect(host.attachPersonalMaterial).not.toHaveBeenCalled(); expect(host.discardPersonalMaterial).not.toHaveBeenCalled();
    expect(host.cancelPersonalMaterial).not.toHaveBeenCalled(); expect(host.save).not.toHaveBeenCalled();
  });
  it("presents only escaped metadata in a scrollable saved/draft list with accessible removal buttons", () => {
    const attach = vi.fn(), remove = vi.fn();
    const html = renderToStaticMarkup(<PersonalizationMaterials attachments={[
      { id: "saved", name: "Personal folder", kind: "folder", fileCount: 1, bytes: 1500 },
      { id: "draft", name: "<script>private name</script>.png", kind: "file", fileCount: 1, bytes: 1000000 }
    ]} savedIds={new Set(["saved"])} canAttach onAttach={attach} onRemove={remove} />);
    expect(html).toContain('aria-label="Personal files"'); expect(html).toContain("overflow:auto");
    expect(html).toContain("1 file"); expect(html).toContain("1.5 KB"); expect(html).toContain("1 MB");
    expect(html).toContain("Saved"); expect(html).toContain("Not saved");
    expect(html).toContain('aria-label="Remove Personal folder"');
    expect(html).toContain("&lt;script&gt;private name&lt;/script&gt;.png"); expect(html).not.toContain("<script>");
    expect(attach).not.toHaveBeenCalled(); expect(remove).not.toHaveBeenCalled();
  });

  it("dismisses through Close without saving, clearing or changing tutorial progress", () => {
    const host = api(), close = vi.fn();
    const root = PersonalizationPanelContents({ api: host, titleId: "profile-title", onClose: close });
    const header = React.Children.toArray(root.props.children).find(child => React.isValidElement(child) && child.type === "header") as ReactElement<{ children: React.ReactNode }>;
    const button = React.Children.toArray(header.props.children).find(child => React.isValidElement(child) && child.type === "button") as ReactElement<{ onClick(): void }>;
    button.props.onClick();
    expect(close).toHaveBeenCalledOnce();
    expect(host.save).not.toHaveBeenCalled(); expect(host.clear).not.toHaveBeenCalled();
  });

  it("keeps the existing project/contact links accessible outside the tour without opening them automatically", () => {
    const html = renderToStaticMarkup(<PersonalizationPanel api={api()} onClose={() => {}} />);
    expect(html).toContain("<summary>Help</summary>");
    expect(html).toContain(`href="${ONBOARDING_EMAIL_URL}"`);
    expect(html).toContain(`href="${ONBOARDING_GITHUB_URL}"`);
    expect(html).toContain('rel="noopener noreferrer"');
    expect(html).toContain("Contact"); expect(html).toContain("GitHub");
  });

  it("keeps the unavailable bridge message concise and free of tutorial navigation", () => {
    const html = renderToStaticMarkup(<PersonalizationPanel onClose={() => {}} />);
    expect(html).toContain("Profile saving is unavailable in this connection.");
    expect(html).not.toContain("Skip now and use Guide");
  });

  it("retains tutorial hints by default for the unchanged onboarding surface", () => {
    const html = renderToStaticMarkup(<OnboardingProfileStep onSkip={() => {}} />);
    expect(html).toContain("Next, Skip and Fast play");
    expect(html).toContain("Skip this step");
    expect(html).toContain("Return through Guide");
  });

  it("opens from the global topbar without routing through setup, guide or a brain", () => {
    const source = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    expect(source).toContain('onClick={onPersonalization} title="Personalization"');
    expect(source).toContain('aria-haspopup="dialog" aria-expanded={personalizationOpen}');
    expect(source).toContain('const [personalizationOpen, setPersonalizationOpen] = useState(false)');
    expect(source).toContain('onPersonalization={() => { setModelConnectionsOpen(false); setAddonsOpen(false); setOnboardingOpen(false); setPersonalizationOpen(true); }}');
    expect(source).toContain('<PersonalizationPanel api={window.omni?.userProfile} onClose={() => setPersonalizationOpen(false)} />');
    const panel = readFileSync(new URL("../src/renderer/src/PersonalizationPanel.tsx", import.meta.url), "utf8");
    expect(panel).toContain('modal.showModal()'); expect(panel).toContain('modal?.close()');
    expect(panel).toContain('previous.focus({ preventScroll: true })');
    expect(panel).toContain('useWorkspaceBackScope'); expect(panel).toContain('onCancel=');
    expect(panel).not.toMatch(/OnboardingTour|onStartSetup|recordOnboarding|brain\.create|brain\.load|\.personalize\(/);
  });
});
